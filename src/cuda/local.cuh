#pragma once
#include "queue.cuh"

namespace mflashkv::cuda::detail {
inline constexpr unsigned kLocalReadWarps = 16;
inline constexpr unsigned kFinishThreads = 32 * kLocalReadWarps;

struct LocalReadScratch {
    alignas(128) uint8_t pages[kLocalReadWarps][kBlockBytes];
    uint64_t barriers[kLocalReadWarps];
    uint32_t slots[32], count, completed;
    const IoRequest* requests;
};

__device__ constexpr bool pre_hopper() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
    return true;
#else
    return false;
#endif
}

__device__ inline bool needs_hbm_fence(const DeviceLink* q) {
    return pre_hopper() && q->remote.memory.buffer_kind == MFLASHKV_BUFFER_HBM;
}

__device__ inline uint8_t* slot_address(const DeviceLink* q, uint32_t slot) {
    return reinterpret_cast<uint8_t*>(q->remote.memory.data.addr) + slot * kBlockBytes;
}

// The application page can begin at any byte address.
__device__ inline void copy_page(const Lanes& lanes, uint8_t* dst, const uint8_t* src) {
    if (((uintptr_t(dst) | uintptr_t(src)) & (alignof(uint4) - 1)) == 0) {
        for (uint32_t i = lanes.rank; i < kBlockBytes / sizeof(uint4); i += lanes.size)
            reinterpret_cast<uint4*>(dst)[i] = reinterpret_cast<const uint4*>(src)[i];
    } else {
        for (uint32_t i = lanes.rank; i < kBlockBytes; i += lanes.size)
            dst[i] = src[i];
    }
}

// Called by the leader after all SQ/data stores (or CQ reads) have joined the warp.
__device__ inline void nvme_doorbell(uint64_t addr, uint32_t value) {
    asm volatile("fence.acq_rel.sys;\n\tst.global.mmio.relaxed.sys.u32 [%0], %1;" ::"l"(addr), "r"(value)
                 : "memory");
}

__device__ inline bool post_local(DeviceLink* q, const Lanes& lanes, Operation op, const IoRequest* req,
                                  uint32_t n, IoStatus* results, uint32_t tail) {
    const auto& nv = q->remote.nvme;
    bool bad = false;
    for (uint32_t i = lanes.rank; i < n; i += lanes.size)
        bad |= req[i].block_id >= nv.block_count;
    if (__any_sync(lanes.mask, bad) || q->state.fault)
        return false;
    const bool write = op == Operation::Write;
    if (write)
        for (uint32_t i = 0; i < n; ++i)
            copy_page(lanes, slot_address(q, i), req[i].address);
    auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
    for (uint32_t i = lanes.rank; i < n; i += lanes.size) {
        const uint32_t pos = nvme::ring_advance(q->state.nvme.sq_tail, i, nv.depth);
        sq[pos] = block_command(q, op, i, req[i].block_id);
        results[i] = {IoCode::Pending};
    }
    sync(lanes);
    if (!lanes.rank)
        nvme_doorbell(q->remote.memory.sqdb.addr, tail);
    return true;
}

__device__ inline LocalReadScratch& local_read_scratch() {
    extern __shared__ LocalReadScratch scratch[];
    return scratch[0];
}

__device__ inline void init_read_barriers(LocalReadScratch& scratch) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (threadIdx.x < kLocalReadWarps) {
        const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[threadIdx.x]);
        asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n\tfence.proxy.async.shared::cta;"
                     :: "r"(barrier) : "memory");
    }
#else
    (void)scratch;
#endif
    __syncthreads();
}

// The queue owner and copy workers arrive from different instruction sites.
template <unsigned Id> __device__ inline void read_barrier() {
    asm volatile("barrier.sync %0, %1;" :: "n"(Id), "n"(kFinishThreads) : "memory");
}

template <bool Pipelined>
__device__ inline void copy_slots(DeviceLink* q, const Lanes& lanes, LocalReadScratch& scratch,
                                  const uint32_t* seen) {
    const unsigned warp = threadIdx.x / 32;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t page = __cvta_generic_to_shared(scratch.pages[warp]);
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t barrier = __cvta_generic_to_shared(&scratch.barriers[warp]);
#endif
    const bool indexed = Pipelined && !needs_hbm_fence(q);
    const bool skip_completed = !Pipelined && scratch.completed != 0;
    for (unsigned i = warp; i < scratch.count; i += kLocalReadWarps) {
        if (skip_completed && (seen[i / 32] & (1u << (i % 32))))
            continue;
        const uint32_t slot = indexed ? scratch.slots[i] : i;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (!lanes.rank) {
            uint64_t token;
            asm volatile("fence.proxy.async;\n\t"
                         "mbarrier.arrive.expect_tx.shared::cta.b64 %0, [%1], %2;\n\t"
#if CUDART_VERSION >= 12070
                         // The cluster form can require a device syscall on SM120.
                         "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes "
#else
                         "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
#endif
                         "[%3], [%4], %2, [%1];"
                         : "=&l"(token) : "r"(barrier), "r"(kBlockBytes), "r"(page), "l"(slot_address(q, slot))
                         : "memory");
            uint32_t done;
            do {
                asm volatile("{ .reg .pred p; mbarrier.try_wait.shared::cta.b64 p, [%1], %2; "
                             "selp.u32 %0, 1, 0, p; }"
                             : "=r"(done) : "r"(barrier), "l"(token) : "memory");
            } while (!done);
        }
        sync(lanes);
        copy_page(lanes, scratch.requests[slot].address, scratch.pages[warp]);
        sync(lanes);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Ampere / Ada (SM80-SM89): async global->shared copy then scatter to target page.
        const auto* src = slot_address(q, slot);
#pragma unroll
        for (uint32_t off = lanes.rank * 16; off < kBlockBytes; off += 32 * 16)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(page + off), "l"(src + off) : "memory");
        asm volatile("cp.async.wait_all;" ::: "memory");
        sync(lanes);
        copy_page(lanes, scratch.requests[slot].address, scratch.pages[warp]);
        sync(lanes);
#else
        // Volta (SM70): direct warp-coalesced 128-bit copy from staging slot into target page.
        // Ordering against SSD DMA writes is guaranteed by ld.acquire.sys on the CQE
        // (plus fence_hbm_reads when using HBM staging).
        copy_page(lanes, scratch.requests[slot].address, slot_address(q, slot));
        sync(lanes);
#endif
    }
}

template <bool Pipelined>
__device__ inline void local_read_worker(DeviceLink* q, LocalReadScratch& scratch, const uint32_t* seen) {
    const auto lanes = group();
    for (;;) {
        read_barrier<1>(); // The owner publishes the next copy count, or zero to stop.
        if (!scratch.count)
            return;
        copy_slots<Pipelined>(q, lanes, scratch, seen);
        read_barrier<2>(); // Every destination is ready before the owner publishes success.
    }
}

template <bool Pipelined>
__device__ inline void dispatch_slots(DeviceLink* q, const Lanes& lanes, LocalReadScratch& scratch,
                                      const IoRequest* req, unsigned count, const uint32_t* seen = nullptr,
                                      unsigned completed = 0) {
    if (!lanes.rank) {
        scratch.count = count;
        scratch.completed = completed;
        scratch.requests = req;
        q->statistics.data_reads += count - completed;
    }
    read_barrier<1>();
    copy_slots<Pipelined>(q, lanes, scratch, seen);
    read_barrier<2>();
}

__device__ inline uint64_t acquire_cqe_word(const nvme::Completion* cqe) {
    uint64_t entry;
    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                 : "=l"(entry)
                 : "l"(reinterpret_cast<const uint64_t*>(cqe) + 1)
                 : "memory");
    return entry;
}

// After all data CQEs, make the SSD fetch another SQE through GPU BAR1.
// Re-read one LBA from a successful request into the unused last staging slot.
// Only the queue owner executes this round trip.
__device__ inline bool fence_hbm_reads(DeviceLink* q, const SubmitState& wave, const IoRequest* req,
                                       const IoStatus* results) {
    auto& state = q->state.nvme;
    const auto& nv = q->remote.nvme;
    const auto& mem = q->remote.memory;
    if (wave.count == nv.depth - 1) {
        nvme_doorbell(mem.cqdb.addr, state.cq_head);
        ++q->statistics.cq_doorbells;
    }
    uint32_t i = 0;
    while (results[i].code != IoCode::Pending)
        ++i;
    const uint64_t lba = (nv.first_block + req[i].block_id) * (kBlockBytes / nv.lba_bytes);
    const uint16_t cid = state.next_cid;
    nvme::Command cmd{};
    nvme::fill_rw(cmd, nvme::kRead, cid, nv.nsid, mem.data_dma[nv.depth - 1], lba, 1);
    reinterpret_cast<nvme::Command*>(mem.sq.addr)[state.sq_tail] = cmd;
    state.next_cid = nvme::advance_cid(cid, 1);
    state.sq_tail = nvme::ring_advance(state.sq_tail, 1, nv.depth);
    nvme_doorbell(mem.sqdb.addr, state.sq_tail);
    ++q->statistics.sq_doorbells;
    ++q->statistics.nvme_submitted;

    const auto* cq = reinterpret_cast<const nvme::Completion*>(mem.cq.addr);
    while (now_ns() <= wave.deadline_ns) {
        ++q->statistics.cq_reads;
        const uint64_t entry = acquire_cqe_word(cq + state.cq_head);
        const uint32_t status = entry >> 48;
        if ((status & 1u) != state.cq_phase)
            continue;
        state.cq_head = nvme::ring_advance(state.cq_head, 1, nv.depth);
        state.cq_phase ^= (state.cq_head == 0);
        return uint16_t(entry >> 16) == nv.qid && uint16_t(entry >> 32) == cid && !(status >> 1);
    }
    return false;
}

template <bool Pipelined>
__device__ inline WaveResult finish_local(DeviceLink* q, const Lanes& lanes, const SubmitState& wave,
                                          const IoRequest* req, IoStatus* results, uint32_t* seen) {
    LocalReadScratch& scratch = local_read_scratch();
    const bool read = wave.op == Operation::Read;
    const bool deferred = read && needs_hbm_fence(q);
    const bool fused = !Pipelined && read && !deferred;
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);
    __shared__ uint64_t snapshot[kQueueDepth]; // Fused uses the status/CID half of each CQE.
    for (uint32_t i = lanes.rank; i < (wave.count + 31) / 32; i += lanes.size)
        seen[i] = 0;
    sync(lanes);
    uint32_t completed = 0, errors = 0;
    while (completed < wave.count) {
        if (bcast(lanes, now_ns()) > wave.deadline_ns)
            return WaveResult::TransportError;
        const uint32_t head = q->state.nvme.cq_head;
        if (!lanes.rank)
            ++q->statistics.cq_reads;
        auto acquire_cqe = [&](uint32_t pos) {
            return acquire_cqe_word(cq + nvme::ring_advance(head, pos, q->remote.nvme.depth));
        };
        if (fused) {
            // Copy the slots still pending from the previous snapshot before consuming this one.
            for (uint32_t i = lanes.rank; i < wave.count - completed; i += lanes.size)
                snapshot[i] = acquire_cqe(i);
            dispatch_slots<false>(q, lanes, scratch, req, wave.count, seen, completed);
        }
        auto load = [&](uint32_t pos) { return fused ? snapshot[pos] : acquire_cqe(pos); };
        auto complete = [&](uint32_t slot, bool success) {
            if (deferred)
                return;
            if (Pipelined && read) {
                const unsigned ready = __ballot_sync(lanes.mask, success);
                if (ready) {
                    if (success)
                        scratch.slots[__popc(ready & ((1u << lanes.rank) - 1))] = slot;
                    dispatch_slots<true>(q, lanes, scratch, req, __popc(ready));
                }
            }
            if (success)
                results[slot] = {IoCode::Success};
        };
        if (!consume_cq(q, lanes, wave, seen, results, completed, errors, load, complete))
            return WaveResult::TransportError;
    }
    if (deferred && errors < wave.count) {
        int ok = 0;
        if (!lanes.rank)
            ok = fence_hbm_reads(q, wave, req, results);
        if (!bcast(lanes, ok))
            return WaveResult::TransportError;
        dispatch_slots<Pipelined>(q, lanes, scratch, req, wave.count);
        for (uint32_t i = lanes.rank; i < wave.count; i += lanes.size)
            if (!errors || results[i].code == IoCode::Pending)
                results[i] = {IoCode::Success};
    }
    if (!lanes.rank) {
        nvme_doorbell(q->remote.memory.cqdb.addr, q->state.nvme.cq_head);
        ++q->statistics.cq_doorbells;
    }
    sync(lanes);
    return errors ? WaveResult::NvmeError : WaveResult::Success;
}

inline constexpr unsigned kMaxSlabWindow = 256;

struct SlabSlotMeta {
    uint8_t* gpu_addr;
    uint64_t first_block;
    uint32_t num_blocks;
    uint16_t cid;
    uint8_t in_flight;
    uint8_t pad;
};

__device__ inline void copy_slab_chunk(uint8_t* dst, const uint8_t* src, size_t bytes, bool from_staging) {
    if (((uintptr_t(dst) | uintptr_t(src) | bytes) & (alignof(uint4) - 1)) == 0) {
        const size_t nvec = bytes / sizeof(uint4);
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        if (from_staging) {
            for (size_t i = threadIdx.x; i < nvec; i += blockDim.x) {
                uint4 v;
                asm volatile("ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                             : "l"(s4 + i));
                d4[i] = v;
            }
        } else {
            for (size_t i = threadIdx.x; i < nvec; i += blockDim.x)
                d4[i] = s4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < bytes; i += blockDim.x)
            dst[i] = src[i];
    }
}

__device__ inline void run_local_slab(const SlabBatch& b, Operation op, bool fua) {
    __shared__ SlabSlotMeta slots[kMaxSlabWindow];
    __shared__ uint16_t active_list[kMaxSlabWindow];
    __shared__ uint32_t s_chunk_blocks, s_window, s_list_cnt, s_in_flight, s_abort;
    __shared__ IoStatus s_status;

    auto* q = static_cast<DeviceLink*>(b.link);
    const auto& nv = q->remote.nvme;
    const bool is_write = (op == Operation::Write);
    const uint32_t lbas_per_block = kBlockBytes / nv.lba_bytes;

    if (!threadIdx.x) {
        s_abort = 0;
        s_in_flight = 0;
        s_list_cnt = 0;
        s_status = {IoCode::Success, 0, 0, 0};

        if (q->transport != LinkTransport::Local || q->state.fault || !nv.depth || !nv.lba_bytes) {
            s_abort = 1;
            s_status = {IoCode::TransportError, 0, 0, 0};
        } else {
            // Default 16 blocks = 64 KiB per NVMe command; cap at 128 blocks (512 KiB, MDTS=7).
            uint32_t k = b.chunk_blocks ? b.chunk_blocks : 16u;
            if (k > 128u)
                k = 128u;
            if (k > nv.depth / 2u)
                k = nv.depth / 2u;
            if (!k)
                k = 1u;
            uint32_t w = (k >= 3u) ? (nv.depth / (k + 1u)) : (nv.depth / k);
            if (w >= nv.depth)
                w = nv.depth - 1u;
            if (w > kMaxSlabWindow)
                w = kMaxSlabWindow;
            if (!w) {
                k = 1u;
                w = min(nv.depth - 1u, kMaxSlabWindow);
            }
            s_chunk_blocks = k;
            s_window = w;
            for (uint32_t i = 0; i < w; ++i)
                slots[i].in_flight = 0;
            // Validate all slab requests upfront.
            for (uint32_t r = 0; r < b.count; ++r) {
                const auto& req = b.items[r];
                if (req.first_block > nv.block_count ||
                    req.block_count > nv.block_count - req.first_block) {
                    s_abort = 1;
                    s_status = {IoCode::NotCompleted, 0, 0, 0};
                    break;
                }
            }
        }
    }
    __syncthreads();

    if (s_abort) {
        if (!threadIdx.x && b.result)
            *b.result = s_status;
        return;
    }

    const uint32_t K = s_chunk_blocks;
    const uint32_t W = s_window;

    // Populate per-window-slot PRP list pages in the tail of the staging pool (slots W*K .. W*K + W - 1).
    if (K >= 3u) {
        const uint32_t prp_entries = K - 1u;
        const uint32_t total_entries = W * prp_entries;
        for (uint32_t idx = threadIdx.x; idx < total_entries; idx += blockDim.x) {
            const uint32_t w = idx / prp_entries;
            const uint32_t p = idx % prp_entries;
            auto* prp_list = reinterpret_cast<uint64_t*>(slot_address(q, W * K + w));
            prp_list[p] = q->remote.memory.data_dma[w * K + 1u + p];
        }
        __threadfence_system();
        __syncthreads();
    }

    auto* sq = reinterpret_cast<nvme::Command*>(q->remote.memory.sq.addr);
    const auto* cq = reinterpret_cast<const nvme::Completion*>(q->remote.memory.cq.addr);

    // Cursor state owned exclusively by thread 0.
    uint32_t req_idx = 0;
    uint32_t req_blk_off = 0;
    uint64_t deadline_ns = 0;

    auto next_chunk = [&](uint32_t w) -> bool {
        while (req_idx < b.count && req_blk_off >= b.items[req_idx].block_count) {
            ++req_idx;
            req_blk_off = 0;
        }
        if (req_idx >= b.count)
            return false;
        const auto& req = b.items[req_idx];
        const uint32_t rem = req.block_count - req_blk_off;
        const uint32_t take = rem < K ? rem : K;
        slots[w].gpu_addr = req.address + static_cast<uint64_t>(req_blk_off) * kBlockBytes;
        slots[w].first_block = nv.first_block + req.first_block + req_blk_off;
        slots[w].num_blocks = take;
        slots[w].in_flight = 1;
        req_blk_off += take;
        return true;
    };

    auto submit_list = [&](uint32_t cnt) {
        auto& st = q->state.nvme;
        for (uint32_t i = 0; i < cnt; ++i) {
            const uint32_t w = active_list[i];
            const uint32_t nblk = slots[w].num_blocks;
            const uint64_t prp1 = q->remote.memory.data_dma[w * K];
            const uint64_t prp2 =
                (nblk == 1u) ? 0ULL
                             : (nblk == 2u ? q->remote.memory.data_dma[w * K + 1u]
                                           : q->remote.memory.data_dma[W * K + w]);
            const uint16_t cid = st.next_cid;
            st.next_cid = nvme::advance_cid(cid, 1u);
            slots[w].cid = cid;
            nvme::Command cmd{};
            nvme::fill_rw_slab(cmd, is_write ? nvme::kWrite : nvme::kRead, cid, nv.nsid, prp1, prp2,
                               slots[w].first_block, nblk, lbas_per_block, fua);
            sq[st.sq_tail] = cmd;
            st.sq_tail = nvme::ring_advance(st.sq_tail, 1u, nv.depth);
            ++s_in_flight;
        }
        q->statistics.nvme_submitted += cnt;
        ++q->statistics.sq_doorbells;
        ++q->statistics.batches;
        deadline_ns = now_ns() + q->timeout_ns;
        nvme_doorbell(q->remote.memory.sqdb.addr, st.sq_tail);
    };

    // Initial window fill.
    if (!threadIdx.x) {
        uint32_t cnt = 0;
        for (uint32_t w = 0; w < W; ++w) {
            if (!next_chunk(w))
                break;
            active_list[cnt++] = static_cast<uint16_t>(w);
        }
        s_list_cnt = cnt;
    }
    __syncthreads();

    if (s_list_cnt > 0) {
        if (is_write) {
            for (uint32_t i = 0; i < s_list_cnt; ++i) {
                const uint32_t w = active_list[i];
                copy_slab_chunk(slot_address(q, w * K), slots[w].gpu_addr,
                                static_cast<size_t>(slots[w].num_blocks) * kBlockBytes, false);
            }
            __threadfence_system();
            __syncthreads();
        }
        if (!threadIdx.x)
            submit_list(s_list_cnt);
        __syncthreads();
    }

    // Sliding-window completion & refill loop: SSD stays continuously fed until every slab finishes.
    while (s_in_flight > 0 && !s_abort) {
        if (!threadIdx.x) {
            auto& st = q->state.nvme;
            uint32_t ready_cnt = 0;
            while (ready_cnt == 0) {
                if (now_ns() > deadline_ns) {
                    q->state.fault = 1;
                    ++q->statistics.failures;
                    s_abort = 1;
                    s_status = {IoCode::TransportError, 0, 0, 0};
                    break;
                }
                ++q->statistics.cq_reads;
                while (ready_cnt < s_in_flight) {
                    const auto* cqe = cq + st.cq_head;
                    uint64_t entry;
                    asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                                 : "=l"(entry)
                                 : "l"(reinterpret_cast<const uint64_t*>(cqe) + 1)
                                 : "memory");
                    const uint32_t status = static_cast<uint32_t>(entry >> 48);
                    if ((status & 1u) != st.cq_phase)
                        break;
                    const uint16_t sq_id = static_cast<uint16_t>(entry >> 16);
                    const uint16_t cid = static_cast<uint16_t>(entry >> 32);
                    st.cq_head = nvme::ring_advance(st.cq_head, 1u, nv.depth);
                    if (st.cq_head == 0)
                        st.cq_phase ^= 1u;

                    uint32_t found = W;
                    for (uint32_t w = 0; w < W; ++w) {
                        if (slots[w].in_flight && slots[w].cid == cid) {
                            found = w;
                            break;
                        }
                    }
                    if (sq_id != nv.qid || found >= W) {
                        q->state.fault = 1;
                        ++q->statistics.failures;
                        s_abort = 1;
                        s_status = {IoCode::TransportError, 0, 0, 0};
                        break;
                    }
                    slots[found].in_flight = 0;
                    if (status >> 1) {
                        if (s_status.code == IoCode::Success)
                            s_status = {IoCode::NvmeError, static_cast<uint8_t>((status >> 9) & 7u),
                                        static_cast<uint8_t>(status >> 1), 0};
                    }
                    active_list[ready_cnt++] = static_cast<uint16_t>(found);
                }
            }
            if (ready_cnt > 0) {
                s_in_flight -= ready_cnt;
                ++q->statistics.cq_doorbells;
                nvme_doorbell(q->remote.memory.cqdb.addr, st.cq_head);
                deadline_ns = now_ns() + q->timeout_ns;
            }
            s_list_cnt = ready_cnt;
        }
        __syncthreads();

        if (s_abort)
            break;

        const uint32_t completed_cnt = s_list_cnt;
        if (!is_write && completed_cnt > 0) {
            for (uint32_t i = 0; i < completed_cnt; ++i) {
                const uint32_t w = active_list[i];
                copy_slab_chunk(slots[w].gpu_addr, slot_address(q, w * K),
                                static_cast<size_t>(slots[w].num_blocks) * kBlockBytes, true);
            }
            if (!threadIdx.x)
                q->statistics.data_reads += completed_cnt;
            __syncthreads();
        }

        // Refill the exact freed slots with the next chunks.
        if (!threadIdx.x) {
            uint32_t refill_cnt = 0;
            if (s_status.code == IoCode::Success) {
                for (uint32_t i = 0; i < completed_cnt; ++i) {
                    const uint32_t w = active_list[i];
                    if (!next_chunk(w))
                        break;
                    active_list[refill_cnt++] = static_cast<uint16_t>(w);
                }
            }
            s_list_cnt = refill_cnt;
        }
        __syncthreads();

        if (s_list_cnt > 0) {
            if (is_write) {
                for (uint32_t i = 0; i < s_list_cnt; ++i) {
                    const uint32_t w = active_list[i];
                    copy_slab_chunk(slot_address(q, w * K), slots[w].gpu_addr,
                                    static_cast<size_t>(slots[w].num_blocks) * kBlockBytes, false);
                }
                __threadfence_system();
                __syncthreads();
            }
            if (!threadIdx.x)
                submit_list(s_list_cnt);
            __syncthreads();
        }
    }

    if (!threadIdx.x && b.result)
        *b.result = s_status;
}
} // namespace mflashkv::cuda::detail
