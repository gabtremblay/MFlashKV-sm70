#include "mflashkv/cuda.hpp"
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace mflashkv;
using namespace mflashkv::cuda;

static void ck(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

static void ckrc(int rc, const char* msg) {
    if (rc) {
        std::fprintf(stderr, "%s: %d (%s)\n", msg, rc, std::strerror(-rc));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    const int gpu = argc > 1 ? std::atoi(argv[1]) : 0;
    const uint32_t index = argc > 2 ? static_cast<uint32_t>(std::atoi(argv[2])) : 0;
    const int max_q = argc > 3 ? std::atoi(argv[3]) : 4;
    const size_t total_mb = argc > 4 ? static_cast<size_t>(std::atoi(argv[4])) : 64;

    if (max_q < 1 || max_q > 16 || total_mb < 1) {
        std::fprintf(stderr, "Usage: bench_local [GPU=0] [INDEX=0] [QUEUES=4] [SIZE_MB=64]\n");
        return 2;
    }

    const size_t total_bytes = total_mb * 1024ULL * 1024ULL;
    const uint32_t total_blocks = static_cast<uint32_t>(total_bytes / kBlockBytes);

    ck(cudaSetDevice(gpu), "cudaSetDevice");
    std::vector<IoLink> links(max_q);
    for (int q = 0; q < max_q; ++q) {
        LocalLinkOptions opt;
        opt.gpu = gpu;
        opt.index = index;
        opt.qid = static_cast<uint32_t>(q + 1);
        ckrc(open_local_link(opt, &links[q]), "open_local_link");
    }

    uint8_t *d_src = nullptr, *d_dst = nullptr;
    ck(cudaMalloc(&d_src, total_bytes), "cudaMalloc src");
    ck(cudaMalloc(&d_dst, total_bytes), "cudaMalloc dst");

    std::vector<uint32_t> h_src(total_bytes / 4), h_dst(total_bytes / 4);
    for (size_t i = 0; i < h_src.size(); ++i)
        h_src[i] = static_cast<uint32_t>(i * 2654435761u ^ 0xA5A55A5Au);
    ck(cudaMemcpy(d_src, h_src.data(), total_bytes, cudaMemcpyHostToDevice), "H2D src");
    ck(cudaMemset(d_dst, 0, total_bytes), "memset dst");

    IoRequest* d_reqs = nullptr;
    IoStatus* d_res = nullptr;
    uint32_t* d_counts = nullptr;
    IoBatch* d_batches = nullptr;
    ck(cudaMalloc(&d_reqs, total_blocks * sizeof(IoRequest)), "cudaMalloc reqs");
    ck(cudaMalloc(&d_res, total_blocks * sizeof(IoStatus)), "cudaMalloc res");
    ck(cudaMalloc(&d_counts, max_q * sizeof(uint32_t)), "cudaMalloc counts");
    ck(cudaMalloc(&d_batches, max_q * sizeof(IoBatch)), "cudaMalloc batches");

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");

    auto run_op = [&](int nq, uint32_t nblocks, uint8_t* gpu_buf, Operation op, ReadPolicy pol,
                      bool random_stride) -> double {
        std::vector<IoRequest> h_reqs(nblocks);
        std::vector<uint32_t> h_counts(nq);
        std::vector<IoBatch> h_batches(nq);
        const uint32_t per_q = nblocks / static_cast<uint32_t>(nq);
        uint32_t off = 0;
        for (int q = 0; q < nq; ++q) {
            const uint32_t c = (q == nq - 1) ? (nblocks - off) : per_q;
            h_counts[q] = c;
            for (uint32_t i = 0; i < c; ++i) {
                const uint32_t idx = off + i;
                const uint64_t blk =
                    random_stride ? ((static_cast<uint64_t>(idx) * 1009ULL) % total_blocks)
                                  : static_cast<uint64_t>(idx);
                h_reqs[idx] = {blk, gpu_buf + static_cast<uint64_t>(idx) * kBlockBytes, 0};
            }
            h_batches[q] = {links[q].device, {d_reqs + off, d_counts + q, c}, d_res + off};
            off += c;
        }
        ck(cudaMemcpyAsync(d_reqs, h_reqs.data(), nblocks * sizeof(IoRequest), cudaMemcpyHostToDevice, stream),
           "H2D reqs");
        ck(cudaMemcpyAsync(d_counts, h_counts.data(), nq * sizeof(uint32_t), cudaMemcpyHostToDevice, stream),
           "H2D counts");
        ck(cudaMemcpyAsync(d_batches, h_batches.data(), nq * sizeof(IoBatch), cudaMemcpyHostToDevice, stream),
           "H2D batches");
        ck(cudaStreamSynchronize(stream), "sync prep");

        const auto t0 = std::chrono::steady_clock::now();
        ckrc(submit_batches(d_batches, static_cast<uint32_t>(nq), stream, op), "submit_batches");
        ckrc(finish_batches(d_batches, static_cast<uint32_t>(nq), stream, pol), "finish_batches");
        ck(cudaStreamSynchronize(stream), "sync io");
        const auto t1 = std::chrono::steady_clock::now();

        std::vector<IoStatus> h_res(nblocks);
        ck(cudaMemcpy(h_res.data(), d_res, nblocks * sizeof(IoStatus), cudaMemcpyDeviceToHost), "D2H res");
        uint32_t errs = 0;
        for (uint32_t i = 0; i < nblocks; ++i)
            if (h_res[i].code != IoCode::Success)
                ++errs;
        if (errs) {
            std::fprintf(stderr, "I/O errors: %u / %u (first code=%u)\n", errs, nblocks,
                         static_cast<unsigned>(h_res[0].code));
            std::exit(1);
        }
        return std::chrono::duration<double>(t1 - t0).count();
    };

    const double tw = run_op(max_q, total_blocks, d_src, Operation::Write, ReadPolicy::Fused, false);
    std::printf("Write %zu MiB (%dQ, seq): %.2f ms  (%.2f GB/s)\n", total_mb, max_q, tw * 1e3,
                (total_bytes / 1e9) / tw);

    const double trv = run_op(max_q, total_blocks, d_dst, Operation::Read, ReadPolicy::Fused, false);
    ck(cudaMemcpy(h_dst.data(), d_dst, total_bytes, cudaMemcpyDeviceToHost), "D2H verify");
    size_t mismatches = 0;
    for (size_t i = 0; i < h_src.size(); ++i)
        if (h_src[i] != h_dst[i])
            ++mismatches;
    std::printf("Read  %zu MiB (%dQ, Fused, verified): %.2f ms  (%.2f GB/s)  mismatches=%zu\n", total_mb,
                max_q, trv * 1e3, (total_bytes / 1e9) / trv, mismatches);
    if (mismatches) {
        std::fprintf(stderr, "DATA MISMATCH (%zu words)!\n", mismatches);
        return 1;
    }

    for (int nq = 1; nq <= max_q; nq *= 2) {
        for (ReadPolicy pol : {ReadPolicy::Fused, ReadPolicy::Pipelined}) {
            double best = 1e9, sum = 0.0;
            constexpr int kIters = 3;
            for (int it = 0; it < kIters; ++it) {
                const double t = run_op(nq, total_blocks, d_dst, Operation::Read, pol, false);
                if (t < best)
                    best = t;
                sum += t;
            }
            const double avg = sum / kIters;
            std::printf("Read  %zu MiB (%dQ, %-9s, seq): avg=%.2f ms (%.2f GB/s)  best=%.2f ms (%.2f GB/s)\n",
                        total_mb, nq, pol == ReadPolicy::Fused ? "Fused" : "Pipelined", avg * 1e3,
                        (total_bytes / 1e9) / avg, best * 1e3, (total_bytes / 1e9) / best);
        }
    }

    const uint32_t exp_blocks =
        std::min<uint32_t>(total_blocks, static_cast<uint32_t>((16ULL * 1024 * 1024) / kBlockBytes));
    const double exp_bytes = static_cast<double>(exp_blocks) * kBlockBytes;
    for (ReadPolicy pol : {ReadPolicy::Fused, ReadPolicy::Pipelined}) {
        double sum = 0.0;
        constexpr int kIters = 5;
        for (int it = 0; it < kIters; ++it)
            sum += run_op(max_q, exp_blocks, d_dst, Operation::Read, pol, false);
        const double avg = sum / kIters;
        std::printf("Expert %.0f MiB (%dQ, %-9s, seq): avg=%.2f ms (%.2f GB/s)\n", exp_bytes / (1024.0 * 1024.0),
                    max_q, pol == ReadPolicy::Fused ? "Fused" : "Pipelined", avg * 1e3, (exp_bytes / 1e9) / avg);
    }

    const double trnd = run_op(max_q, exp_blocks, d_dst, Operation::Read, ReadPolicy::Pipelined, true);
    std::printf("Random 4KiB x %u (%dQ, Pipelined): %.2f ms  (%.2f GB/s, %.0f kIOPS)\n", exp_blocks, max_q,
                trnd * 1e3, (exp_bytes / 1e9) / trnd, (exp_blocks / trnd) / 1e3);

    // --- Sliding-Window Multi-Page PRP-List Slab Streaming Benchmark ---
    std::printf("\n=== Sliding-Window PRP-List Slab Streaming (no 4 KiB IOPS bottleneck) ===\n");
    SlabRequest* d_slab_reqs = nullptr;
    SlabBatch* d_slab_batches = nullptr;
    IoStatus* d_slab_res = nullptr;
    ck(cudaMalloc(&d_slab_reqs, max_q * sizeof(SlabRequest)), "cudaMalloc slab_reqs");
    ck(cudaMalloc(&d_slab_batches, max_q * sizeof(SlabBatch)), "cudaMalloc slab_batches");
    ck(cudaMalloc(&d_slab_res, max_q * sizeof(IoStatus)), "cudaMalloc slab_res");

    auto run_slab_op = [&](int nq, uint32_t nblocks, uint32_t chunk_blocks, uint8_t* gpu_buf, Operation op,
                           bool fua) -> double {
        std::vector<SlabRequest> h_sreqs(nq);
        std::vector<SlabBatch> h_sbatches(nq);
        const uint32_t per_q = nblocks / static_cast<uint32_t>(nq);
        uint32_t off = 0;
        for (int q = 0; q < nq; ++q) {
            const uint32_t c = (q == nq - 1) ? (nblocks - off) : per_q;
            h_sreqs[q] = {off, c, 0, gpu_buf + static_cast<uint64_t>(off) * kBlockBytes};
            h_sbatches[q] = {links[q].device, d_slab_reqs + q, 1u, chunk_blocks, d_slab_res + q};
            off += c;
        }
        ck(cudaMemcpyAsync(d_slab_reqs, h_sreqs.data(), nq * sizeof(SlabRequest), cudaMemcpyHostToDevice,
                           stream),
           "H2D slab_reqs");
        ck(cudaMemcpyAsync(d_slab_batches, h_sbatches.data(), nq * sizeof(SlabBatch), cudaMemcpyHostToDevice,
                           stream),
           "H2D slab_batches");
        ck(cudaStreamSynchronize(stream), "sync slab prep");

        const auto t0 = std::chrono::steady_clock::now();
        ckrc(run_slab_batches(d_slab_batches, static_cast<uint32_t>(nq), stream, op, fua), "run_slab_batches");
        ck(cudaStreamSynchronize(stream), "sync slab io");
        const auto t1 = std::chrono::steady_clock::now();

        std::vector<IoStatus> h_sres(nq);
        ck(cudaMemcpy(h_sres.data(), d_slab_res, nq * sizeof(IoStatus), cudaMemcpyDeviceToHost),
           "D2H slab res");
        for (int q = 0; q < nq; ++q) {
            if (h_sres[q].code != IoCode::Success) {
                std::fprintf(stderr, "Slab I/O error on q=%d: code=%u sct=%u sc=%u\n", q,
                             static_cast<unsigned>(h_sres[q].code), h_sres[q].nvme_sct, h_sres[q].nvme_sc);
                std::exit(1);
            }
        }
        return std::chrono::duration<double>(t1 - t0).count();
    };

    // 1. Write 64 MiB with 128 KiB PRP-list slab commands (no FUA), then read back and verify bit-for-bit!
    for (size_t i = 0; i < h_src.size(); ++i)
        h_src[i] = static_cast<uint32_t>(i * 1140071481u ^ 0x5A5AA5A5u);
    ck(cudaMemcpy(d_src, h_src.data(), total_bytes, cudaMemcpyHostToDevice), "H2D slab src");
    ck(cudaMemset(d_dst, 0, total_bytes), "memset slab dst");

    const double tsw = run_slab_op(1, total_blocks, 32, d_src, Operation::Write, false);
    std::printf("Slab Write %zu MiB (1Q, 128KiB chunks, no-FUA): %.2f ms  (%.2f GB/s)\n", total_mb, tsw * 1e3,
                (total_bytes / 1e9) / tsw);

    const double tsrv = run_slab_op(1, total_blocks, 32, d_dst, Operation::Read, false);
    ck(cudaMemcpy(h_dst.data(), d_dst, total_bytes, cudaMemcpyDeviceToHost), "D2H slab verify");
    size_t slab_mismatches = 0;
    for (size_t i = 0; i < h_src.size(); ++i)
        if (h_src[i] != h_dst[i])
            ++slab_mismatches;
    std::printf("Slab Read  %zu MiB (1Q, 128KiB chunks, verified): %.2f ms  (%.2f GB/s)  mismatches=%zu\n",
                total_mb, tsrv * 1e3, (total_bytes / 1e9) / tsrv, slab_mismatches);
    if (slab_mismatches) {
        std::fprintf(stderr, "SLAB DATA MISMATCH (%zu words)!\n", slab_mismatches);
        return 1;
    }

    // 2. Sweep chunk sizes (32 KiB, 64 KiB, 128 KiB) and queue counts (1, 2, 4)
    for (uint32_t chunk : {8u, 16u, 32u}) {
        for (int nq = 1; nq <= std::min(max_q, 4); nq *= 2) {
            double best = 1e9, sum = 0.0;
            constexpr int kIters = 5;
            for (int it = 0; it < kIters; ++it) {
                const double t = run_slab_op(nq, total_blocks, chunk, d_dst, Operation::Read, false);
                if (t < best)
                    best = t;
                sum += t;
            }
            const double avg = sum / kIters;
            std::printf("Slab Read  %zu MiB (%dQ, %3u KiB): avg=%.2f ms (%.2f GB/s)  best=%.2f ms (%.2f GB/s)\n",
                        total_mb, nq, chunk * 4u, avg * 1e3, (total_bytes / 1e9) / avg, best * 1e3,
                        (total_bytes / 1e9) / best);
        }
    }

    // 3. Single 16 MiB MoE Expert latency via Slab Read (1Q & 2Q, 64 KiB & 128 KiB)
    for (uint32_t chunk : {16u, 32u}) {
        for (int nq : {1, std::min(max_q, 2)}) {
            double sum = 0.0, best = 1e9;
            constexpr int kIters = 10;
            for (int it = 0; it < kIters; ++it) {
                const double t = run_slab_op(nq, exp_blocks, chunk, d_dst, Operation::Read, false);
                if (t < best)
                    best = t;
                sum += t;
            }
            const double avg = sum / kIters;
            std::printf("Slab Expert %.0f MiB (%dQ, %3u KiB): avg=%.2f ms (%.2f GB/s)  best=%.2f ms (%.2f GB/s)\n",
                        exp_bytes / (1024.0 * 1024.0), nq, chunk * 4u, avg * 1e3, (exp_bytes / 1e9) / avg,
                        best * 1e3, (exp_bytes / 1e9) / best);
        }
    }

    cudaFree(d_slab_res);
    cudaFree(d_slab_batches);
    cudaFree(d_slab_reqs);

    cudaStreamDestroy(stream);
    cudaFree(d_batches);
    cudaFree(d_counts);
    cudaFree(d_res);
    cudaFree(d_reqs);
    cudaFree(d_dst);
    cudaFree(d_src);
    for (int q = 0; q < max_q; ++q)
        ckrc(close_link(&links[q]), "close_link");
    return 0;
}
