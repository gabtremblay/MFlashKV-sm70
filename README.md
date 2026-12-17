# MFlashKV-PLE-sm70-plus

[![License: MIT](https://img.shields.io/badge/License-MIT-007EC6.svg)](LICENSE)
[![Paper: PDF](https://img.shields.io/badge/Paper-PDF-B45309.svg)](docs/MFlashKV-MiniMax.pdf)
[![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C.svg?logo=cplusplus&logoColor=white)](Makefile)
[![CUDA: SM70+](https://img.shields.io/badge/CUDA-SM70%2B-4C7100.svg?logo=nvidia&logoColor=76B900)](#quick-user-guide-normal-nvme-hardware)
[![AMD HIP](https://img.shields.io/badge/AMD-HIP-ED1C24.svg?logo=amd&logoColor=white)](#hip)
[![MUSA: mp_31](https://img.shields.io/badge/MUSA-mp__31-6741A5.svg)](#musa)
[![Ascend: 950 AIV](https://img.shields.io/badge/Ascend-950_AIV-CF0A2C.svg?logo=huawei&logoColor=white)](#ascend)
[![NVMe: 4 KiB + Multi-Page Slabs](https://img.shields.io/badge/NVMe-4_KiB_%2B_Slabs-6F42C1.svg)](API_IOLINK.md)

[Read the upstream paper (PDF)](docs/MFlashKV-MiniMax.pdf) · [SM70 & regular NVMe porting notes](PORTING_SM70_NVME.md) · [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

**MFlashKV-PLE-sm70-plus** is a fork of [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) that brings GPU-driven raw NVMe block I/O to **pre-Hopper NVIDIA GPUs (Volta SM70 through Ada SM89, as well as SM90+)**, **standard consumer/enterprise and DRAM-less NVMe SSDs**, and **modern Linux 6.12+/7.x kernels**—without requiring Hopper TMA, enterprise-only SSD whitelists, DOCA, or RDMA/RoCE hardware for local SSD access.

MFlashKV lets accelerator kernels read and write 4 KiB blocks (and, in this fork, contiguous multi-page slabs) directly on an NVMe SSD. Each `IoLink` owns one NVMe I/O queue pair, driven directly from a CUDA stream or CUDA Graph, while the `mflashkv_target.ko` Linux kernel module owns the controller and exports its queues, staging slots, and doorbells via `/dev/mflashkv_target`.

---

## What's Different in This Fork

| Area | Upstream `MiniMax-AI/MFlashKV` | This Fork (`MFlashKV-PLE-sm70-plus`) |
|---|---|---|
| **CUDA GPU architectures (local)** | Hopper (`sm_90+`) only; relies on Hopper TMA (`cp.async.bulk`) and ~65 KiB dynamic shared memory | **SM70+ (`sm_70` Volta through `sm_89` Ada, plus `sm_90+`)**. Adds a warp-coalesced 128-bit (`uint4`) copy path ordered by `ld.acquire.sys.global.u64` (<256 B shared memory), auto-enabling `-DMFLASHKV_NO_TMA` when `ARCH` has no `sm_90+` targets |
| **NVMe SSD compatibility** | Targets enterprise drives with onboard DRAM (opt-in `vendor_ids` filter) | Adds **`enable_hmb=1`** (allocates up to 64 MiB Host Memory Buffer for DRAM-less consumer NVMe drives such as MAXIO MAP1202) and clearer `-ENOSPC` controller queue-limit diagnostics |
| **Doorbell & Linux 6.12+/7.x support** | Requires direct GPU MMIO BAR mapping (`cudaHostRegisterIoMemory`) and pre-6.19 `dma_buf` ops | Adds opt-in **`shadow_db=1`** host-DRAM shadow doorbell with an adaptive per-queue kernel watcher thread (works on Linux 6.12+/7.x NVIDIA drivers where `cudaHostRegisterIoMemory` is unavailable and on PCIe root complexes without GPU→NVMe MMIO P2P), plus Linux 6.19+/7.x `dma_buf_attach_ops.invalidate_mappings` compatibility |
| **Multi-page streaming engine** | Single 4 KiB block requests (`submit_batches` / `finish_batches`) | Adds **`run_slab_batches()`** (`SlabRequest` / `SlabBatch`): a sliding-window PRP-list multi-page NVMe engine streaming contiguous extents up to 512 KiB per NVMe command while reusing existing link staging slots (zero kernel ABI changes) |
| **CUDA PureLRU** | Ampere/Hopper+ (`__reduce_add_sync`) | **SM70+**: adds a `__shfl_xor_sync` warp-reduce fallback for `__CUDA_ARCH__ < 800` so `make lru-cuda ARCH=sm_70` builds and runs on Volta/Turing |
| **Queue reuse & benchmarking** | Local DRAM queues stay dirty after process exit until target reinit | Resets local DRAM NVMe queues cleanly on file release so repeated runs and container restarts reuse the same QID cleanly; adds **`examples/cuda/bench_local.cc`** multi-queue 4 KiB + slab benchmark |

---

## What It Can Be Used For

- **3-Tier LLM Offload (`VRAM → Bounded Host RAM → Raw NVMe`):** Offload massive embedding / Per-Layer Embedding (PLE) tables (e.g., 48+ GiB FP8 n-gram tables in Qwen3.8-Flash-Next) or MoE expert weights directly to a dedicated NVMe SSD. By pairing MFlashKV with a strictly bounded userspace RAM cache, inference avoids Linux `mmap` page-fault storms, unbounded OS page-cache growth, and swap thrashing while delivering low, predictable per-step latency.
- **High-Throughput Weight, Checkpoint & Tensor Streaming:** Use `run_slab_batches()` to stream contiguous multi-block tensor extents (64–512 KiB per NVMe command) straight between GPU memory and raw NVMe without filesystem or per-I/O syscall overhead.
- **GPU-Driven KV-Cache Tiering:** Issue fine-grained 4 KiB random reads and writes (`submit_batches` / `finish_batches`) directly from CUDA streams and CUDA Graphs.
- **Accessible Workstation & Homelab Research:** Run GPU-initiated NVMe I/O on widely available GPUs (Tesla V100, RTX 20/30/40/50, A100/A6000) and off-the-shelf M.2 NVMe SSDs with no RDMA NIC, DOCA SDK, or enterprise-only drive required.

---

## What It Translates To in Practice

For a single user running an AI agent, `31.2M` cached KV tokens (`1.33M` VRAM + `0.67M` RAM + `29.18M` NVMe, e.g., Qwen3.8-Flash-Next AWQ on 4× V100 with a 350 GiB raw-NVMe cold KV tier alongside the 48.8 GiB PLE table) does **not** make a single conversation longer than `512K` or speed up active token generation — instead, it turns **session switching, subagents, and returning to old threads** from tens of seconds of waiting into near-instant resumes.

| Scenario (Agent Workload) | VRAM only (`1.33M` tok) | With `350 GiB` MFlashKV (`31.2M` tok) |
|---|---|---|
| **Max single conversation** | `512K` tokens | `512K` tokens (unchanged) |
| **Simultaneous warm 100K-tok threads** | ~10–13 threads before eviction | **~300 threads** kept warm for the server's entire uptime |
| **Simultaneous full 512K-tok threads** | 2.5 threads | **~59 full 512K threads** |
| **Resuming an older 100K-tok thread** | Evicted → **~30 s** cold prefill (`~3.5K tok/s`) | Reload `60` blocks (`1.22 GiB`) off NVMe → **~0.6–1.0 s** TTFT (~35× faster) |
| **Resuming an older 250K-tok thread** | Evicted → **~75–90 s** cold prefill | Reload `150` blocks (`3.06 GiB`) off NVMe → **~1.5–2.5 s** TTFT |
| **Heavy subagent / cron fan-out** | Subagents blow away your main coding thread's KV | Main threads quietly spill to NVMe and snap back in ~1 s when you return |

---

## Quick User Guide: Normal NVMe Hardware

This guide walks through configuring `MFlashKV-PLE-sm70-plus` in **local mode** (`TRANSPORT=local`) on a standard Linux workstation with an NVIDIA GPU (SM70+) and a **dedicated, spare NVMe SSD**.

> **Warning: Use a dedicated spare NVMe SSD—never your OS drive.**
> Unbinding a controller removes all `/dev/nvme*` block devices and filesystems on that drive while the module is loaded. Read-only access preserves existing data, but **any write (`write`, `bench_local`, or application writes) directly overwrites raw 4 KiB LBAs starting at LBA 0 and will destroy partitions/filesystems on that drive.**

### Prerequisites

- **OS / Kernel:** Linux x86-64 with `getconf PAGESIZE` = `4096` and matching kernel headers (`linux-headers-$(uname -r)`).
- **GPU & CUDA:** NVIDIA GPU SM70 or newer + CUDA Toolkit 12.2+.
  - *Volta (`sm_70`, e.g., V100) note:* Use **CUDA 12.8 or earlier** (CUDA 13 dropped `sm_70` codegen). On newer distros with GCC 15+, pass `CXX=g++-14` (or another NVCC-supported host compiler).
- **NVMe SSD:** Any NVMe drive you can safely take offline (consumer or enterprise, DRAM or DRAM-less).

### Step 1: Identify your spare NVMe SSD (`BDF` and `Serial`)

Find the PCI Bus-Device-Function (`SSD_BDF`) and serial number (`SSD_SERIAL`) of your spare NVMe drive, and confirm nothing is mounted or swapping on it:

```bash
lsblk -o NAME,SIZE,MODEL,SERIAL,MOUNTPOINTS
nvme list   # optional, if nvme-cli is installed
```

Suppose your spare drive is `nvme1`:

```bash
export SSD_DEV=nvme1
export SSD_BDF=$(basename "$(readlink -f /sys/class/nvme/${SSD_DEV}/device)")
export SSD_SERIAL=$(cat "/sys/class/nvme/${SSD_DEV}/serial" | xargs)
echo "Target SSD: BDF=$SSD_BDF  SERIAL=$SSD_SERIAL"

# Double-check nothing on this controller is mounted or used as swap
findmnt -S "/dev/${SSD_DEV}*" || true
swapon --show | grep "$SSD_DEV" || true
```

### Step 2: Unbind the SSD from Linux's native `nvme` driver

Unmount any filesystems on the drive first, then unbind it from the kernel `nvme` driver:

```bash
echo "$SSD_BDF" | sudo tee /sys/bus/pci/drivers/nvme/unbind
```

### Step 3: Build the local kernel module and CUDA initiator

No RDMA, OFED, or DOCA packages are needed for local mode.

```bash
# 1. Build the local NVMe target kernel module + target_ctl
make target TRANSPORT=local

# 2. Build libmflashkv_cuda.a and local tools (read, write, bench_local)
#    Adjust ARCH for your GPU: sm_70 (V100), sm_75 (Turing), sm_80/86 (Ampere),
#    sm_89 (Ada), sm_90 (Hopper), sm_120 (Blackwell).
make -j cuda-local ARCH=sm_70 DEPTH=256

# Example for V100 on a host with CUDA 12.8 + g++-14:
# make -j cuda-local CUDA=/usr/local/cuda-12.8 CXX=g++-14 ARCH=sm_70 DEPTH=256
```

Artifacts are written to `build/cuda-local/<ARCH>/d<DEPTH>/` (`libmflashkv_cuda.a`, `read`, `write`, `bench_local`).

### Step 4: Load `mflashkv_target.ko`

Load the kernel module for your unbound SSD. Choose flags matching your SSD and kernel:

| Module parameter | When to set it |
|---|---|
| `bdfs="$SSD_BDF" serials="$SSD_SERIAL"` | **Required.** Authenticates the exact controller to claim (all NVMe PCI vendors are accepted by default unless restricted via `vendor_ids=...`). |
| `enable_hmb=1` | Recommended for **DRAM-less NVMe SSDs** (allocates up to 64 MiB Host Memory Buffer for FTL metadata). Harmless no-op if the drive does not request HMB. |
| `shadow_db=1` | **Required on Linux 6.12+/7.x** (where `cudaHostRegisterIoMemory` is unavailable in NVIDIA drivers) and on consumer motherboards/PCIe topologies without direct GPU→NVMe MMIO BAR writes. |
| `queue_count=8` | Consumer NVMe drives typically support 4–16 I/O queue pairs (not the enterprise default of 160). If too high, `dmesg` reports the drive's exact limit. |
| `queue_depth=256` | Matches `DEPTH=256` from the CUDA build (valid values: `256`, `512`, `1024`, `2048`). |

```bash
sudo insmod target/mflashkv_target.ko \
    bdfs="$SSD_BDF" \
    serials="$SSD_SERIAL" \
    enable_hmb=1 \
    shadow_db=1 \
    queue_count=8 \
    queue_depth=256

# Verify takeover and HMB / queue setup in kernel logs
dmesg | grep -i mflashkv | tail -n 20
ls -l /dev/mflashkv_target
```

> **Tip:** On Volta (`sm_70`) and consumer platforms without GPU-peer DMA from the SSD, keep the default DRAM staging (`hbm=0`).

### Step 5: Smoke test and benchmark

**Safe read-only test** (reads 4 KiB LBA 0 from controller `0`, QID `1`, on GPU `0` without modifying the SSD):

```bash
sudo build/cuda-local/sm_70/d256/read --local 0 0 1 0 /tmp/lba0.bin
ls -lh /tmp/lba0.bin
```

**Multi-queue throughput & IOPS benchmark** (**destructive — overwrites the first `SIZE_MB` of the SSD**):

```bash
# Usage: bench_local [GPU=0] [INDEX=0] [QUEUES=4] [SIZE_MB=64]
sudo build/cuda-local/sm_70/d256/bench_local 0 0 4 64
```

`bench_local` validates data integrity and reports sequential/random 4 KiB IOPS as well as multi-page slab streaming bandwidth (`run_slab_batches`).

### Step 6: Using `/dev/mflashkv_target` inside Docker

Pass the target character device, `CAP_SYS_RAWIO` (required to claim a queue and map doorbells), and unlimited `memlock`:

```bash
docker run --gpus all \
    --device /dev/mflashkv_target \
    --cap-add SYS_RAWIO \
    --ulimit memlock=-1 \
    ...
```

### Step 7: Clean shutdown and restoring the SSD to Linux

Close all processes using `/dev/mflashkv_target`, stop the target controller, unload the module, and rebind the native `nvme` driver:

```bash
sudo target/target_ctl stop 0
sudo rmmod mflashkv_target
echo "$SSD_BDF" | sudo tee /sys/bus/pci/drivers/nvme/bind

# Confirm the drive is back under Linux
lsblk -o NAME,SIZE,MODEL,SERIAL
```

---

## Architecture & Upstream Reference

| Initiator | Data path | Public headers |
|---|---|---|
| [NVIDIA CUDA](#cuda-roce--remote) | A GPU warp drives a local NVMe queue (SM70+ via DRAM staging or SM90+ with TMA/HBM) or a RoCEv2 RC queue pair through DOCA GPUNetIO. | [Batch descriptors](include/mflashkv/batch.hpp), [CUDA API](include/mflashkv/cuda.hpp) |
| [AMD HIP](#hip) | HIP kernels drive RoCEv2 RC queue pairs through [ROCm XIO](https://github.com/ROCm/rocm-xio). | [Batch descriptors](include/mflashkv/batch.hpp), [HIP API](include/mflashkv/hip.hpp) |
| [Moore Threads MUSA](#musa) | A GPU kernel drives an mlx5 RoCEv2 RC queue pair directly. | [Batch descriptors](include/mflashkv/batch.hpp), [MUSA API](include/mflashkv/musa.hpp) |
| [Ascend 950 AIV](#ascend) | An AIV drives a dedicated UDMA queue to segments exported by a local CPU URMA endpoint. | [Batch descriptors](include/mflashkv/batch.hpp), [Ascend API](include/mflashkv/ascend.hpp) |

The application owns payload memory and chooses the link for each request. Every backend accepts the same descriptor array, device-side request counts and per-request status layout. Shared descriptors live in `mflashkv`. The `mflashkv::cuda`, `mflashkv::hip`, `mflashkv::musa` and `mflashkv::ascend` APIs supply connection setup and kernel launch on their native streams. [API and ownership](API_IOLINK.md) · [Transport design](DESIGN.md)

### Upstream News

- **[2026/12/15]** Added [Moore Threads MUSA support](#musa) for GPU-initiated NVMe reads and writes over RoCEv2.
- **[2026/12/15]** Added [AMD HIP support](#hip) for GPU-initiated NVMe reads and writes over RoCEv2 via [ROCm XIO](https://github.com/ROCm/rocm-xio).
- **[2026/12/14]** Released [PureLRU](#cuda-purelru), a standalone, high-performance LRU cache manager for GPUs.
- **[2026/12/10]** Added [GPU-initiated local NVMe I/O](#quick-user-guide-normal-nvme-hardware) for NVIDIA GPUs without an RDMA NIC.
- **[2026/12/06]** Open-sourced MFlashKV with support for [NVIDIA CUDA over RoCEv2](#cuda-roce--remote) and [Ascend AIV over UDMA](#ascend).

### SSD access while the target module is active

The `mflashkv_target.ko` kernel module runs on the SSD host. It takes exclusive control of the selected NVMe controller, creates I/O queues for the initiator and exposes its control interface at `/dev/mflashkv_target`. By default, the target accepts NVMe controllers from any vendor. Use [`vendor_ids`](target/README.md#shared-controller-parameters) to restrict the allowed vendors. Before takeover, unmount filesystems, disable swap on the controller and stop I/O to all its namespaces. Once the native `nvme` driver is unbound, Linux loses block-device access to those namespaces and their filesystems.

**Taking over the controller preserves the data on the SSD.** Module startup and shutdown reinitialize the controller and its in-memory queues without formatting or erasing the media. After a read-only session, stop the target, unload the module and rebind the native driver. Linux can then rediscover the original partitions and mount any previously intact filesystems.

**A write overwrites the selected block.** The `write` example bypasses the filesystem and counts 4 KiB blocks from the start of namespace 1. A block can hold file contents, a partition table or filesystem metadata. Overwriting metadata can make the entire filesystem unmountable. Rebinding the driver cannot undo a write. Run write tests on a dedicated offline SSD whose contents you can overwrite. [Target configuration](target/README.md)

### Build Matrix

Run `make` to list the available targets. Each initiator target builds its library and block I/O examples using its own SDK.

| Component | Requirements | Command |
|---|---|---|
| [CUDA PureLRU](#cuda-purelru) | C++17, CUDA Toolkit 12.2+ (12.8 max for SM70), Volta (SM70) or newer GPU | `make -j lru-cuda ARCH=sm_70` |
| CUDA local (SM70+) | Linux x86-64, Volta (SM70) or newer GPU, C++17, CUDA Toolkit 12.2+ (12.8 max for SM70) | `make -j cuda-local ARCH=sm_70 DEPTH=256` |
| CUDA with RoCE | Linux x86-64, Ampere (SM80) or newer GPU, RoCEv2 NIC supported by DOCA GPUNetIO verbs, C++17, CUDA Toolkit 12.2+, DOCA 3.4, libibverbs and libmlx5 development files, and GPUDirect RDMA peer-memory support for GPU buffer registration | `make -j cuda DEPTH=256` |
| HIP initiator | Linux x86-64, AMD GPU with ROCm and `hipcc`, C++17, a built [ROCm/rocm-xio](https://github.com/ROCm/rocm-xio) tree with the RDMA provider for the local RoCEv2 NIC, and DMA-BUF export of GPU memory for NIC registration | `make -j hip XIO=$ROCM_XIO DEPTH=256` |
| MUSA initiator | Linux x86-64, MTT S5000 (`mp_31`), MUSA Toolkit with `mcc`, C++17, mlx5 RoCEv2, libibverbs and libmlx5 development files, GPU memory registration (peer memory or DMA-BUF), and GPU mapping of the mlx5 doorbell | `make -j musa DEPTH=256` |
| Ascend initiator | Linux AArch64, Ascend 950 AIV, UDMA, CANN with Bisheng, matching ACLSHMEM source and library, HCCP headers, libRA and liburma | `make -j ascend` |
| SSD target | Kernel build tree matching the running kernel. For verbs, use OFED headers (default) or pass `OFED=` to use the kernel's RDMA headers. URMA requires UBCORE (`local` uses only the kernel headers). | `make target TRANSPORT=verbs` / `make target TRANSPORT=urma` / `make target TRANSPORT=local` |
| CUDA HBM target | Verbs or local target requirements plus the CUDA Toolkit | `make target-hbm` |

### CUDA PureLRU

[PureLRU](include/mflashkv/lru/cuda.hpp) is a standalone, high-performance LRU cache manager for GPU workloads. It tracks integer keys and physical slots on the GPU. The application owns the data and decides how to fill misses. The library builds independently of the NVMe target, network stack and inference framework.

```sh
make lru-cuda ARCH=sm_70   # or sm_80, sm_89, sm_90, sm_120
```

Include `<mflashkv/lru/cuda.hpp>` and link `build/lru/cuda/<ARCH>/libmflashkv_lru_cuda.a`. The API lives in `mflashkv::cuda`.

1. Create an empty pool with `create_lru`. Use `seed_lru` to describe pages already in memory, in order from least to most recently used.
2. Call `access_lru` with distinct keys and a device-side count. One cooperative kernel keeps hits in place, assigns missed keys to the oldest unreferenced slots and updates recency in input order. The same CUDA Graph can replay batches of different sizes.
3. Use the returned slots, miss flags and optional evicted keys to move data. The directory reflects reservations immediately. Order the corresponding fills before consuming the data. Device code can query `lru_view` without updating recency.
4. Finish outstanding work and retire graphs that reference the pool before calling `destroy_lru`.

### Examples

Run commands from the repository root. Each example uses controller index 0, queue ID 1, and a zero-based 4 KiB block number in namespace 1. Before loading a target, confirm that `getconf PAGESIZE` reports 4096 on the SSD host, verify `SSD_BDF` and `SSD_SERIAL`, then unbind the offline controller from its native driver and prevent automatic rebinding. Run `target_ctl` with `CAP_SYS_RAWIO` and access to `/dev/mflashkv_target`. Use a fresh, private directory for endpoint files, which contain access keys. [Target configuration](target/README.md)

#### CUDA (RoCE / Remote)

The [read](examples/cuda/read.cc) and [write](examples/cuda/write.cc) examples run a CUDA Graph. The commands below use a remote verbs target. For a local SSD on the GPU host, see the [Quick User Guide](#quick-user-guide-normal-nvme-hardware) above.

1. On the initiator, build the examples. `ARCH` defaults to `sm_90`. The default architecture and `DEPTH=256` put `libmflashkv_cuda.a`, `read`, `write` and `bench_local` in `build/cuda/sm_90/d256/`. Set `ARCH` to match the GPU (e.g. `sm_70` for V100, `sm_80` for A100, `sm_89` for L40S). For a space-separated list of architectures, the build generates native code for each and joins their names with `+` in the output path. PTX targets the first architecture, with a minimum of `compute_90` to preserve TMA and native DMA write ordering on Hopper and newer GPUs. `DEPTH` selects the maximum queue depth (256, 512, 1024 or 2048, default 2048). Build callers with the same `MFLASHKV_IO_DEPTH`.

   ```sh
   ARCH=sm_90  # sm_80 for A100, sm_89 for L40S
   make -j cuda ARCH="$ARCH" DEPTH=256
   ```

   With `BUILD=DIR`, `make cuda` writes its library and examples to `DIR`, and `make cuda-local` writes them to `DIR/cuda-local`.

2. On the SSD host, load the DRAM-backed target with its local HCA and RoCEv2 GID index. Export the endpoint and copy it to `$RUN_DIRECTORY/target.bin` on the initiator. For an HBM-backed target, follow the [HBM setup](target/README.md#verbs-target-with-hbm).

   ```sh
   make target TRANSPORT=verbs
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$TARGET_HCA" gid_index="$TARGET_GID_INDEX" queue_count=1 queue_depth=256
   target/target_ctl prepare 0 1 "$RUN_DIRECTORY/target.bin"
   ```

3. On the initiator, use its local GPU, HCA and GID index. Choose one command per connection. A read saves the block to `$RUN_DIRECTORY/block.bin`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   "build/cuda/$ARCH/d256/read" "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK"
   ```

   ```sh
   "build/cuda/$ARCH/d256/write" "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK" "$INPUT_FILE"
   ```

4. The program creates `$RUN_DIRECTORY/peer.bin` and waits. Copy the file to the SSD host's run directory, connect the target there, then press Enter on the initiator. The program exits after the transfer completes.

   ```sh
   target/target_ctl connect 0 1 "$RUN_DIRECTORY/peer.bin"
   ```

#### Local SSD (Hopper TMA / HBM Notes)

The default target (`TRANSPORT=verbs`) serves local CUDA links and RoCE links from CUDA, HIP or MUSA on separate QIDs of the same SSD. For local access alone, `make target TRANSPORT=local` builds without RDMA dependencies.

For reads, `finish` uses 16 warps to copy staging slots to the requested addresses: Hopper and newer GPUs (`sm_90+`) load each 4 KiB page into shared memory with TMA, Ampere and Ada (`sm_80`/`sm_89`) use `cp.async`, and Volta (`sm_70`) uses a direct warp-coalesced 128-bit copy path.

Slots default to DRAM. For GPU HBM, build with `make target-hbm TRANSPORT=local`, load with `hbm=1`, then run `target/target_hbm "$GPU" 0 1` and wait for `HBM READY`. HBM requires SSD peer DMA. On pre-Hopper GPUs, [HBM reads](API_IOLINK.md#local-ssd) use one extra NVMe read per wave to make incoming writes visible to the GPU. The helper owns the HBM allocation for the session. Close local links before stopping the target. A closed QID becomes available again when the target is reinitialized.

#### HIP

The [read](examples/hip/read.cc) and [write](examples/hip/write.cc) examples use the same remote verbs target as CUDA. The SSD host requires an `mlx5` NIC. On the initiator, the [HIP backend](https://github.com/MiniMax-AI/MFlashKV/pull/8) was tested with `mlx5` on hardware and `ionic` in emulation.

1. On the initiator, build rocm-xio with the provider for the local NIC. For `mlx5`, use [`7c40284`](https://github.com/ROCm/rocm-xio/pull/243) or later. Set `ROCM_XIO` to the root of the built tree. `XIO` defaults to `~/rocm-xio` and the provider defines are read from its `build/CMakeCache.txt`. `ARCH` defaults to `native` and takes a space-separated list of GPU architectures. The defaults and `DEPTH=256` put `libmflashkv_hip.a`, `read` and `write` in `build/hip/native/d256/`.

   ```sh
   make -j hip XIO="$ROCM_XIO" DEPTH=256
   ```

2. On the SSD host, prepare the verbs target as in step 2 of the [CUDA](#cuda-roce--remote) example and copy its endpoint to `$RUN_DIRECTORY/target.bin` on the initiator.

3. On the initiator, use its local GPU and HCA. rocm-xio selects the RoCEv2 GID on port 1 of that HCA. Choose one command per connection.

   ```sh
   build/hip/native/d256/read "$RUN_DIRECTORY" "$GPU" "$HCA" "$BLOCK"
   ```

   ```sh
   build/hip/native/d256/write "$RUN_DIRECTORY" "$GPU" "$HCA" "$BLOCK" "$INPUT_FILE"
   ```

4. Exchange `$RUN_DIRECTORY/peer.bin` and connect the target as in step 4 of the CUDA example, then press Enter on the initiator.

#### MUSA

The [read](examples/musa/read.cc) and [write](examples/musa/write.cc) examples use an MTT S5000 (`mp_31`) and mlx5 RoCEv2 with the same DRAM-backed verbs target as CUDA.

1. Build the library and examples. Set `MUSA` if the toolkit is not installed at `/usr/local/musa`.

   ```sh
   make -j musa DEPTH=256
   ```

2. Prepare the target and copy `target.bin` as in step 2 of the CUDA RoCE example.

3. Choose one command per connection. A read saves `$RUN_DIRECTORY/block.bin`. A write overwrites the selected block with exactly 4096 bytes from `$INPUT_FILE`.

   ```sh
   build/musa/mp_31/d256/read "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK"
   ```

   ```sh
   build/musa/mp_31/d256/write "$RUN_DIRECTORY" "$GPU" "$HCA" "$GID_INDEX" "$BLOCK" "$INPUT_FILE"
   ```

4. Exchange `$RUN_DIRECTORY/peer.bin` and connect the target as in step 4 of the CUDA example, then press Enter on the initiator.

#### Ascend

The [read](examples/ascend/read.cc) and [write](examples/ascend/write.cc) examples use AIV/UDMA and a DRAM-backed target on the same host. They run two ACLSHMEM ranks on distinct ACL device ordinals. Rank 0 (`DEVICE`) owns the link. Rank 1 (`PEER_DEVICE`) participates in symmetric allocation and runtime setup and teardown.

1. In Bash, load CANN and build `libmflashkv_ascend.so`, `read` and `write` in `build/ascend/`. Use ACLSHMEM headers from the source revision used to build the installed library. The build has been verified with CANN 9.2.0 and HCCP headers from hcomm 9.2.2.

   ```bash
   source /path/to/cann/set_env.sh
   export SHMEM_SRC=/path/to/shmem  # checkout containing src/device/gm2gm/engine/shmemi_device_udma.h
   export SHMEM_PREFIX="$SHMEM_SRC/install/shmem"  # or the prefix containing lib/libshmem.so
   export HCCP_INCLUDE=/path/to/hcomm/src/base_comm/resources/hccp/inc/network  # hcomm tag v9.2.2
   export LD_LIBRARY_PATH="$SHMEM_PREFIX/lib:$LD_LIBRARY_PATH"
   make -j ascend
   ```

   Follow the [ACLSHMEM source build guide](https://github.com/hicann/shmem/blob/master/docs/quickstart_en.md) for Ascend 950. Only the [HCCP headers](https://github.com/hicann/hcomm/tree/v9.2.2/src/base_comm/resources/hccp/inc/network) (`hccp_ctx.h`, `hccp_async.h`, `hccp_async_ctx.h`) come from hcomm; `libra.so` comes from CANN. To check these paths without compiling, run `make -C src/ascend check-deps`. Passing this check does not verify hardware support or version compatibility.

2. Build the UDMA target and load it with the CPU URMA device (`CPU_UDMA`) and its EID (`CPU_EID`). The backend uses depth 256. Set `ENDPOINT` to a new file path in the private run directory. The initiator needs read access to this file.

   ```sh
   make target TRANSPORT=urma
   sudo insmod target/mflashkv_target.ko bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
       hca="$CPU_UDMA" urma_eid="$CPU_EID" queue_count=1 queue_depth=256
   target/target_ctl prepare-urma 0 1 "$ENDPOINT"
   ```

3. Set `PHYSICAL_DEVICE` to the HCCP device ID for rank 0 and `NPU_EID` to its source EID in IPv6 text form. Set `BLOCK` to the decimal block number. Both ranks use the same free bootstrap port and endpoint.

   ```sh
   export SHMEM_UID_SESSION_ID=127.0.0.1:49001
   run_block() {
       local exe="$1" file="$2" peer rc=0
       local args=("tcp://$SHMEM_UID_SESSION_ID" "$ENDPOINT" "$CPU_UDMA"
                   "$PHYSICAL_DEVICE" "$NPU_EID" "$BLOCK" "$file")
       "$exe" 1 "$PEER_DEVICE" "${args[@]}" &
       peer=$!
       "$exe" 0 "$DEVICE" "${args[@]}" || rc=$?
       wait "$peer" || return $?
       return "$rc"
   }
   ```

4. Choose one command per freshly prepared queue. A read creates or replaces `output.bin` after successful completion. A write overwrites the selected block with the 4096 bytes in `input.bin`. Before reusing the queue, stop and reinitialize the target and prepare a fresh endpoint file. Choose a free port in `SHMEM_UID_SESSION_ID` for each new pair of ranks.

   ```sh
   run_block build/ascend/read output.bin
   ```

   ```sh
   run_block build/ascend/write input.bin
   ```

### Restore the SSD

After the initiator exits, run `target/target_ctl stop 0` on the SSD host. Once STOP succeeds, wait for any HBM owner to exit, unload `mflashkv_target`, rebind the native NVMe driver and verify the device identity. If STOP fails, keep the module and its active memory in place, resolve the error and retry.
