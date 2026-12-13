# Porting Notes: Regular NVMe SSDs + SM70 (V100) / SM80–SM89 GPUs

This branch (`port/sm70-regular-nvme`) extends MFlashKV's `cuda-local` and `target` (`TRANSPORT=local`) paths to run on standard consumer/enterprise NVMe SSDs and pre-Hopper NVIDIA GPUs (Volta SM70 through Ada SM89), as well as Linux 6.19+/7.x kernels.

## Summary of Changes

1. **CUDA SM70–SM89 Local Initiator (`src/cuda/local.cuh`, `src/cuda/local_host.cc`, `src/cuda/Makefile`)**
   - Lowered `gpu.major` requirement in `open_local_link()` from `9` (Hopper) to `7` (Volta V100).
   - Guarded Hopper TMA (`cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes`) and Ampere `mbarrier` with `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && !defined(MFLASHKV_NO_TMA)`.
   - Added a direct warp-coalesced 128-bit (`uint4`) copy fallback for SM70–SM89 (ordered against SSD DMA writes by `ld.acquire.sys.global.u64` on the NVMe CQE), reducing `LocalReadScratch` dynamic shared memory from ~65 KiB to <256 bytes.
   - Automatically enables `-DMFLASHKV_NO_TMA` in `src/cuda/Makefile` when `ARCH` contains no `sm_90+` target.

2. **Regular & DRAM-less NVMe SSD Target (`target/mflashkv_target.c`)**
   - Added `allow_any_vendor=1` module parameter (still strictly authenticated by explicit `bdfs` + `serials` and `PCI_CLASS_STORAGE_EXPRESS`).
   - Added opt-in `enable_hmb=1` module parameter to allocate an NVMe Host Memory Buffer (up to 64 MiB, respecting `hmpre`/`hmmin`/`hmminds`) for DRAM-less consumer NVMe SSDs (e.g. MAXIO MAP1202).
   - Added opt-in `shadow_db=1` host-DRAM shadow doorbell (`target/transport_local.h`, `src/cuda/local_host.cc`) with a per-claimed-queue adaptive kernel watcher thread so local mode works on Linux 6.12+/7.x kernels where NVIDIA's `os_lookup_user_io_memory()` stubs out `cudaHostRegisterIoMemory` (and across consumer root complexes without GPU→NVMe P2P MMIO routing).
   - Improved `-ENOSPC` diagnostic to report the controller's actual max SQ/CQ queue pairs when `queue_count` exceeds consumer controller limits.
   - Added Linux 6.19+/7.x compatibility for `dma_buf_attach_ops.invalidate_mappings` (renamed from `move_notify`).

## Build & Load Example (V100 SM70 + Consumer NVMe SSD)

```bash
# 1. Build local kernel module (no OFED / DOCA required)
make target TRANSPORT=local

# 2. Build CUDA local initiator for V100 (requires CUDA 12.8; CUDA 13 dropped sm_70)
make -j cuda-local CUDA=/usr/local/cuda-12.8 CXX=g++-14 ARCH=sm_70 DEPTH=256

# 3. Unbind dedicated offline SSD from native nvme driver
echo "$SSD_BDF" | sudo tee /sys/bus/pci/drivers/nvme/unbind

# 4. Load target (DRAM staging hbm=0 is required on V100; enable_hmb=1 for DRAM-less SSDs;
#    shadow_db=1 for Linux 6.12+/7.x drivers where cudaHostRegisterIoMemory is unavailable)
sudo insmod target/mflashkv_target.ko \
    bdfs="$SSD_BDF" serials="$SSD_SERIAL" \
    allow_any_vendor=1 enable_hmb=1 shadow_db=1 queue_count=8 queue_depth=256
```
