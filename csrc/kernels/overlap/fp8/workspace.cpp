#include "workspace.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <climits>
#include <set>

namespace cache_dit::overlap::fp8 {

PcieWorkspace::PcieWorkspace(std::vector<at::Tensor> mappings, int rank)
    : slabs(std::move(mappings)),
      device(slabs.at(rank).device()),
      comm(c10::cuda::getStreamFromPool(true, device.index())) {
  const int size = slabs.size();
  TORCH_CHECK(device.is_cuda() && (size == 2 || size == 4 || size == 8),
              "Expected CUDA mappings for TP2, TP4 or TP8");
  const auto* props = at::cuda::getDeviceProperties(device.index());
  TORCH_CHECK(props->major == 12 && props->minor == 0, "PCIe overlap requires SM120");
  const int64_t scratch = slabs[rank].numel() - kHeaderBytes;
  TORCH_CHECK(scratch > 0 && scratch % (2 * size * 16) == 0 && scratch / (2 * size) <= INT_MAX,
              "Invalid IPC slab capacity");
  ipc = {rank, size, static_cast<int>(scratch / (2 * size)), {}};
  std::set<void*> addresses;
  for (int i = 0; i < size; ++i) {
    const auto& slab = slabs[i];
    TORCH_CHECK(slab.device() == device && slab.scalar_type() == at::kByte && slab.dim() == 1 &&
                  slab.numel() == slabs[rank].numel() && slab.is_contiguous() &&
                  reinterpret_cast<uintptr_t>(slab.data_ptr()) % 16 == 0,
                "Invalid mapped IPC slab");
    ipc.slabs[i] = slab.data_ptr();
    TORCH_CHECK(addresses.insert(ipc.slabs[i]).second, "Each rank needs a distinct IPC slab");
  }
}

void PcieWorkspace::reduce_(const at::Tensor& partial) const {
  const auto bytes = partial.nbytes();
  TORCH_CHECK(partial.device() == device && partial.scalar_type() == at::kBFloat16 &&
                partial.is_contiguous() &&
                reinterpret_cast<uintptr_t>(partial.data_ptr()) % 16 == 0,
              "Expected aligned contiguous BF16 on the workspace device");
  TORCH_CHECK(bytes > 0 && bytes % 16 == 0 && bytes <= static_cast<size_t>(ipc.capacity),
              "Expected complete 16-byte packs within the workspace capacity");
  for (const auto& slab : slabs) at::assert_no_overlap(partial, slab);
  const c10::cuda::CUDAGuard guard(device);
  C10_CUDA_CHECK(reduce_bf16_chunk(reinterpret_cast<__nv_bfloat16*>(partial.data_ptr()), bytes, ipc,
                                   at::cuda::getCurrentCUDAStream()));
}

}  // namespace cache_dit::overlap::fp8
