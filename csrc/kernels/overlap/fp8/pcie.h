#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

struct __nv_bfloat16;

namespace cache_dit::overlap::fp8 {

constexpr int kCommCtas = 4;
constexpr int kHeaderBytes = 512;

struct IpcGroup {
  int rank, size, capacity;
  void* slabs[8];
};

// The caller submits aligned BF16 packs on the TP group stream, up to group.capacity bytes.
cudaError_t reduce_bf16_chunk(__nv_bfloat16* partial, int bytes, const IpcGroup& group,
                              cudaStream_t stream);

}  // namespace cache_dit::overlap::fp8
