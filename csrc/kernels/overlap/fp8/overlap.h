#pragma once

#include "pcie.h"

namespace pybind11 {
class module_;
}

namespace cache_dit::overlap::fp8 {
void gemm_rows(int rows, int n, int k, const void* a, const void* b, void* out, int device,
               int sm_count, cudaStream_t stream);
cudaError_t reduce_chunk(void* out, int bytes, const IpcGroup& group, cudaStream_t stream);
void register_overlap_ops(pybind11::module_& ops);
}  // namespace cache_dit::overlap::fp8
