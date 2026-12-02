#pragma once

#include "pcie.h"

#include <ATen/ATen.h>
#include <c10/cuda/CUDAStream.h>
#include <vector>

namespace cache_dit::overlap::fp8 {

// Plans for the same TP group share one set of IPC slots and one ordered communication stream.
class PcieWorkspace {
 public:
  PcieWorkspace(std::vector<at::Tensor> slabs, int rank);
  void reduce_(const at::Tensor& partial) const;

  const std::vector<at::Tensor> slabs;
  const c10::Device device;
  const c10::cuda::CUDAStream comm;
  IpcGroup ipc;
};
}  // namespace cache_dit::overlap::fp8
