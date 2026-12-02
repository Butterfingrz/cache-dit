#include "overlap.h"
#include "workspace.h"
#include "../../fp8/fp8.h"
#include "../../fp8/gemm.h"

#include <ATen/MemoryOverlap.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/csrc/utils/pybind.h>
#include <pybind11/stl.h>
#include <algorithm>

namespace cache_dit::overlap::fp8 {
namespace {
namespace native = ::cache_dit::fp8;
constexpr int kUnitE4m3 = -1;

int64_t workspace_bytes(int64_t whole_bytes, int size, bool isolated_tp) {
  TORCH_CHECK(whole_bytes > 0 && whole_bytes % 16 == 0, "Expected complete 16-byte packs");
  TORCH_CHECK(size == 2 || size == 4 || size == 8, "Expected a TP2/4/8 group");
  // ## TODO Measure the large-message crossover on the full-speed PCIe switch.
  if (!isolated_tp && whole_bytes > 256 * 1024) return 0;
  return kHeaderBytes + 2 * size * std::min<int64_t>(whole_bytes, 4 << 20);
}

class Plan {
 public:
  Plan(std::shared_ptr<PcieWorkspace> workspace, int m, int n, int k, std::vector<int> rows,
       int mode, bool isolated_tp)
      : workspace_(std::move(workspace)), m_(m), n_(n), k_(k), rows_(std::move(rows)), mode_(mode) {
    TORCH_CHECK(mode >= kUnitE4m3 && mode <= native::kPerBlock, "Invalid FP8 scale mode");
    const int k_align = mode == native::kPerBlock ? 128 : 16;
    const int n_align = mode == native::kPerRow || mode == native::kPerTensor ? 8 : k_align;
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && n % n_align == 0 && k % k_align == 0,
                "Invalid physical M/N/K for this FP8 mode");
    int remaining = m;
    for (const int count : rows_) {
      TORCH_CHECK(count > 0 && count <= remaining, "Invalid row plan");
      remaining -= count;
    }
    TORCH_CHECK(remaining == 0, "Row plan must cover M");
    const auto& ipc = workspace_->ipc;
    TORCH_CHECK(isolated_tp || ipc.size == 2, "TP4/TP8 require an explicit isolated plan");
    TORCH_CHECK(
      workspace_bytes(int64_t(m) * n * (mode == kUnitE4m3 ? 1 : 2), ipc.size, isolated_tp) > 0,
      "Automatic direct write exceeds 256 KiB");
    sm_count_ = at::cuda::getDeviceProperties(workspace_->device.index())->multiProcessorCount;
  }

  void run(const at::Tensor& a, const at::Tensor& b, const at::Tensor& out) const {
    TORCH_CHECK(mode_ == kUnitE4m3, "Expected a unit-scale E4M3 plan");
    run_rows(a, b, out, nullptr, nullptr);
  }

  void run_scaled(const at::Tensor& a, const at::Tensor& b, const at::Tensor& sx,
                  const at::Tensor& sw, const at::Tensor& out) const {
    TORCH_CHECK(mode_ != kUnitE4m3, "Expected a scaled BF16 plan");
    for (const auto& scale : {sx, sw}) {
      TORCH_CHECK(scale.device() == workspace_->device && scale.scalar_type() == at::kFloat &&
                    scale.is_contiguous(),
                  "Expected contiguous FP32 scales on the plan device");
      at::assert_no_overlap(out, scale);
    }
    if (mode_ == native::kPerBlock) {
      TORCH_CHECK(sx.sizes() == at::IntArrayRef({m_, k_ / 128}) &&
                    sw.sizes() == at::IntArrayRef({n_ / 128, k_ / 128}),
                  "Invalid block scale tables");
    } else if (mode_ == native::kPerRow) {
      TORCH_CHECK(sx.sizes() == at::IntArrayRef({m_}) && sw.sizes() == at::IntArrayRef({n_}) &&
                    uintptr_t(sw.data_ptr()) % 16 == 0,
                  "Invalid per-row scale vectors");
    } else {
      TORCH_CHECK(sx.numel() == 1 && sw.numel() == 1, "Expected one scale per tensor");
    }
    run_rows(a, b, out, sx.data_ptr<float>(), sw.data_ptr<float>());
  }

 private:
  void run_rows(const at::Tensor& a, const at::Tensor& b, const at::Tensor& out, const float* sx,
                const float* sw) const {
    TORCH_CHECK(a.sizes() == at::IntArrayRef({m_, k_}) && b.sizes() == at::IntArrayRef({n_, k_}) &&
                  out.sizes() == at::IntArrayRef({m_, n_}),
                "Expected A[M,K], W[N,K], D[M,N]");
    TORCH_CHECK(a.scalar_type() == at::kFloat8_e4m3fn && b.scalar_type() == at::kFloat8_e4m3fn &&
                  out.scalar_type() == (sx ? at::kBFloat16 : at::kFloat8_e4m3fn),
                "Invalid dtype");
    for (const auto& tensor : {a, b, out}) {
      TORCH_CHECK(tensor.device() == workspace_->device && tensor.is_contiguous() &&
                    uintptr_t(tensor.data_ptr()) % 16 == 0,
                  "Expected aligned contiguous tensors");
    }
    at::assert_no_overlap(out, a);
    at::assert_no_overlap(out, b);
    const auto& ipc = workspace_->ipc;
    const c10::cuda::CUDAGuard guard(workspace_->device);
    const auto compute = at::cuda::getCurrentCUDAStream();
    const auto comm = workspace_->comm;
    at::cuda::CUDAEvent ready;
    int64_t lo = 0;
    const int64_t row_bytes = n_ * int64_t(out.element_size());
    for (const int rows : rows_) {
      auto* dst = static_cast<char*>(out.data_ptr()) + lo * row_bytes;
      const auto* input = static_cast<const char*>(a.data_ptr()) + lo * k_;
      if (mode_ == native::kPerRow) {
        native::launch_fp8_gemm_per_row(input, b.data_ptr(), sx + lo, sw, nullptr, dst, rows, n_,
                                        k_, compute);
      } else if (mode_ == native::kPerTensor) {
        native::launch_fp8_gemm_per_tensor(input, b.data_ptr(), sx, sw, nullptr, dst, rows, n_, k_,
                                           compute);
      } else if (mode_ == native::kPerBlock) {
        const int blocks = k_ / 128;
        native::launch_fp8_gemm_per_block(input, b.data_ptr(), sx + lo * blocks, sw, nullptr, dst,
                                          rows, n_, k_, blocks, compute);
      } else {
        gemm_rows(rows, n_, k_, input, b.data_ptr(), dst, workspace_->device.index(), sm_count_,
                  compute);
      }
      ready.record(compute);
      ready.block(comm);
      const int64_t bytes = rows * row_bytes;
      for (int64_t offset = 0; offset < bytes; offset += ipc.capacity) {
        const int chunk = std::min<int64_t>(bytes - offset, ipc.capacity);
        if (sx) {
          C10_CUDA_CHECK(
            reduce_bf16_chunk(reinterpret_cast<__nv_bfloat16*>(dst + offset), chunk, ipc, comm));
        } else {
          C10_CUDA_CHECK(reduce_chunk(dst + offset, chunk, ipc, comm));
        }
      }
      lo += rows;
    }
    ready.record(comm);
    ready.block(compute);
  }
  std::shared_ptr<PcieWorkspace> workspace_;
  int m_, n_, k_;
  std::vector<int> rows_;
  int mode_, sm_count_;
};
}  // namespace

void register_overlap_ops(pybind11::module_& ops) {
  pybind11::class_<PcieWorkspace, std::shared_ptr<PcieWorkspace>>(ops, "_Fp8Bf16PcieWorkspace")
    .def(pybind11::init<std::vector<at::Tensor>, int>())
    .def("reduce_", &PcieWorkspace::reduce_);
  pybind11::class_<Plan>(ops, "_Fp8GemmAllReducePlan")
    .def(
      pybind11::init<std::shared_ptr<PcieWorkspace>, int, int, int, std::vector<int>, int, bool>())
    .def_static("workspace_bytes", &workspace_bytes)
    .def("run", &Plan::run)
    .def("run_scaled", &Plan::run_scaled);
}
}  // namespace cache_dit::overlap::fp8
