// Adapted from FlashOverlap's Apache-2.0 TunedRows implementation in src/overlap/sm120/gemm_fp8.cu.
#include "overlap.h"

#include <algorithm>
#include <stdexcept>
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"

namespace cache_dit::overlap::fp8 {
namespace {
using Element = cutlass::float_e4m3_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Arch = cutlass::arch::Sm120;
using TensorOp = cutlass::arch::OpClassTensorOp;
using Cluster = cute::Shape<cute::_1, cute::_1, cute::_1>;
using Static = cutlass::gemm::StaticPersistentScheduler;

void check(cutlass::Status status) {
  if (status != cutlass::Status::kSuccess) throw std::runtime_error(cutlassGetStatusString(status));
}

struct Problem {
  int m, n, k;
  const void* a;
  const void* b;
  void* out;
  int device, sm_count;
  cudaStream_t stream;

  template <int TileM, int TileN, int TileK, bool Transposed = false, class Scheduler = void>
  void launch() const {
    using Tile = cute::Shape<cute::Int<TileM>, cute::Int<TileN>, cute::Int<TileK>>;
    using DLayout = std::conditional_t<Transposed, Col, Row>;
    using Epi = typename cutlass::epilogue::collective::CollectiveBuilder<
      Arch, TensorOp, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto, float, float,
      void, DLayout, 16, Element, DLayout, 16,
      cutlass::epilogue::TmaWarpSpecializedCooperative>::CollectiveOp;
    using Main = typename cutlass::gemm::collective::CollectiveBuilder<
      Arch, TensorOp, Element, Row, 16, Element, Col, 16, float, Tile, Cluster,
      cutlass::gemm::collective::StageCountAutoCarveout<sizeof(typename Epi::SharedStorage)>,
      cutlass::gemm::KernelTmaWarpSpecializedCooperative>::CollectiveOp;
    using Kernel =
      cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Epi, Scheduler>;
    static_assert(Kernel::SharedStorageSize <= cutlass::arch::sm120_smem_capacity_bytes);
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    typename Gemm::Arguments args{};
    const int rows = Transposed ? n : m;
    const int cols = Transposed ? m : n;
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = {rows, cols, k, 1};
    args.mainloop = {static_cast<const Element*>(Transposed ? b : a),
                     {k, cute::_1{}, int64_t(rows) * k},
                     static_cast<const Element*>(Transposed ? a : b),
                     {k, cute::_1{}, int64_t(cols) * k}};
    args.epilogue.ptr_D = static_cast<Element*>(out);
    // A column-major view of D^T writes the caller's row-major bytes directly.
    if constexpr (Transposed)
      args.epilogue.dD = {cute::_1{}, n, int64_t(m) * n};
    else
      args.epilogue.dD = {n, cute::_1{}, int64_t(m) * n};
    args.hw_info.device_id = device;
    args.hw_info.sm_count = sm_count;
    args.scheduler.raster_order = Kernel::TileScheduler::RasterOrderOptions::AlongN;
    args.scheduler.max_swizzle_size = 0;
    Gemm gemm;
    check(gemm.can_implement(args));
    check(gemm.initialize(args, nullptr, stream));
    check(gemm.run(stream));
  }
};
}  // namespace

void gemm_rows(int rows, int n, int k, const void* a, const void* b, void* out, int device,
               int sm_count, cudaStream_t stream) {
  Problem p{rows, n, k, a, b, out, device, sm_count, stream};
  if (rows <= 32) return p.launch<128, 32, 128, true>();
  if (rows <= 64) return p.launch<128, 64, 128, true>();
  if (rows <= 128) return p.launch<128, 128, 128>();
  p.sm_count = std::max(1, sm_count - kCommCtas);
  if (rows < 1024) return p.launch<128, 64, 128, true, Static>();
  if (rows < 2048) return p.launch<128, 128, 128, false, Static>();
  p.launch<256, 128, 64, false, Static>();
}
}  // namespace cache_dit::overlap::fp8
