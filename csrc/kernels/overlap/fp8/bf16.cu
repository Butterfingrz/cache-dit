#include "pcie.cuh"

namespace cache_dit::overlap::fp8 {
struct Bf16RsPair {
  uint32_t bits;
};
}  // namespace cache_dit::overlap::fp8

namespace flashinfer::comm::pcie_ipc {
using cache_dit::overlap::fp8::Bf16RsPair;

template <>
struct ZeroBits<Bf16RsPair> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(Bf16RsPair& pair) {
  pair.bits = __vaddus2(pair.bits, Bf16Pair::kLaneOnes);
}

using Bf16RsPack = PackTraits<Bf16RsPair>::Pack;

// RS and AG both read published words. On either read, 0 decodes to the reserved 0xffff
// halfword, while valid wire values decode into [0,0xfffe].
template <>
__device__ __forceinline__ Bf16RsPack load_pack_volatile<Bf16RsPair>(const Bf16RsPack* base,
                                                                     int idx) {
  const uint4 raw = load_u4_volatile(reinterpret_cast<const uint4*>(base), idx);
  return {{{__vsub2(raw.x, Bf16Pair::kLaneOnes)},
           {__vsub2(raw.y, Bf16Pair::kLaneOnes)},
           {__vsub2(raw.z, Bf16Pair::kLaneOnes)},
           {__vsub2(raw.w, Bf16Pair::kLaneOnes)}}};
}

template <>
__device__ __forceinline__ bool is_pos_zero(Bf16RsPair pair) {
  return has_pos_zero_u16x2(~pair.bits);
}

template <>
__device__ __forceinline__ Bf16RsPack add_pack<Bf16RsPair>(Bf16RsPack a, Bf16RsPack b) {
#pragma unroll
  for (int i = 0; i < PackTraits<Bf16RsPair>::kPackElems; ++i) {
    a.data[i].bits = add_bfloat162_u32(a.data[i].bits, b.data[i].bits);
  }
  return a;
}
}  // namespace flashinfer::comm::pcie_ipc

namespace cache_dit::overlap::fp8 {
cudaError_t reduce_bf16_chunk(__nv_bfloat16* partial, int bytes, const IpcGroup& group,
                              cudaStream_t stream) {
  return reduce_pcie_chunk<Bf16Pair, Bf16RsPair>(partial, bytes, group, stream);
}
}  // namespace cache_dit::overlap::fp8
