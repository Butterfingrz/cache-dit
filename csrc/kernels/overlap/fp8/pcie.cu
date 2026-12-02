#include "overlap.h"
#include <cuda_fp8.h>
#include "pcie.cuh"

namespace cache_dit::overlap::fp8 {
struct E4m3x4 {
  uint32_t bits;
};
struct RsWord {
  uint32_t bits;
};
}  // namespace cache_dit::overlap::fp8

namespace flashinfer::comm::pcie_ipc {
using cache_dit::overlap::fp8::E4m3x4;
using cache_dit::overlap::fp8::RsWord;

// A volatile 128-bit pack can arrive one 32-bit word at a time. Zero is
// the upstream "empty" word. Escape four +zeros with a reserved all-NaN word
// so that real -0 and mixed-sign zero sums survive a round trip.
constexpr uint32_t kZeroEscape = 0x7f7f7f7fu;

template <>
struct ZeroBits<E4m3x4> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(E4m3x4& v) {
  v.bits = v.bits == 0 ? kZeroEscape : (v.bits == kZeroEscape ? 0xffffffffu : v.bits);
}

__device__ __forceinline__ uint16_t sum_e4m3x2(uint16_t a, uint16_t b) {
  __half2 x = __nv_cvt_fp8x2_to_halfraw2(a, __NV_E4M3);
  __half2 y = __nv_cvt_fp8x2_to_halfraw2(b, __NV_E4M3);
  return __nv_cvt_halfraw2_to_fp8x2(__hadd2_rn(x, y), __NV_SATFINITE, __NV_E4M3);
}

template <>
__device__ __forceinline__ PackTraits<E4m3x4>::Pack add_pack<E4m3x4>(PackTraits<E4m3x4>::Pack a,
                                                                     PackTraits<E4m3x4>::Pack b) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t local = a.data[i].bits;
    const uint32_t remote = b.data[i].bits == kZeroEscape ? 0u : b.data[i].bits;
    a.data[i].bits =
      uint32_t(sum_e4m3x2(local, remote)) | (uint32_t(sum_e4m3x2(local >> 16, remote >> 16)) << 16);
  }
  return a;
}

// Flat RS+AG publishes the reduced value a second time. Decode every completed
// word, including the copy ultimately written by a non-owner rank. Keep an
// in-register invalid tag while a 128-bit poll has only partly arrived.
constexpr uint32_t kMissing = 0xffffffffu;
constexpr uint32_t kCanonicalNaNs = 0x7f7f7f7fu;

template <>
struct ZeroBits<RsWord> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(RsWord& v) {
  v.bits = v.bits == 0 ? kMissing : (v.bits == kMissing ? kCanonicalNaNs : v.bits);
}

template <>
__device__ __forceinline__ bool is_pos_zero(RsWord v) {
  return v.bits == kMissing;
}

using RsPack = PackTraits<RsWord>::Pack;
template <>
__device__ __forceinline__ RsPack load_pack_volatile<RsWord>(const RsPack* base, int idx) {
  const uint4 raw = load_u4_volatile(reinterpret_cast<const uint4*>(base), idx);
  RsPack v{{{raw.x}, {raw.y}, {raw.z}, {raw.w}}};
#pragma unroll
  for (auto& word : v.data) {
    if (word.bits == kMissing)
      word.bits = 0;
    else if (word.bits == 0)
      word.bits = kMissing;
  }
  return v;
}

template <int Size>
__device__ __forceinline__ RsPack sum_ranks(const RsPack (&values)[Size]) {
  RsPack out{};
#pragma unroll
  for (int word = 0; word < 4; ++word) {
#pragma unroll
    for (int shift = 0; shift < 32; shift += 16) {
      // Starting with rank zero preserves an all-negative-zero reduction.
      float2 sum = __half22float2(__nv_cvt_fp8x2_to_halfraw2(
        static_cast<uint16_t>(values[0].data[word].bits >> shift), __NV_E4M3));
#pragma unroll
      for (int rank = 1; rank < Size; ++rank) {
        const uint16_t bytes = values[rank].data[word].bits >> shift;
        const float2 value = __half22float2(__nv_cvt_fp8x2_to_halfraw2(bytes, __NV_E4M3));
        sum.x += value.x;
        sum.y += value.y;
      }
      out.data[word].bits |= uint32_t(__nv_cvt_float2_to_fp8x2(sum, __NV_SATFINITE, __NV_E4M3))
                             << shift;
    }
    if (out.data[word].bits == kMissing) out.data[word].bits = kCanonicalNaNs;
  }
  return out;
}

template <>
__device__ __forceinline__ RsPack reduce_loaded_packs<RsWord, 4>(const RsPack (&v)[4]) {
  return sum_ranks(v);
}
template <>
__device__ __forceinline__ RsPack reduce_loaded_packs<RsWord, 8>(const RsPack (&v)[8]) {
  return sum_ranks(v);
}

}  // namespace flashinfer::comm::pcie_ipc

namespace cache_dit::overlap::fp8 {
cudaError_t reduce_chunk(void* out, int bytes, const IpcGroup& group, cudaStream_t stream) {
  return reduce_pcie_chunk<E4m3x4, RsWord>(out, bytes, group, stream);
}
}  // namespace cache_dit::overlap::fp8
