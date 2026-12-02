#pragma once

#include "pcie.h"
#include <flashinfer/comm/pcie_ipc_all_reduce.cuh>

namespace cache_dit::overlap::fp8 {
struct Bf16Pair {
  uint32_t bits;
  static constexpr uint32_t kLaneOnes = 0x00010001u;
};
}  // namespace cache_dit::overlap::fp8

namespace flashinfer::comm::pcie_ipc {
using cache_dit::overlap::fp8::Bf16Pair;

template <>
struct ZeroBits<Bf16Pair> {
  using Raw = uint32_t;
  static constexpr Raw kPos = 0;
};

template <>
__device__ __forceinline__ void clear_pos_zero(Bf16Pair& pair) {
  // Reserve zero in each halfword. Only the negative quiet NaNs 0xfffe and 0xffff alias.
  pair.bits = __vaddus2(pair.bits, Bf16Pair::kLaneOnes);
}

template <>
__device__ __forceinline__ bool is_pos_zero(Bf16Pair pair) {
  return has_pos_zero_u16x2(pair.bits);
}

template <>
__device__ __forceinline__ PackTraits<Bf16Pair>::Pack add_pack<Bf16Pair>(
  PackTraits<Bf16Pair>::Pack local, PackTraits<Bf16Pair>::Pack remote) {
#pragma unroll
  for (int i = 0; i < PackTraits<Bf16Pair>::kPackElems; ++i) {
    // The local operand stayed in its original BF16 representation.
    const uint32_t decoded = __vsub2(remote.data[i].bits, Bf16Pair::kLaneOnes);
    local.data[i].bits = add_bfloat162_u32(local.data[i].bits, decoded);
  }
  return local;
}
}  // namespace flashinfer::comm::pcie_ipc

namespace cache_dit::overlap::fp8 {
namespace fi = flashinfer::comm::pcie_ipc;

template <class Params, class Word>
void bind(Params& params, Word* partial, int bytes, const IpcGroup& group) {
  constexpr int kEpochSlots = 64;
  static_assert(kCommCtas <= kEpochSlots && (kEpochSlots + 2) * sizeof(int32_t) <= kHeaderBytes);
  for (int i = 0; i < group.size; ++i) {
    params.tmp_ptrs[i] = reinterpret_cast<uintptr_t>(group.slabs[i]) + kHeaderBytes;
  }
  params.epoch_slots = static_cast<int32_t*>(group.slabs[group.rank]);
  params.scratch_state = params.epoch_slots + kEpochSlots;
  params.input = params.output = partial;
  params.num_packs = bytes / 16;
  params.rank_stride_packs = group.capacity / 16;
  params.rank = group.rank;
}

template <class Tp2Word, class RsWord>
cudaError_t reduce_pcie_chunk(void* partial, int bytes, const IpcGroup& group,
                              cudaStream_t stream) {
  if (group.size == 2) {
    fi::IpcTp2RemotePushData<Tp2Word> params{};
    bind(params, static_cast<Tp2Word*>(partial), bytes, group);
    return fi::launch(fi::ipc_tp2_remote_push_kernel<Tp2Word, true, false>, kCommCtas, 1024, stream,
                      false, params);
  }
  // ## TODO Qualify flat RS+AG on a four-GPU PCIe switch and on eight GPUs.
  fi::PushOneshotParamData<RsWord> params{};
  bind(params, static_cast<RsWord*>(partial), bytes, group);
  params.epoch_stride_packs = group.size * params.rank_stride_packs;
  auto kernel = group.size == 4 ? fi::ipc_rsag_push_param_kernel<RsWord, 4, false>
                                : fi::ipc_rsag_push_param_kernel<RsWord, 8, false>;
  return fi::launch(kernel, kCommCtas, 1024, stream, false, params);
}
}  // namespace cache_dit::overlap::fp8
