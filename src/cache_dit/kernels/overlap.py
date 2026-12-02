"""SM120 row-segmented FP8 GEMM and PCIe AllReduce on a single-node TP group."""

import os
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from itertools import count

import torch
import torch.distributed as dist

from .cuda_ext import _load_extension_module
from .fp8 import _MODE_TO_ID

__all__ = [
  "configure_fp8_phb_transport", "fp8_overlap_plan", "overlap_fp8_gemm_allreduce",
  "overlap_fp8_scaled_gemm_allreduce"
]

Shape = tuple[int, int, int]
PlanRequest = tuple[Shape, str | None, Sequence[int] | None]

_plans = {}
_plan_ids = count(1)
_MODE_IDS = {None: -1, **_MODE_TO_ID}
_TP2_E4M3_ROWS = {
  (4096, 8192, 8192): (32, 32, 64, 128, 256, 512, 1024, 2048),
  (1024, 8192, 4096): (32, 64, 192, 736),
}
_P2P_LEVELS = ("LOC", "NVL", "PIX", "PXB", "PHB", "SYS")
_LEGACY_LEVELS = dict(zip("012345", ("LOC", "PIX", "PXB", "PHB", "SYS", "SYS")))


def _p2p_level() -> str | None:
  value = os.getenv("NCCL_P2P_LEVEL")
  return _LEGACY_LEVELS.get(value, value)


def configure_fp8_phb_transport(max_message_bytes: int | None = None) -> str:
  """Set the single-PHB job's NCCL ceiling before process-group initialization.

  The bound covers the largest complete per-rank output in the job (2*M*Npad for BF16).
  NCCL fixes its route at initialization. Unknown or larger messages use staged PHB traffic.
  """
  if max_message_bytes is not None and (type(max_message_bytes) is not int
                                        or max_message_bytes <= 0):
    raise ValueError("Expected a positive whole-message byte bound or None")
  ceiling = "PHB" if max_message_bytes is not None and max_message_bytes <= 256 * 1024 else "PXB"
  current = _p2p_level()
  if current is not None and _P2P_LEVELS.index(current) <= _P2P_LEVELS.index(ceiling):
    return current
  if dist.is_initialized():
    raise RuntimeError("Configure the single-PHB transport before initializing the process group")
  os.environ["NCCL_P2P_LEVEL"] = ceiling
  return ceiling


def _row_plan(shape: Shape, mode: str | None, rows: Sequence[int] | None,
              size: int) -> tuple[int, ...]:
  if len(shape) != 3 or any(type(v) is not int or not 0 < v <= 2 ** 31 - 1 for v in shape):
    raise ValueError("Expected positive int32 (M,N,K) per rank")
  if mode not in _MODE_IDS:
    raise ValueError(f"Unsupported FP8 scale mode {mode!r}")
  m, n, k = shape
  k_align = 128 if mode == "per_block" else 16
  n_align = 8 if mode in ("per_row", "per_tensor") else k_align
  if n % n_align or k % k_align:
    raise ValueError(f"Invalid physical N or K for mode {mode!r}")
  if rows is not None:
    if any(type(r) is not int or r <= 0 for r in rows) or sum(rows) != m:
      raise ValueError("Positive row counts must cover M")
    return tuple(rows)
  if mode is None and size == 2 and shape in _TP2_E4M3_ROWS:
    return _TP2_E4M3_ROWS[shape]
  return (32, m - 32) if m > 32 else (m, )


def _gather(group: dist.ProcessGroup, value) -> list:
  peers = [None] * dist.get_world_size(group)
  dist.all_gather_object(peers, value, group=group)
  return peers


def _group_setup_failed(group: dist.ProcessGroup, local_error: str | None,
                        isolated_tp: bool) -> bool:
  # A peer that could not allocate or map its slab must not leave the others polling it.
  reason = next((e for e in _gather(group, local_error) if e is not None), None)
  if reason is not None and isolated_tp:
    raise RuntimeError(f"Cannot initialize isolated FP8 overlap: {reason}")
  return reason is not None


def _make_plans(group, device, ops, specs, isolated_tp):
  native = ops._Fp8GemmAllReducePlan
  sizes = {}
  for spec in dict.fromkeys(specs):
    (m, n, _), mode, _ = spec
    sizes[spec] = native.workspace_bytes(m * n * (1 if mode is None else 2), group.size(),
                                         isolated_tp)
  capacity = max(sizes.values())
  if not capacity:
    return [], None, None

  from torch.distributed import _symmetric_memory as symm

  error = None
  try:
    local = symm.empty(capacity, dtype=torch.uint8, device=device)
    local.zero_()
    torch.cuda.current_stream(device).synchronize()
  except RuntimeError as exc:
    error = str(exc)
  if _group_setup_failed(group, error, isolated_tp):
    return [], None, None

  try:
    handle = symm.rendezvous(local, group)
    slabs = [
      local if i == group.rank() else handle.get_buffer(i, local.shape, local.dtype)
      for i in range(group.size())
    ]
    workspace = ops._Fp8Bf16PcieWorkspace(slabs, group.rank())
  except RuntimeError as exc:
    error = str(exc)
  if _group_setup_failed(group, error, isolated_tp):
    return [], None, None

  owners = {}
  for (shape, mode, rows), slab_bytes in sizes.items():
    if slab_bytes:
      owners[shape, mode, rows] = native(workspace, *shape, rows, _MODE_IDS[mode], isolated_tp)
  return [owners.get(spec) for spec in specs], local, handle


def _ipc_peers(device, extension, isolated_tp):
  """Return the UUIDs this rank can map through CUDA IPC, including its own device."""
  if device is None or torch.cuda.get_device_capability(device) != (12, 0):
    return None, (), "SM120 required"
  if not _HAS_ORDERED_EFFECTS:
    return None, (), "PyTorch ordered custom-op effects required"
  if extension is None or not hasattr(extension.ops, "_Fp8GemmAllReducePlan"):
    return None, (), "install a Cache-DiT CUDA wheel built with SM120a"
  if not isolated_tp and (os.getenv("NCCL_P2P_DISABLE") == "1"
                          or _p2p_level() not in (None, "PHB", "SYS")):
    return None, (), "automatic overlap respects the job's P2P restrictions"
  uuid = str(torch.cuda.get_device_properties(device).uuid)
  accessible = {
    str(torch.cuda.get_device_properties(i).uuid)
    for i in range(torch.cuda.device_count())
    if i == device.index or torch.cuda.can_device_access_peer(device, i)
  }
  return uuid, accessible, None


def _prepare(group: dist.ProcessGroup, requests: Sequence[PlanRequest], isolated_tp: bool):
  size = dist.get_world_size(group) if dist.is_initialized() else 0
  if size not in (2, 4, 8):
    if isolated_tp:
      raise RuntimeError("Isolated FP8 overlap requires a TP2, TP4 or TP8 process group")
    return [], None, None

  device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else None
  extension = _load_extension_module()
  error = None
  specs = []
  try:
    for shape, mode, counts in requests:
      shape = tuple(shape)
      specs.append((shape, mode, _row_plan(shape, mode, counts, size)))
  except (TypeError, ValueError) as exc:
    error = str(exc)
  # Unequal local K shards still communicate identical BF16 output segments.
  signature = [(shape if mode is None else shape[:2], mode, rows) for shape, mode, rows in specs]
  peers = _gather(group,
                  (error, (isolated_tp, signature), *_ipc_peers(device, extension, isolated_tp)))
  for message, policy, _, _, _ in peers:
    if message:
      raise ValueError(f"Invalid FP8 plan on a TP rank: {message}")
    if policy != peers[0][1]:
      raise ValueError(
        "TP ranks must agree on output shapes, modes, row counts and transport policy")
  if isolated_tp and dist.get_world_size() != size:
    raise RuntimeError("The isolated TP group must cover the entire job")
  # ## TODO Enable automatic TP4/8 after PCIe-switch and diffusion qualification.
  if not specs or (size != 2 and not isolated_tp):
    return [], None, None

  uuids = {uuid for _, _, uuid, _, _ in peers}
  reason = next((e for _, _, _, _, e in peers if e is not None), None)
  if reason is None and (len(uuids) != size or any(not uuids.issubset(accessible)
                                                   for _, _, _, accessible, _ in peers)):
    reason = "each TP rank needs a distinct local GPU with access to every peer"
  if reason is not None:
    if isolated_tp:
      raise RuntimeError(f"Cannot initialize isolated FP8 overlap: {reason}")
    return [], None, None
  return _make_plans(group, device, extension.ops, specs, isolated_tp)


@contextmanager
def _fp8_overlap_plans(group: dist.ProcessGroup, requests: Sequence[PlanRequest],
                       isolated_tp: bool) -> Iterator[list[int | None]]:
  """Share plans for identical local shapes and one IPC mapping across the TP group."""
  owners, local, handle = _prepare(group, requests, isolated_tp)
  if local is None:
    yield [None] * len(requests)
    return
  keys = {plan: next(_plan_ids) for plan in dict.fromkeys(owners) if plan is not None}
  _plans.update((key, plan) for plan, key in keys.items())
  try:
    yield [keys.get(plan) for plan in owners]
  finally:
    # Stop all GPU users before unmapping and keep the local allocation until peers unmap it.
    torch.cuda.synchronize(local.device)
    dist.barrier(group=group)
    for key in keys.values():
      del _plans[key]
    owners.clear()
    keys.clear()
    del handle
    dist.barrier(group=group)


@contextmanager
def fp8_overlap_plan(group: dist.ProcessGroup,
                     shape: Shape,
                     *,
                     mode: str | None = None,
                     isolated_tp: bool = False,
                     row_counts: Sequence[int] | None = None) -> Iterator[int | None]:
  """Prepare a collective plan for (M,Npad,Kpad) before capture.

  A native scale mode returns BF16. Omitting mode selects the unit-scale E4M3 operator.
  A None plan selects the caller's whole-GEMM fallback.
  """
  with _fp8_overlap_plans(group, [(shape, mode, row_counts)], isolated_tp) as keys:
    yield keys[0]


@torch.library.custom_op("cache_dit_cuda_ops::overlap_fp8_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def overlap_fp8_gemm_allreduce(a: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  """Compute the replicated unit-scale E4M3 result on the TP group."""
  out = a.new_empty((a.size(0), weight.size(0)))
  _plans[plan].run(a, weight, out)
  return out


def _check_matrices(a: torch.Tensor, weight: torch.Tensor, n_align: int) -> None:
  torch._check(a.dim() == 2 and weight.dim() == 2)
  torch._check(a.device == weight.device and a.device.type == "cuda")
  torch._check(a.dtype == weight.dtype == torch.float8_e4m3fn)
  torch._check(a.is_contiguous() and weight.is_contiguous())
  torch._check(a.size(1) == weight.size(1))
  torch._check(a.size(0) > 0)
  torch._check(weight.size(0) > 0)
  torch._check(a.size(1) > 0)
  torch._check(weight.size(0) % n_align == 0)
  torch._check(a.size(1) % 16 == 0)


@overlap_fp8_gemm_allreduce.register_fake
def _fake_e4m3(a: torch.Tensor, weight: torch.Tensor, plan: int) -> torch.Tensor:
  _check_matrices(a, weight, 16)
  return a.new_empty((a.size(0), weight.size(0)))


@torch.library.custom_op("cache_dit_cuda_ops::overlap_fp8_scaled_gemm_allreduce",
                         mutates_args=(),
                         device_types="cuda")
def overlap_fp8_scaled_gemm_allreduce(a: torch.Tensor, weight: torch.Tensor, a_scale: torch.Tensor,
                                      w_scale: torch.Tensor, plan: int) -> torch.Tensor:
  """Sum rank-local scaled, bias-free GEMMs into replicated BF16 [M,Npad]."""
  out = a.new_empty((a.size(0), weight.size(0)), dtype=torch.bfloat16)
  _plans[plan].run_scaled(a, weight, a_scale, w_scale, out)
  return out


@overlap_fp8_scaled_gemm_allreduce.register_fake
def _fake_bf16(a: torch.Tensor, weight: torch.Tensor, a_scale: torch.Tensor, w_scale: torch.Tensor,
               plan: int) -> torch.Tensor:
  _check_matrices(a, weight, 8)
  for scale in (a_scale, w_scale):
    torch._check(scale.device == a.device and scale.dtype == torch.float32
                 and scale.is_contiguous())
  return a.new_empty((a.size(0), weight.size(0)), dtype=torch.bfloat16)


_HAS_ORDERED_EFFECTS = hasattr(overlap_fp8_gemm_allreduce, "register_effect")
if _HAS_ORDERED_EFFECTS:
  for op in (overlap_fp8_gemm_allreduce, overlap_fp8_scaled_gemm_allreduce):
    op.register_effect(torch.library.EffectType.ORDERED)
