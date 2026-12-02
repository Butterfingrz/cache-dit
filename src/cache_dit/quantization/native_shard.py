"""Local-shard runtime for cache-dit native FP8/NVFP4 checkpoints under TP.

The native quantized modules (``QW8A8Linear`` / ``NVFP4Linear``) keep packed buffers instead of a
``weight`` parameter, so DTensor cannot shard them. The loader densifies them to bf16, the regular
TP plan shards those weights, and each rank re-quantizes its local shard with the native kernels.
"""

import types
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.distributed as dist

from ..kernels import fp8_gemm
from ..kernels.overlap import _fp8_overlap_plans, overlap_fp8_scaled_gemm_allreduce
from ..logger import init_logger
from .fp8.linear import QW8A8Linear
from .shard import ShardSpec, _all_gather_last_dim, resolve_local_weight, resolve_style_flags

logger = init_logger(__name__)

_NATIVE_CLASS_NAMES = ("QW8A8Linear", "NVFP4Linear")


def _iter_named_children(root: torch.nn.Module):
  for name, child in list(root.named_modules()):
    if name == "":
      continue
    parent_name, _, child_name = name.rpartition(".")
    parent = root.get_submodule(parent_name) if parent_name else root
    yield name, parent, child_name, child


def _restore_fused_mlp_forwards(module: torch.nn.Module) -> int:
  """Undo the native fused-MLP patches before the layers are replaced.

  The passes overwrite ``forward`` on the block and on the quantized GEMMs (including turning a
  ``GELU`` into an identity) and keep closures over the modules they were installed with. Densifying
  the layers replaces those modules, so the old patches would keep calling the replaced ones (or
  drop the activation entirely) instead of the TP shards.

  :param module: Transformer loaded from a fused-MLP native checkpoint.
  :returns: Number of restored forwards.
  """

  restored = 0
  for submodule in module.modules():
    for prefix in ("fp8", "fp4"):
      original = getattr(submodule, f"_{prefix}_original_forward", None)
      if original is None:
        continue
      submodule.forward = original
      delattr(submodule, f"_{prefix}_original_forward")
      restored += 1
  for prefix in ("fp8", "fp4"):
    if hasattr(module, f"_{prefix}_fused_mlp_targets"):
      delattr(module, f"_{prefix}_fused_mlp_targets")
  return restored


def dequantize_native_weights(module: torch.nn.Module) -> int:
  """Replace native FP8/NVFP4 modules with dense bf16 ``nn.Linear`` layers.

  :param module: Transformer whose native quantized layers should be densified.
  :returns: Number of replaced modules.
  """

  _restore_fused_mlp_forwards(module)
  replaced = 0
  for _, parent, child_name, child in _iter_named_children(module):
    if child.__class__.__name__ not in _NATIVE_CLASS_NAMES:
      continue
    dense_weight = child.dequantize_weight()
    dense = torch.nn.Linear(
      child.in_features,
      child.out_features,
      bias=child.bias is not None,
      device=dense_weight.device,
      dtype=torch.bfloat16,
    )
    with torch.no_grad():
      dense.weight.copy_(dense_weight)
      if child.bias is not None:
        dense.bias.copy_(child.bias[:child.out_features])
    dense._cache_dit_native_kind = ("fp8" if child.__class__.__name__ == "QW8A8Linear" else "fp4")
    dense._cache_dit_native_mode = getattr(child, "mode", None)
    setattr(parent, child_name, dense)
    replaced += 1
  return replaced


def _native_shard_forward(self, x: torch.Tensor) -> torch.Tensor:
  from torch.distributed.tensor import DTensor

  spec: ShardSpec = self._cache_dit_tp_spec
  local_x = x.to_local() if isinstance(x, DTensor) else x
  if not spec.is_rowwise:
    if local_x.shape[-1] != spec.full_in_features:
      local_x = _all_gather_last_dim(local_x, spec)
    out = self._cache_dit_base_forward(local_x)
    if spec.is_colwise and spec.output_replicate:
      return _all_gather_last_dim(out, spec)
    return out

  if local_x.shape[-1] == spec.full_in_features:
    chunk = (spec.full_in_features + spec.tp_size - 1) // spec.tp_size
    local_x = local_x[..., spec.tp_rank * chunk:(spec.tp_rank + 1) * chunk]
  bias = self.bias
  if isinstance(self, QW8A8Linear):
    qx, sx = self._quantize_input(local_x)
    plan = self._cache_dit_fp8_plans.get(qx.size(0))
    if plan is None:
      padded = fp8_gemm(qx, self.qweight, sx, self.wscales, mode=self.mode)
      dist.all_reduce(padded, op=dist.ReduceOp.SUM, group=spec.group)
    else:
      padded = overlap_fp8_scaled_gemm_allreduce(qx, self.qweight, sx, self.wscales, plan)
    # Cropping before SUM would leave gaps between successive rows.
    out = padded[:, :self.out_features].view(*local_x.shape[:-1], self.out_features)
    return out if bias is None else out + bias[:self.out_features]

  self.bias = None
  try:
    out = self._cache_dit_base_forward(local_x)
  finally:
    self.bias = bias
  dist.all_reduce(out, op=dist.ReduceOp.SUM, group=spec.group)
  return out if bias is None else out + bias


def _install_native_shard(module: torch.nn.Module, spec: ShardSpec) -> None:
  if spec.is_rowwise and isinstance(module, QW8A8Linear):
    module._cache_dit_fp8_plans = {}
  module._cache_dit_tp_spec = spec
  module._cache_dit_base_forward = module.forward
  module.forward = types.MethodType(_native_shard_forward, module)


@contextmanager
def native_fp8_overlap(model: torch.nn.Module,
                       group: dist.ProcessGroup,
                       row_sizes: Sequence[int],
                       *,
                       isolated_tp: bool = False) -> Iterator[torch.nn.Module]:
  """Prepare rowwise FP8 projections for the given flattened M values on one TP group.

  Every rank enters before compilation/capture and exits after its last graph replay. Unprepared
  shapes and automatic fallback plans use the original whole GEMM and NCCL group.
  """
  rows = tuple(dict.fromkeys(row_sizes))
  layers = [
    layer for layer in model.modules() if isinstance(layer, QW8A8Linear)
    and hasattr(layer, "_cache_dit_fp8_plans") and layer._cache_dit_tp_spec.group is group
  ]
  requests = [((m, layer.quantized_out_features, layer.quantized_in_features), layer.mode, None)
              for layer in layers for m in rows]
  previous = [layer._cache_dit_fp8_plans for layer in layers]
  with _fp8_overlap_plans(group, requests, isolated_tp) as keys:
    try:
      plan_ids = iter(keys)
      for layer in layers:
        layer._cache_dit_fp8_plans = {m: next(plan_ids) for m in rows}
      yield model
    finally:
      for layer, plans in zip(layers, previous):
        layer._cache_dit_fp8_plans = plans


def requantize_native_shards(module: torch.nn.Module) -> int:
  """Quantize the local bf16 shard of every densified native layer.

  :param module: Transformer whose layers were passed through
    :func:`dequantize_native_weights` and then sharded by the TP plan.
  :returns: Number of re-quantized modules.
  """

  from .fp4.linear import NVFP4Linear

  style_flags = getattr(module, "_tp_layer_style_flags", {})
  replaced = 0
  shards = []
  for full_name, parent, child_name, child in list(_iter_named_children(module)):
    kind = getattr(child, "_cache_dit_native_kind", None)
    if kind is None:
      continue
    resolved = resolve_local_weight(child)
    if resolved is None:
      spec = ShardSpec(
        mesh=None,
        tp_size=1,
        tp_rank=0,
        mode="replicate",
        full_in_features=child.in_features,
        full_out_features=child.out_features,
      )
      local_weight, local_bias = child.weight.detach(), (child.bias.detach()
                                                         if child.bias is not None else None)
    else:
      local_weight, local_bias, spec = resolved
      spec.input_replicate, spec.output_replicate = resolve_style_flags(style_flags, full_name)

    local = torch.nn.Linear(
      local_weight.shape[1],
      local_weight.shape[0],
      bias=local_bias is not None,
      device=local_weight.device,
      dtype=torch.bfloat16,
    )
    with torch.no_grad():
      local.weight.copy_(local_weight)
      if local_bias is not None:
        local.bias.copy_(local_bias)

    if kind == "fp8":
      quantized = QW8A8Linear.from_linear(local, mode=child._cache_dit_native_mode)
    else:
      quantized = NVFP4Linear.from_linear(local)
    setattr(parent, child_name, quantized)
    shards.append((quantized, spec))
    replaced += 1

  config = getattr(module, "_quantize_config", None)
  sharded = any(spec.tp_size > 1 for _, spec in shards)
  if sharded and config is not None and (getattr(config, "fp8_fused_mlp", False)
                                         or getattr(config, "fp4_fused_mlp", False)):
    # The fused passes patch the block forward to call both GEMMs directly, which would skip the
    # all-reduce installed on the rowwise layer and silently sum partial results.
    logger.warning("Fused MLP passes are disabled for TP-sharded native layers: they call the "
                   "quantized GEMMs directly and bypass the per-layer all-reduce.")
  elif config is not None:
    from .fp4.passes import apply_fused_mlp_passes as apply_fp4_passes
    from .fp8.passes import apply_fused_mlp_passes as apply_fp8_passes

    if getattr(config, "fp8_fused_mlp", False):
      module._fp8_fused_mlp_targets = apply_fp8_passes(module)
    if getattr(config, "fp4_fused_mlp", False):
      module._fp4_fused_mlp_targets = apply_fp4_passes(module)

  for quantized, spec in shards:
    if spec.tp_size > 1:
      _install_native_shard(quantized, spec)
  if shards:
    # The TP planner cleared this flag when it densified the layers; the module is quantized again.
    module._is_quantized = True
  return replaced
