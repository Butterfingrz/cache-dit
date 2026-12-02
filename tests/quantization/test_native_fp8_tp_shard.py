"""Native FP8 checkpoint and BF16 rowwise TP regressions for padded output channels."""

from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor.parallel import ParallelStyle, RowwiseParallel, parallelize_module

import cache_dit
from cache_dit.distributed.transformers.register import TensorParallelismPlanner
from cache_dit.kernels import cuda_ext_is_available
from cache_dit.kernels.fp8 import fp8_gemm, fp8_quantize, fp8_quantize_torch
from cache_dit.quantization.fp8.linear import QW8A8Linear
from cache_dit.quantization import native_fp8_overlap
from cache_dit.quantization import native_shard
from cache_dit.quantization.native_shard import dequantize_native_weights
from cache_dit.quantization.serialization import save_quantized_component

pytestmark = pytest.mark.skipif(not cuda_ext_is_available(),
                                reason="Native FP8 checkpoint configs require the CUDA extension")
MODES = ("per_row", "per_tensor", "per_block")
TP_CASES = ((256, 1, True), (256, 17, False), (256, 17, True), (259, 17, True), (260, 128, False))


def _save_checkpoint(path: Path, mode: str, k: int, n: int, bias: bool) -> None:
  layer = QW8A8Linear(k, n, mode, bias)
  weight = torch.zeros(layer.qweight.shape, dtype=torch.bfloat16)
  weight[:n, :k] = 1
  layer.qweight, layer.wscales = fp8_quantize_torch(weight, mode=mode, is_weight=True)
  if bias:
    layer.bias.fill_(-123)
    layer.bias[:n].copy_(torch.arange(n, dtype=torch.bfloat16) + 8)
  config = cache_dit.QuantizeConfig(backend="CACHE_DIT",
                                    quant_type=f"float8_{mode}",
                                    regional_quantize=False)
  save_quantized_component(nn.Sequential(layer), path, "transformer", config)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("n", [17, 128])
@pytest.mark.parametrize("bias", [False, True])
def test_checkpoint_restores_logical_linear(tmp_path: Path, mode: str, n: int, bias: bool) -> None:
  _save_checkpoint(tmp_path, mode, 256, n, bias)
  shell = nn.Sequential(nn.Linear(256, n, bias=bias, dtype=torch.bfloat16))
  model = cache_dit.load(shell, str(tmp_path))
  dequantize_native_weights(model)
  torch.testing.assert_close(model[0].weight,
                             torch.ones(n, 256, dtype=torch.bfloat16),
                             rtol=0,
                             atol=0)
  if bias:
    torch.testing.assert_close(model[0].bias,
                               torch.arange(n, dtype=torch.bfloat16) + 8,
                               rtol=0,
                               atol=0)
  else:
    assert model[0].bias is None


class RowwisePlanner(TensorParallelismPlanner):

  def _apply(self, transformer: nn.Module, parallelism_config: cache_dit.ParallelismConfig,
             **kwargs) -> tuple[nn.Module, list[dict[str, ParallelStyle]]]:
    plan = {"0": RowwiseParallel()}
    return parallelize_module(transformer, self.mesh(parallelism_config), plan), [plan]


def _check_packed_reference(model: nn.Sequential, rank: int) -> None:
  layer = model[0]
  spec = layer._cache_dit_tp_spec
  torch.manual_seed(73)
  x = torch.randn(2, 3, 5, spec.full_in_features, dtype=torch.bfloat16, device="cuda")
  local = x.chunk(2, dim=-1)[rank].reshape(-1, layer.in_features)
  local = F.pad(local, (0, layer.quantized_in_features - layer.in_features))
  qx, sx = fp8_quantize(local, mode=layer.mode)
  partial = fp8_gemm(qx, layer.qweight, sx, layer.wscales, mode=layer.mode)
  packed = partial[:, :layer.out_features].contiguous()
  dist.all_reduce(packed, group=spec.group)
  expected = packed if layer.bias is None else packed + layer.bias[:layer.out_features]
  expected = expected.view(*x.shape[:-1], layer.out_features)
  with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as reduce:
    out = model(x)
  reduce.assert_called_once()
  padded = reduce.call_args.args[0]
  assert reduce.call_args.kwargs["group"] is spec.group
  assert padded.dtype == out.dtype == torch.bfloat16
  assert padded.shape == partial.shape and padded.stride() == partial.stride()
  torch.testing.assert_close(padded[:, :layer.out_features].view(torch.int16),
                             packed.view(torch.int16),
                             rtol=0,
                             atol=0)
  torch.testing.assert_close(out.view(torch.int16), expected.view(torch.int16), rtol=0, atol=0)


@torch.no_grad()
def _run_rowwise(rank: int, path: Path) -> None:
  torch.cuda.set_device(rank)
  dist.init_process_group("nccl",
                          init_method=(path / "rendezvous").as_uri(),
                          rank=rank,
                          world_size=2,
                          device_id=torch.device("cuda", rank))
  try:
    planner = RowwisePlanner()
    config = cache_dit.ParallelismConfig(tp_size=2)
    for mode in MODES:
      for k, n, bias in TP_CASES:
        shell = nn.Sequential(nn.Linear(k, n, bias=bias, dtype=torch.bfloat16, device="cuda"))
        model = cache_dit.load(shell, str(path / f"{mode}-{k}-{n}-{bias}"))
        model = planner.apply(model, config)
        _check_packed_reference(model, rank)
        full = torch.ones(1, 32, k, dtype=torch.bfloat16, device="cuda")
        left, right = full.chunk(2, dim=-1)
        right.fill_(2)
        local = (left, right)[rank]
        total = left.shape[-1] + 2 * right.shape[-1]
        for x in (full, local, full[0, :1], full[0, 0]):
          out = model(x)
          expected = torch.full((*x.shape[:-1], n), total, dtype=torch.bfloat16, device="cuda")
          if bias:
            expected += torch.arange(n, dtype=torch.bfloat16, device="cuda") + 8
          assert out.dtype == torch.bfloat16
          torch.testing.assert_close(out.view(torch.int16),
                                     expected.view(torch.int16),
                                     rtol=0,
                                     atol=0)
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2
                    or any(torch.cuda.get_device_capability(i) < (10, 0) for i in range(2)),
                    reason="Native FP8 rowwise all-reduce requires two sm100+ GPUs")
def test_rowwise_reduces_padded_bf16(tmp_path: Path) -> None:
  for mode in MODES:
    for k, n, bias in TP_CASES:
      _save_checkpoint(tmp_path / f"{mode}-{k}-{n}-{bias}", mode, k, n, bias)
  torch.multiprocessing.spawn(_run_rowwise, args=(tmp_path, ), nprocs=2)


def _check_planned_checkpoint(rank: int, path: Path) -> None:
  torch.cuda.set_device(rank)
  device = torch.device("cuda", rank)
  dist.init_process_group("nccl",
                          init_method=(path / "rdzv").as_uri(),
                          rank=rank,
                          world_size=2,
                          device_id=device)
  try:
    config = cache_dit.ParallelismConfig(tp_size=2)
    for mode in MODES:
      # Global K=257 has unequal *padded* local K on the two ranks in all three modes.
      model = cache_dit.load(nn.Sequential(nn.Linear(257, 17, dtype=torch.bfloat16, device=device)),
                             str(path / mode))
      model = RowwisePlanner().apply(model, config)
      layer = model[0]
      group = layer._cache_dit_tp_spec.group
      torch.manual_seed(60)
      full = torch.randn(1, 97, 257, dtype=torch.bfloat16, device=device)
      local = full.chunk(2, dim=-1)[rank]
      baseline = model(full)
      doubled = model(full * 2)
      one = model(full[:, :1])
      with native_fp8_overlap(model, group, [1, 97], isolated_tp=True):
        with patch.object(native_shard,
                          "overlap_fp8_scaled_gemm_allreduce",
                          wraps=native_shard.overlap_fp8_scaled_gemm_allreduce) as fused:
          for x, expected in ((full, baseline), (local, baseline), (full[:, :1], one)):
            actual = model(x)
            torch.testing.assert_close(actual.view(torch.int16),
                                       expected.view(torch.int16),
                                       rtol=0,
                                       atol=0)
          assert fused.call_count == 3
          with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as nccl:
            model(full[:, :5])
            nccl.assert_called_once()
            assert nccl.call_args.kwargs["group"] is group
          assert fused.call_count == 3
        compiled = torch.compile(model, fullgraph=True)
        torch.testing.assert_close(compiled(full).view(torch.int16),
                                   baseline.view(torch.int16),
                                   rtol=0,
                                   atol=0)
        static = full.clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
          captured = model(static)
        for factor, expected in ((2, doubled), (1, baseline)):
          static.copy_(full * factor)
          graph.replay()
          torch.testing.assert_close(captured.view(torch.int16),
                                     expected.view(torch.int16),
                                     rtol=0,
                                     atol=0)
        del graph
      assert layer._cache_dit_fp8_plans == {}
      large_m = 256 * 1024 // (2 * layer.quantized_out_features) + 1
      large = torch.randn(large_m, 257, device=device, dtype=torch.bfloat16)
      reference = model(large)
      with native_fp8_overlap(model, group, [large_m]):
        assert layer._cache_dit_fp8_plans[large_m] is None
        with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as nccl:
          actual = model(large)
          nccl.assert_called_once()
          assert nccl.call_args.args[0].nbytes > 256 * 1024
        torch.testing.assert_close(actual.view(torch.int16),
                                   reference.view(torch.int16),
                                   rtol=0,
                                   atol=0)
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(torch.cuda.device_count() < 2
                    or any(torch.cuda.get_device_capability(i) != (12, 0) for i in range(2))
                    or not all(torch.cuda.can_device_access_peer(i, 1 - i) for i in range(2)),
                    reason="Requires a peer-accessible SM120 GPU pair")
def test_scaled_overlap_from_native_checkpoint(tmp_path: Path) -> None:
  for mode in MODES:
    _save_checkpoint(tmp_path / mode, mode, 257, 17, True)
  torch.multiprocessing.spawn(_check_planned_checkpoint, args=(tmp_path, ), nprocs=2)
