"""Compare the explicit SM120 TP2 BF16 transport with NCCL before bias."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist

from cache_dit.kernels import cuda_ext_is_available


def _check_sum(rank: int, rendezvous: Path) -> None:
  from torch.distributed import _symmetric_memory as symm

  from cache_dit import _C_ops

  device = torch.device("cuda", rank)
  torch.cuda.set_device(device)
  dist.init_process_group("nccl",
                          init_method=rendezvous.as_uri(),
                          rank=rank,
                          world_size=2,
                          device_id=device)
  try:
    capacity = 2 * 65536
    slab = symm.empty(512 + 4 * capacity, dtype=torch.uint8, device=device)
    slab.zero_()
    torch.cuda.synchronize()
    dist.barrier()
    handle = symm.rendezvous(slab, dist.group.WORLD)
    slabs = [slab if r == rank else handle.get_buffer(r, slab.shape, slab.dtype) for r in range(2)]
    workspace = _C_ops.ops._Fp8Bf16PcieWorkspace(slabs, rank)

    # Each lane pair flips which rank owns positive zero. Both negative zeros must survive SUM.
    zero_signs = ((0, -32768, 0, -32768), (-32768, 0, 0, -32768))
    values = torch.tensor((*zero_signs[rank], 1, -32767, 0x7f80, -128),
                          dtype=torch.int16,
                          device=device).view(torch.bfloat16)
    for packs in (1, 4, 2, 1):
      partial = values.repeat(packs)
      expected = partial.clone()
      dist.all_reduce(expected)
      workspace.reduce_(partial)
      assert torch.equal(partial.view(torch.int16), expected.view(torch.int16))

    words = torch.arange(65536, dtype=torch.int32, device=device)
    partners = [
      0, 0x8000, 1, 0x8001, 0x0080, 0x3f80, 0x7f7f, 0x7f80, 0xff80, 0x7f81, 0xffff, words,
      words ^ 0x8000, (words * 40503 + 23) & 65535
    ]
    for partner in partners:
      other = torch.full_like(words, partner) if isinstance(partner, int) else partner
      for swap in (0, 1):
        partial = (words, other)[rank ^ swap].to(torch.int16).view(torch.bfloat16)
        expected = partial.clone()
        dist.all_reduce(expected)
        workspace.reduce_(partial)
        nan = expected.isnan()
        assert torch.equal(partial.isnan(), nan)
        assert torch.equal(partial.view(torch.int16)[~nan], expected.view(torch.int16)[~nan])

    torch.cuda.synchronize()
    dist.barrier()
    del workspace, slabs, handle
    dist.barrier()

    # Identical projections share a plan. The two output formats require distinct plans.
    from cache_dit.kernels.overlap import _fp8_overlap_plans
    from cache_dit.kernels import overlap_fp8_gemm_allreduce, overlap_fp8_scaled_gemm_allreduce

    shape = (33, 128, 128)
    unit = (shape, None, (1, 32))
    scaled = (shape, "per_tensor", (1, 32))
    with _fp8_overlap_plans(dist.group.WORLD, [unit, scaled, scaled], True) as plans:
      e4m3, bf16, repeated = plans
      assert bf16 == repeated and e4m3 != bf16
      x = torch.full((33, 128), rank + 1., device=device).to(torch.float8_e4m3fn)
      weight = torch.eye(128, device=device).to(x.dtype)
      sx = torch.tensor([rank + 1.], device=device)
      sw = torch.ones_like(sx)
      unit_out = overlap_fp8_gemm_allreduce(x, weight, e4m3)
      scaled_out = overlap_fp8_scaled_gemm_allreduce(x, weight, sx, sw, repeated)
      assert unit_out.dtype == torch.float8_e4m3fn and scaled_out.dtype == torch.bfloat16
      assert torch.equal(unit_out.view(torch.uint8),
                         torch.full_like(unit_out, 3.).view(torch.uint8))
      assert torch.equal(scaled_out, torch.full_like(scaled_out, 5.))
  finally:
    dist.destroy_process_group()


@pytest.mark.skipif(not cuda_ext_is_available() or torch.cuda.device_count() < 2,
                    reason="Requires the CUDA extension and two GPUs")
def test_tp2_bf16_pcie_sum(tmp_path: Path) -> None:
  sm120 = all(torch.cuda.get_device_capability(rank) == (12, 0) for rank in (0, 1))
  if not sm120 or not all(torch.cuda.can_device_access_peer(rank, 1 - rank) for rank in (0, 1)):
    pytest.skip("Requires two peer-accessible SM120 GPUs")
  torch.multiprocessing.spawn(_check_sum, args=(tmp_path / "rdzv", ), nprocs=2)


@pytest.mark.parametrize("whole_bytes, inherited, expected", [(None, None, "PXB"),
                                                              (256 * 1024, None, "PHB"),
                                                              (256 * 1024 + 16, "PHB", "PXB"),
                                                              (64 * 1024, "PIX", "PIX"),
                                                              (256 * 1024, "2", "PXB")])
def test_phb_transport_before_init(monkeypatch, whole_bytes, inherited, expected):
  from cache_dit.kernels import configure_fp8_phb_transport

  monkeypatch.delenv("NCCL_P2P_LEVEL", raising=False)
  if inherited is not None:
    monkeypatch.setenv("NCCL_P2P_LEVEL", inherited)
  assert configure_fp8_phb_transport(whole_bytes) == expected


def test_phb_transport_cannot_change_an_initialized_communicator(monkeypatch):
  from cache_dit.kernels import configure_fp8_phb_transport

  monkeypatch.setattr(dist, "is_initialized", lambda: True)
  monkeypatch.setenv("NCCL_P2P_LEVEL", "PHB")
  with pytest.raises(RuntimeError, match="before initializing"):
    configure_fp8_phb_transport(None)
