"""DeepSeek-V4.1 ``mlp_chunks_for_training``: every rank runs exactly n MoE calls (CPU).

megatron-core's ``TransformerLayer._run_mlp`` splits a rank's MLP rows with ``Tensor.chunk(min(n, rows))``, which
makes fewer than n pieces unless n divides the rows (385 rows at n = 64: 55 pieces). Each MoE call runs the
expert-parallel collectives, and on the packed path every DP replica's stream has its own length while the EP group
spans the replicas (3x8: TP4 / DP6 / EP24), so ranks would make different numbers of calls and the group hangs. The
V4.1 patch runs ``mcore_ext.chunked_mlp`` instead: exactly n pieces (``Tensor.tensor_split``), the IsoExec trainer's
split. These tests drive the patched ``_run_mlp`` with a recording MoE.
"""

from types import SimpleNamespace

import pytest
import torch

pytestmark = pytest.mark.megatron
pytest.importorskip("megatron.core.models.hybrid.layers.hybrid_hyper_connection")

from megatron.core.transformer.transformer_layer import TransformerLayer  # noqa: E402

from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.model import (  # noqa: E402
    apply_deepseek_v41_patches,
)

H = 8


class RecordingMoE(torch.nn.Module):
    """Per-token stand-in for MoELayer: records each call's rows and keyword arguments, returns ``(out, None)``."""

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(H, H))
        self.calls = []

    def forward(self, x, padding_mask=None, input_ids=None, packed_seq_params=None):
        self.calls.append((x.shape[0], input_ids is not None, packed_seq_params))
        return torch.tanh(x) * 2.0 + x @ self.weight * 0.0, None


def _layer(n, training=True, version="v4.1"):
    mlp = RecordingMoE()
    return SimpleNamespace(
        config=SimpleNamespace(mlp_chunks_for_training=n, mlp_chunks_for_prefill=1, dsv4_version=version,
                               cuda_graph_impl="none", transformer_impl="transformer_engine",
                               inference_fuse_tp_communication=False),
        training=training, mlp=mlp, recompute_mlp=False, is_moe_layer=True,
    )


def _run(layer, rows, packed=None):
    apply_deepseek_v41_patches()
    x = torch.randn(rows, 1, H)
    ids = torch.arange(rows)[None]
    out, bias = TransformerLayer._run_mlp(layer, x, None, None, None, input_ids=ids, packed_seq_params=packed)
    return x, out, bias


@pytest.mark.parametrize("rows", [385, 432, 128, 1, 63, 64, 1729 // 4])
def test_every_rank_makes_exactly_n_moe_calls(rows):
    """Whatever a rank's row count (a DP replica's stream / TP under SP), it makes n calls, each with the packed
    stream's parameters and its slice of the input ids; outputs are per token and in order."""
    n, packed = 64, object()
    layer = _layer(n)
    x, out, bias = _run(layer, rows, packed)
    calls = layer.mlp.calls
    assert len(calls) == n
    want = [len(p) for p in torch.empty(max(rows, n)).tensor_split(n)]
    assert [c[0] for c in calls] == want                 # tensor_split; fewer rows than n: padded to n dummy rows
    assert all(c[1] and c[2] is packed for c in calls)
    assert bias is None and out.shape == x.shape
    torch.testing.assert_close(out, torch.tanh(x) * 2.0, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [128, 256, 1728 // 4 + 4])
def test_pieces_are_megatron_cores_where_n_divides_the_rows(rows):
    n = 64 if rows % 64 == 0 else 4
    layer = _layer(n)
    _run(layer, rows)
    assert [c[0] for c in layer.mlp.calls] == [len(p) for p in torch.empty(rows).chunk(n)]


def test_dp_replicas_of_different_lengths_agree_on_the_count():
    """megatron-core's split disagrees across these replicas (the hang); the patched one does not."""
    n = 64
    lengths = [1728 // 4, 1540 // 4, 385, 128]   # per SP rank; 128: SkyRL's one-token padding microbatch (mHC minimum)
    mcore = {len(torch.empty(r).chunk(min(n, r))) for r in lengths}
    patched = set()
    for r in lengths:
        layer = _layer(n)
        _run(layer, r)
        patched.add(len(layer.mlp.calls))
    assert len(mcore) > 1 and patched == {n}


@pytest.mark.parametrize("training, version, n", [(False, "v4.1", 64), (True, None, 64), (True, "v4.1", 1)])
def test_other_cases_keep_megatron_cores_path(training, version, n):
    """Eval forwards, other models and n = 1 run megatron-core's ``_run_mlp`` unchanged (one call when not chunking
    in training; other models' training split stays ``Tensor.chunk``)."""
    layer = _layer(n, training=training, version=version)
    rows = 385
    _run(layer, rows)
    if training and n > 1:
        assert len(layer.mlp.calls) == len(torch.empty(rows).chunk(n))
    else:
        assert len(layer.mlp.calls) == 1
