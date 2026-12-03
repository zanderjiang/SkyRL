"""CPU tests for ``patch_reload_index_tensors``: the load-time index tensors a DeepSeek-V4.1 weight reload gathers by.

Run with:
uv run --isolated --extra fsdp --extra dev pytest -m vllm tests/backends/skyrl_train/patches/vllm/test_reload_index_tensors.py
"""

import inspect
import types

import pytest

pytestmark = pytest.mark.vllm


@pytest.fixture
def patch():
    pytest.importorskip("vllm")
    from skyrl.backends.skyrl_train.patches.vllm import patch_reload_index_tensors

    return patch_reload_index_tensors


def test_mega_attn_loader_gathers_by_a_host_copy_of_the_load_time_perm(monkeypatch, patch):
    import torch
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader

    mega = pytest.importorskip("vllm.models.deepseek_v41.nvidia.flash_mla_mega_attn")
    from vllm.models.deepseek_v41.common.ops.fused_layout import q_fused_permutation

    monkeypatch.setattr(patch, "_PATCHED", False)
    monkeypatch.setattr(mega, "permute_on_load", mega.permute_on_load)  # restored after the test
    assert patch.apply_mega_attn_host_perm_patch()
    assert not patch.apply_mega_attn_host_perm_patch()  # once per process

    perm = q_fused_permutation(2, 32)
    expected = perm.clone()
    weight = torch.nn.Parameter(torch.zeros(64, 4), requires_grad=False)
    weight.weight_loader = default_weight_loader
    mega.permute_on_load(weight, perm, dim=0)  # as DeepseekV4MegaAttnAttention.__init__ calls it
    perm.zero_()  # a level-2 sleep discards the weights pool the load-time perm lives in
    loaded = torch.arange(256, dtype=torch.float32).view(64, 4)
    weight.weight_loader(weight, loaded)  # a weight sync's reload
    assert torch.equal(weight.data, loaded[expected])


def test_moe_permute_index_caches_are_emptied_before_a_reload(patch):
    import torch

    cache = {("w2", torch.Size([8, 4]), 128, None, None): torch.arange(8)}
    experts = types.SimpleNamespace(quant_method=types.SimpleNamespace(_cache_permute_indices=cache))
    dense = types.SimpleNamespace(quant_method=types.SimpleNamespace())
    model = types.SimpleNamespace(modules=lambda: iter((dense, experts, types.SimpleNamespace())))
    assert patch.clear_moe_permute_index_caches(model) == 1
    assert cache == {}
    assert patch.clear_moe_permute_index_caches(types.SimpleNamespace()) == 0


def test_vllm_mxfp4_method_still_caches_device_permute_indices():
    # The cache the clear empties: if vLLM drops or renames it, this patch is stale.
    mxfp4 = pytest.importorskip("vllm.model_executor.layers.quantization.mxfp4")
    assert "self._cache_permute_indices" in inspect.getsource(mxfp4)
