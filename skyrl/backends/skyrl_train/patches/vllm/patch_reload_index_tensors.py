"""Keep the load-time index tensors that vLLM's DeepSeek-V4.1 weight reload gathers by valid across a level-2 sleep.

Two index tensors are made on the device during the load, inside the sleep-mode weights pool, and are held outside
every parameter and buffer. A level-2 sleep discards that pool. Neither the worker's buffer save/restore nor the
reload rebuilds them, so every later weight sync gathers the weights it loads by whatever the pool holds after the
wake, and the engine serves a permutation of the trained weights.

- FlashMLA mega attention. ``permute_on_load`` (``vllm/models/deepseek_v41/common/ops/fused_layout.py``) closes the
  ``wq_b`` and ``wo_a`` weight and scale loaders over ``perm``. ``DeepseekV4MegaAttnAttention.__init__`` builds it
  under the model's CUDA device context. ``apply_mega_attn_host_perm_patch`` makes the loaders close over a host
  copy, which the loader already moves to the weight's device at each call.
- MXFP4 TRT-LLM preparation. ``Mxfp4MoEMethod._cache_permute_indices``
  (``vllm/model_executor/layers/quantization/mxfp4.py``) keeps flashinfer's device-resident shuffle row indices from
  the first load and reuses them at every reload. ``clear_moe_permute_index_caches`` empties it before each weight
  sync, so the reload's preparation rebuilds the indices from the weight shapes, as the first load did.

Remove once vLLM keeps these on the host or rebuilds them on wake.
"""

from typing import Any

_PATCHED = False


def apply_mega_attn_host_perm_patch() -> bool:
    """Install once per process, before the model is built. Returns True if installed."""
    global _PATCHED
    if _PATCHED:
        return False
    try:
        from vllm.models.deepseek_v41.nvidia import flash_mla_mega_attn
    except ImportError:
        return False
    device_perm_on_load = flash_mla_mega_attn.permute_on_load

    def permute_on_load(param, perm, dim: int) -> None:
        device_perm_on_load(param, perm.to("cpu", copy=True), dim)

    # The layer's __init__ looks the name up in its own module at call time.
    flash_mla_mega_attn.permute_on_load = permute_on_load
    _PATCHED = True
    return True


def clear_moe_permute_index_caches(model: Any) -> int:
    """Empty every quant method's MXFP4 permute-index cache under ``model``; returns the caches cleared."""
    modules = getattr(model, "modules", None)
    if modules is None:
        return 0
    cleared = 0
    for module in modules():
        cache = getattr(getattr(module, "quant_method", None), "_cache_permute_indices", None)
        if isinstance(cache, dict) and cache:
            cache.clear()
            cleared += 1
    return cleared
