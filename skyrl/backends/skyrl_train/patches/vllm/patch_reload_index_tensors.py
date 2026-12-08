"""Keep the load-time device tensors that vLLM's DeepSeek-V4.1 weight reload and decode graphs read valid across a level-2
sleep.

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

The reload also rebuilds each MoE layer's experts kernel object (``Mxfp4MoEMethod._build_moe_kernel``), whose
``__init__`` (``vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py``) makes per-expert constants on the
device: ``gemm1_clamp_limit`` (DeepSeek-V4.1's ``swiglu_limit``), ``gemm1_alpha`` and ``gemm1_beta``. The FULL decode
CUDA graphs captured at startup keep reading the load-time object's tensors, which stay in the weights pool, while
eager and piecewise steps read the new object's. After a level-2 sleep only the graphs read garbage, so decode
diverges from prefill. ``record_moe_kernel_constants`` records the load-time tensors before the first weight sync, and
``rebind_moe_kernel_constants`` copies each rebuilt object's values into them after every reload and points the
object at them, so the graphs and the eager path read one tensor that each reload refills.

The same rebuild also keeps the reload's materialized tensors alive outside the sleep pool. The reload runs
``_build_moe_kernel`` while the layer holds its materialized parameters, which PyTorch's caching allocator serves
outside the sleep pool, so the new quant config holds those scale (and bias) tensors. The layerwise finalize copies
their values into the load-time parameters and puts those back on the layer, but the quant config keeps the copies.
A sleep frees only memory that nothing references, so the copies survive every sleep, and so do the allocator segments
they share with the reload's freed buffers. ``rebuild_moe_kernels_over_layer_params`` rebuilds the kernel over the
restored parameters after the finalize: the quant config then holds the load-time tensors, with the same values, as at
load, and the copies and their segments are free before the engine sleeps.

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


#: Per-expert constants a MoE experts kernel object makes on the device in its ``__init__``.
MOE_KERNEL_CONSTANTS = ("gemm1_alpha", "gemm1_beta", "gemm1_clamp_limit")
_RECORDED = "_skyrl_graph_constants"


def _moe_experts(model: Any):
    """Each ``(quant_method, experts)`` under ``model`` whose experts kernel object has per-expert constants."""
    modules = getattr(model, "modules", None)
    if modules is None:
        return
    for module in modules():
        quant_method = getattr(module, "quant_method", None)
        impl = getattr(getattr(quant_method, "moe_kernel", None), "impl", None)
        experts = getattr(impl, "fused_experts", None)
        if experts is not None and any(hasattr(experts, attr) for attr in MOE_KERNEL_CONSTANTS):
            yield quant_method, experts


def record_moe_kernel_constants(model: Any) -> int:
    """Record, once per quant method, its experts' per-expert constants: before the first weight sync these are the
    load-time tensors the startup CUDA graphs read. Call before every weight sync; returns the quant methods
    recorded by this call."""
    recorded = 0
    for quant_method, experts in _moe_experts(model):
        if not hasattr(quant_method, _RECORDED):
            setattr(
                quant_method,
                _RECORDED,
                {attr: getattr(experts, attr) for attr in MOE_KERNEL_CONSTANTS if hasattr(experts, attr)},
            )
            recorded += 1
    return recorded


def rebuild_moe_kernels_over_layer_params(model: Any) -> int:
    """Rebuild each reloaded MoE layer's quant config and experts kernel object over the layer's current parameters.

    Call after the layerwise finalize and before ``rebind_moe_kernel_constants``. Returns the layers rebuilt."""
    modules = getattr(model, "modules", None)
    if modules is None:
        return 0
    rebuilt = 0
    for module in modules():
        quant_method = getattr(module, "quant_method", None)
        build = getattr(quant_method, "_build_moe_kernel", None)
        if build is None or getattr(quant_method, "moe_kernel", None) is None:
            continue
        build(module)
        rebuilt += 1
    return rebuilt


def _layout(tensor: Any) -> Any:
    return None if tensor is None else (tuple(tensor.shape), tensor.dtype, tensor.device)


def rebind_moe_kernel_constants(model: Any) -> int:
    """Copy the per-expert constants of each experts object the reload built into the recorded tensors and point the
    object at them. Call after every weight sync's finalize; raises where the rebuilt object's constants do not match
    the recorded ones in presence, shape, dtype or device. Returns the tensors rebound."""
    import torch

    rebound = 0
    with torch.no_grad():
        for quant_method, experts in _moe_experts(model):
            recorded = getattr(quant_method, _RECORDED, None)
            if recorded is None:
                raise RuntimeError(
                    f"{type(quant_method).__name__}: MoE kernel constants rebound without a record before the reload"
                )
            present = {attr for attr in MOE_KERNEL_CONSTANTS if hasattr(experts, attr)}
            if present != set(recorded):
                raise RuntimeError(
                    f"{type(experts).__name__}: per-expert constants {sorted(present)} after the reload, "
                    f"{sorted(recorded)} at load"
                )
            for attr, captured in recorded.items():
                fresh = getattr(experts, attr)
                if captured is None and fresh is None:
                    continue
                if _layout(captured) != _layout(fresh):
                    raise RuntimeError(
                        f"{type(experts).__name__}.{attr}: {_layout(fresh)} after the reload, {_layout(captured)} at load"
                    )
                if fresh is not captured:
                    captured.copy_(fresh)
                    setattr(experts, attr, captured)
                rebound += 1
    return rebound
