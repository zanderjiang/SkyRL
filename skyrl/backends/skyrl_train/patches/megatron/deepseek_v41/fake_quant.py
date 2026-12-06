"""Fake quantization of native DeepSeek-V4.1 training at vLLM 0.33's SM100 quantization points.

``SKYRL_DSV41_FAKE_QUANT=vllm_sm100`` makes the BF16 trainer compute on the values the rollout engine computes on:
every operand vLLM 0.33's default SM100 program quantizes (``docs/v41-native-precision.md``, rows 6-39) is
quantized here and immediately dequantized to BF16, with a straight-through (identity) gradient. Each dequantized
value equals the engine's operand bit for bit for the same input: same block, same scale rule, same rounding.

Activations (each rule transcribes the producing kernel):

- ``q_fi`` (FlashInfer CuTe-DSL ``mxfp8_quantize``; ``query_quant`` re-implements it; TRT-LLM-gen's FC1 epilogue uses
  it for FC2's input): E4M3 per 32 along K, UE8M0 scale rounded up from ``fl(amax * fl(1/448))``, no amax floor.
  Inputs of ``wq_a``, ``wkv``, ``wq_b``, the indexer's ``wq_b``, the shared expert's ``w13`` / ``w2``, Engram ``wkv``
  and the routed experts' FC1 / FC2.
- the mega attention's output cast: E4M3 per 32 dims of one head, scale ``2^ceil(log2(max(amax, 1e-4) / 448))``.
  ``wo_a``'s input (the einsum in megatron-core's DSv4 attention).
- DeepGEMM's ``QuantizeToFP8`` epilogue on ``wo_a``'s BF16 output: the same ceil, exponent floored at 2^-22 (the same
  values as the 1e-4 floor). ``wo_b``'s input.
- KV cache: the window record (E4M3 per 32 over all 512 dims, 1e-4 floor) and the compressed NVFP4 record (E2M1 per
  16, E4M3 scale ``e4m3(clamp(fl(amax * fl(1/6)), 2^-9, 448))``, on the FP32 RoPE). Indexer key (per 128) and query
  (per head) in E4M3 with the 1e-4 floor. These four are called from ``attention.py``.

For BF16 inputs the 1e-4-floored rules all reduce to one: the exact ceiling of ``amax / 448`` (BF16 ``amax / 448``
is a power of two or at least 0.4 % away from one, so the kernels' ``log2`` / IEEE-division forms cannot round
across), floored at 2^-22. They are only applied to BF16 values, which is asserted.

Weights: every FP8 / MXFP4 weight of the release (``wq_a``, ``wkv``, ``wq_b``, ``wo_a``, ``wo_b``, the indexer's
``wq_b``, shared and routed experts, Engram ``wkv``) is replaced in the forward by the decode of what the weight sync
exports from the current BF16 master (``bridge.requantize_like_release``: the export quantizer itself). At step 0
the masters are exact decodes and both formats re-quantize them to the same values.

Structure the engine imposes: the routed experts' FC2 input is the *unweighted* SwiGLU and the routing weight enters
after FC2 (TRT-LLM-gen's finalize), so the experts run with unit probabilities and the FC2 rows are scaled by the
probabilities afterwards (one BF16 rounding per row, as FC2's own output rounding).

Not reproduced (the remaining trainer / engine gap; none is a quantization point): the trainer's BF16 RoPE tables
and BF16 RoPE outputs ahead of the window KV, the BF16 FC1 output and SwiGLU ahead of the routed FC2 quantizer (the
engine keeps FP32), the normalized BF16 attention output ahead of its cast (the engine casts the unnormalized FP32
O), the shared expert's double-rounded SwiGLU, every GEMM's accumulation order, the routed combine and the mHC / norm
kernels.

Training is unchanged otherwise: the optimizer, gradient dtypes and recompute see the BF16 masters; only the forward
values change, and gradients pass straight through every quantizer. Under tensor / expert parallelism each rank
quantizes its own shard, which equals the shard of the full tensor's quantization because every shard of a
quantized dimension starts on a block edge (asserted).
"""

import functools
import math
import os
from contextlib import contextmanager

import torch
from loguru import logger

RECIPE = "vllm_sm100"
# The one switch. Installed hooks read it per call (``attention.FAKE_QUANT_KV`` carries it for the KV points).
ENABLED = os.environ.get("SKYRL_DSV41_FAKE_QUANT", "") == RECIPE

E4M3_MAX = 448.0
E2M1_MAX = 6.0
MX_BLOCK = 32  # MXFP8 activations, MXFP4 weights (1 x 32 along K), FP8 weights (32 x 32)
NVFP4_BLOCK = 16
INDEX_BLOCK = 128
KV_ROPE_DIM = 64  # the KV's last 64 dims carry RoPE, the 448 before them do not
MIN_SCALE_EXP = -22  # 2^ceil(log2(1e-4 / 448)); DeepGEMM's kMinSFExponent - 127
# RN-even E2M1 (cvt.rn.satfinite.e2m1x2.f32): midpoints between grid values; ties go to the even code, so up at
# 0.75, 1.75 and 3.5 and down at 0.25, 1.25, 2.5 and 5.
_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_E2M1_TIES_UP = (0.75, 1.75, 3.5)


class _StraightThrough(torch.autograd.Function):
    """Forward: ``value`` (computed without autograd); backward: the identity to ``x``."""

    @staticmethod
    def forward(ctx, x, value):
        return value.view_as(value)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def straight_through(x: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    assert value.shape == x.shape and value.dtype == x.dtype, (tuple(value.shape), value.dtype, x.dtype)
    if not (torch.is_grad_enabled() and x.requires_grad):
        return value
    return _StraightThrough.apply(x, value)


# ----------------------------------------------------------------------------------------------------------------
# Quantize -> dequantize. Each takes a tensor whose last dim is a multiple of its block and returns the dequantized
# values in FP32 (exact: an E4M3 / E2M1 code times a power of two or an E4M3 scale).
# ----------------------------------------------------------------------------------------------------------------


def _blocks(x: torch.Tensor, block: int) -> torch.Tensor:
    assert x.size(-1) % block == 0, f"last dim {x.size(-1)} is not a multiple of the {block}-wide quantization block"
    return x.float().unflatten(-1, (-1, block))


def _pow2(exp: torch.Tensor) -> torch.Tensor:
    """Exact FP32 ``2^exp`` for int32 ``exp`` in [-127, 127] (bit construction; -127 is the one subnormal)."""
    normal = ((exp + 127).clamp(min=1) << 23).view(torch.float32)
    return torch.where(exp >= -126, normal, torch.full_like(normal, 2.0**-127))


def _e4m3(y: torch.Tensor) -> torch.Tensor:
    """``cvt.rn.satfinite.e4m3`` of FP32 ``y``, as FP32."""
    return y.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).float()


def _ceil_log2(x: torch.Tensor) -> torch.Tensor:
    """Exact ``ceil(log2(x))`` of positive normal FP32 ``x`` from its bits, int32."""
    bits = x.view(torch.int32)
    return ((bits >> 23) & 0xFF) - 127 + ((bits & 0x7FFFFF) != 0).to(torch.int32)


def mxfp8_fi(x: torch.Tensor, block: int = MX_BLOCK) -> torch.Tensor:
    """``q_fi``: FlashInfer's ``float_to_ue8m0_fast`` / ``ue8m0_to_inv_scale_fast`` / ``cvt.rn.satfinite.e4m3``."""
    v = _blocks(x, block)
    nm = v.abs().amax(dim=-1, keepdim=True) * v.new_tensor(1.0 / E4M3_MAX)  # fl(amax * fl(1/448))
    bits = nm.view(torch.int32)
    exp, mant = (bits >> 23) & 0xFF, bits & 0x7FFFFF
    # Round up when the mantissa is nonzero, except for subnormal nm <= 2^-127; clamp to 254; nm <= 0 -> 0.
    bump = (mant != 0) & ~((exp == 0) & (mant <= 0x400000))
    e = torch.where(nm <= 0, 0, (exp + bump.to(torch.int32)).clamp(max=254))
    inv = torch.where(e == 0, 0.0, ((254 - e) << 23).view(torch.float32))  # 2^(127 - e); e = 0 -> 0
    return (_e4m3(v * inv) * _pow2(e - 127)).flatten(-2)


def mxfp8_pow2_floor(x: torch.Tensor, block: int) -> torch.Tensor:
    """The 1e-4-floored power-of-two rule on BF16 ``x``: window KV writer, indexer q / k, attention output cast,
    DeepGEMM's ``QuantizeToFP8`` (``2^max(ceil(log2(amax / 448)), -22)``, codes ``e4m3(x * 2^-e)``)."""
    assert x.dtype == torch.bfloat16, f"the floored E4M3 rule is emulated for BF16 inputs only, got {x.dtype}"
    v = _blocks(x, block)
    amax = v.abs().amax(dim=-1, keepdim=True)
    e = _ceil_log2(torch.clamp(amax, min=1e-4) / E4M3_MAX).clamp(min=MIN_SCALE_EXP)
    return (_e4m3(v * _pow2(-e)) * _pow2(e)).flatten(-2)


def _e2m1(q: torch.Tensor) -> torch.Tensor:
    """``cvt.rn.satfinite.e2m1`` of FP32 ``q``, as FP32 (sign kept, -0 included)."""
    a = q.abs()
    idx = torch.bucketize(a, q.new_tensor(_E2M1_MIDPOINTS))  # midpoints go down
    for tie in _E2M1_TIES_UP:
        idx = idx + (a == tie).to(idx.dtype)
    return torch.copysign(q.new_tensor(_E2M1_GRID)[idx], q)


def nvfp4_kv(x: torch.Tensor) -> torch.Tensor:
    """vLLM's NVFP4 compressed-KV record (``_rope_quant_insert_nvfp4_kernel``) on FP32 ``x``."""
    v = _blocks(x, NVFP4_BLOCK)
    amax = v.abs().amax(dim=-1, keepdim=True)
    scale = _e4m3((amax * v.new_tensor(1.0 / E2M1_MAX)).clamp(2.0**-9, E4M3_MAX))
    return (_e2m1(v / scale) * scale).flatten(-2)


# ----------------------------------------------------------------------------------------------------------------
# Activation points (straight-through)
# ----------------------------------------------------------------------------------------------------------------


def _fq(x: torch.Tensor, quantize) -> torch.Tensor:
    with torch.no_grad():
        value = quantize(x.detach()).to(x.dtype)
    return straight_through(x, value)


def window_kv(kv: torch.Tensor) -> torch.Tensor:
    """Window KV (528 B MXFP8 record, ``fused_deepseek_v4_qnorm_rope_kv_insert`` with ``kv_mxfp8``): per 32 of the 512
    dims after RoPE, on the BF16-rounded RoPE output."""
    return _fq(kv, functools.partial(mxfp8_pow2_floor, block=MX_BLOCK))


def compressed_kv(kv: torch.Tensor, kv_fp32: torch.Tensor) -> torch.Tensor:
    """Compressed KV (288 B NVFP4 record). The writer quantizes the FP32 RoPE of the BF16 latent, not its BF16
    rounding: ``kv_fp32`` is that, ``kv`` the trainer's BF16 RoPE output the gradient flows through."""
    assert kv_fp32.dtype == torch.float32 and kv_fp32.shape == kv.shape
    with torch.no_grad():
        value = nvfp4_kv(_writer_nope_rotation(kv_fp32)).to(kv.dtype)  # at most 6 significant bits: exact in BF16
    return straight_through(kv, value)


def _writer_nope_rotation(x: torch.Tensor) -> torch.Tensor:
    """The NVFP4 writer rotates the NoPE pairs too, by (cos, sin) = (1, 0): ``even - odd*0`` and ``odd + even*0``
    turn a -0 into +0 when the pair's other value is negative or +0. Only the sign of a zero can change."""
    even, odd = x[..., :-KV_ROPE_DIM].unflatten(-1, (-1, 2)).unbind(-1)
    nope = torch.stack((even - odd * 0.0, odd + even * 0.0), dim=-1).flatten(-2)
    return torch.cat((nope, x[..., -KV_ROPE_DIM:]), dim=-1)


def index_k(k: torch.Tensor) -> torch.Tensor:
    """Indexer key cache (``indexer_k_store``, FP8 path): one E4M3 scale per 128-dim key."""
    return _fq(k, functools.partial(mxfp8_pow2_floor, block=INDEX_BLOCK))


def index_q(q: torch.Tensor) -> torch.Tensor:
    """Indexer query (``fused_indexer_q``): one E4M3 scale per (token, head) of 128 dims (folded into the weights)."""
    return _fq(q, functools.partial(mxfp8_pow2_floor, block=INDEX_BLOCK))


def attention_output(o: torch.Tensor) -> torch.Tensor:
    """FlashMLA mega attention's FP8 output cast, per 32 dims of one head (``wo_a``'s input)."""
    return _fq(o, functools.partial(mxfp8_pow2_floor, block=MX_BLOCK))


_ACTIVATION_RULES = {
    "fi": mxfp8_fi,
    "dg": functools.partial(mxfp8_pow2_floor, block=MX_BLOCK),
}


# ----------------------------------------------------------------------------------------------------------------
# Weights: the decode of the weight sync's export
# ----------------------------------------------------------------------------------------------------------------


def release_weight(weight: torch.Tensor, hf_param: str) -> torch.Tensor:
    """``decode(export(weight))`` for one 2-D BF16 weight, through the bridge's export quantizer. ``hf_param`` is the
    checkpoint name: routed experts (``.ffn.experts.``) go to MXFP4 1 x 32, every other weight to FP8 32 x 32."""
    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41 import bridge

    rows, cols = weight.shape
    mxfp4 = ".ffn.experts." in hf_param
    shape = (rows, cols // MX_BLOCK) if mxfp4 else (math.ceil(rows / MX_BLOCK), math.ceil(cols / MX_BLOCK))
    # The release's scales are E8M0; the export reads only their shape and dtype.
    source_scale = torch.empty(shape, dtype=torch.float8_e8m0fnu, device="meta")
    q_weight, q_scale = bridge.requantize_like_release(hf_param, weight.detach(), source_scale)
    return bridge.dequantize_like_release(hf_param, q_weight, q_scale, dtype=weight.dtype)


class _WeightCache:
    """Dequantized weights of the layer running now, reused by every MLP chunk and by the backward's MoE recompute.
    Entries are cleared when a model forward starts (the weights may have stepped), when a forward without autograd
    ends, and when the backward that used them finishes; at most one decoder layer's weights are held."""

    def __init__(self):
        self.owner = None
        self.values = {}
        self.callback_task = None

    def clear(self):
        self.owner = None
        self.values = {}

    def get(self, owner, key, tensors, compute):
        if owner != self.owner:
            self.clear()
            self.owner = owner
        task = torch._C._current_graph_task_id()
        if task != -1 and task != self.callback_task:
            self.callback_task = task
            torch.autograd.Variable._execution_engine.queue_callback(self.clear)
        stamp = tuple((t.data_ptr(), tuple(t.shape)) for t in tensors)
        cached = self.values.get(key)
        if cached is None or cached[0] != stamp:
            with torch.no_grad():
                cached = (stamp, compute())
            self.values[key] = cached
        return cached[1]


_CACHE = _WeightCache()


def _fake_quant_weights(module, original, owner, hf_param):
    weights = original()
    if not ENABLED:
        return weights
    values = _CACHE.get(
        owner,
        id(module),
        weights,
        lambda: [release_weight(w.reshape(-1, w.size(-1)), hf_param).view_as(w) for w in weights],
    )
    return [straight_through(w, v) for w, v in zip(weights, values)]


# ----------------------------------------------------------------------------------------------------------------
# wo_a: the einsum inside megatron-core's DSv4 attention forward
# ----------------------------------------------------------------------------------------------------------------

WO_A_EQUATION = "...gd,grd->...gr"


class _AttentionTorch:
    """Stands in for ``torch`` inside megatron-core's DSv4 attention module while a V4.1 attention forward runs, so the
    grouped output projection (``wo_a``) sees the cast attention output and the exported weight."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def einsum(equation, *operands):
        if equation != WO_A_EQUATION:
            return torch.einsum(equation, *operands)
        o, w = operands  # [..., groups, group_dim], [groups, rank, group_dim] (a view of linear_o_group_proj)
        assert w.size(1) % MX_BLOCK == 0 and w.size(2) % MX_BLOCK == 0, f"wo_a shard {tuple(w.shape)} splits a block"
        with torch.no_grad():
            value = release_weight(w.reshape(-1, w.size(-1)), "attn.wo_a.weight").view_as(w)
        return torch.einsum(equation, attention_output(o), straight_through(w, value))


@contextmanager
def _wo_a_fake_quant():
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attn,
    )

    original = dsv4_attn.torch
    dsv4_attn.torch = _AttentionTorch()
    try:
        yield
    finally:
        dsv4_attn.torch = original


# ----------------------------------------------------------------------------------------------------------------
# Installation
# ----------------------------------------------------------------------------------------------------------------

# Megatron module (name suffix) -> (checkpoint weight under ``layers.{i}.``, input rule, gated [w1; w3] rows).
_LINEARS = {
    "self_attention.linear_q_down_proj": ("attn.wq_a.weight", "fi", False),
    "self_attention.linear_kv_proj": ("attn.wkv.weight", "fi", False),
    "self_attention.linear_q_up_proj": ("attn.wq_b.weight", "fi", False),
    "self_attention.linear_proj": ("attn.wo_b.weight", "dg", False),
    "self_attention.core_attention.indexer.linear_wq_b": ("attn.indexer.wq_b.weight", "fi", False),
    "mlp.shared_experts.linear_fc1": ("ffn.shared_experts.w1.weight", "fi", True),
    "mlp.shared_experts.linear_fc2": ("ffn.shared_experts.w2.weight", "fi", False),
    "mlp.experts.linear_fc1": ("ffn.experts.*.w1.weight", "fi", True),
    "mlp.experts.linear_fc2": ("ffn.experts.*.w2.weight", "fi", False),
    "engram.linear_wkv": ("engram.wkv.weight", "fi", False),
}


def _layer_of(name: str):
    """``decoder.layers.{n}...`` -> (hybrid layer n, logical DeepSeek layer n // 2)."""
    parts = name.split(".")
    n = int(parts[parts.index("layers") + 1])
    return n, n // 2


def _input_pre_hook(rule):
    quantize = _ACTIVATION_RULES[rule]

    def hook(module, args):
        if not ENABLED:
            return None
        assert args, "fake quant expects the linear's input as its first positional argument"
        return (_fq(args[0], quantize), *args[1:])

    return hook


def _check_blocks(name, module, gated):
    for w in module._get_weight_tensors():
        out, inp = w.reshape(-1, w.size(-1)).shape
        rows = out // 2 if gated else out
        assert inp % MX_BLOCK == 0 and rows % MX_BLOCK == 0, (
            f"{name}: local weight {tuple(w.shape)} does not start every shard on a {MX_BLOCK}-wide block edge; "
            "fake quantization needs block-aligned tensor / expert parallel shards"
        )


def _routed_experts_forward(experts):
    """The engine's FC2 input is the unweighted SwiGLU and the routing weight scales FC2's BF16 rows (TRT-LLM-gen's
    finalize): run the experts with unit probabilities and scale their output rows."""
    forward = experts.forward

    @functools.wraps(forward)
    def wrapped(hidden, tokens_per_expert, permuted_probs, *args, **kwargs):
        if not ENABLED:
            return forward(hidden, tokens_per_expert, permuted_probs, *args, **kwargs)
        output, bias = forward(hidden, tokens_per_expert, torch.ones_like(permuted_probs), *args, **kwargs)
        assert bias is None and output.size(0) == permuted_probs.size(0)
        return (output.float() * permuted_probs.unsqueeze(-1).float()).to(output.dtype), bias

    return wrapped


def _attention_forward(attention):
    forward = attention.forward

    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        if not ENABLED:
            return forward(*args, **kwargs)
        with _wo_a_fake_quant():
            return forward(*args, **kwargs)

    return wrapped


def install(model) -> None:
    """Install every quantization point on a V4.1 ``HybridModel``. Idempotent."""
    if getattr(model, "_dsv41_fake_quant", False):
        return
    from megatron.core.transformer.moe.experts import TEGroupedMLP

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.attention import (
        DSv41HybridSelfAttention,
    )

    config = model.config
    # TE must return the weight gradient to the straight-through node, not add it to main_grad behind its back.
    assert not config.gradient_accumulation_fusion, f"{RECIPE} fake quant needs gradient_accumulation_fusion=False"
    assert not getattr(config, "delay_wgrad_compute", False), f"{RECIPE} fake quant needs delay_wgrad_compute=False"
    assert not getattr(config, "moe_apply_probs_on_input", False), f"{RECIPE} applies the routing weight after FC2"
    glu_interleave = getattr(config, "moe_mlp_glu_interleave_size", None)
    assert glu_interleave is None or glu_interleave % MX_BLOCK == 0, "gate / up interleave splits a 32 x 32 block"
    counts = {}
    for name, module in model.named_modules():
        if isinstance(module, DSv41HybridSelfAttention):
            module.forward = _attention_forward(module)
            counts["wo_a"] = counts.get("wo_a", 0) + 1
            continue
        if isinstance(module, TEGroupedMLP):
            assert not module._with_fused_impl, "the TE op-fuser MoE path bypasses the FC2 input quantizer"
            module.forward = _routed_experts_forward(module)
        point = next((p for suffix, p in _LINEARS.items() if name.endswith("." + suffix)), None)
        if point is None:
            continue
        hf_suffix, rule, gated = point
        hybrid_layer, layer_id = _layer_of(name)
        _check_blocks(name, module, gated)
        original = module._get_weight_tensors
        module._get_weight_tensors = functools.partial(
            _fake_quant_weights, module, original, hybrid_layer, f"layers.{layer_id}.{hf_suffix}"
        )
        module.register_forward_pre_hook(_input_pre_hook(rule))
        counts[hf_suffix] = counts.get(hf_suffix, 0) + 1
    assert counts.get("wo_a"), "no DeepSeek-V4.1 attention found to fake-quantize"
    model._dsv41_fake_quant = True
    logger.info(f"DeepSeek-V4.1 fake quant ({RECIPE}): {sorted(counts.items())}")


def run_forward(model, forward):
    """Run ``forward()`` (one ``HybridModel.forward``) with fake quantization: install once, decode the weights afresh
    (an optimizer step may have changed them), and drop the decodes after a forward no backward will follow."""
    install(model)
    _CACHE.clear()
    try:
        return forward()
    finally:
        if not torch.is_grad_enabled():
            _CACHE.clear()
