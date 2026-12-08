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
the masters are exact decodes and both formats re-quantize them to the same values. Every weight is decoded in
each forward (the routed experts by a compiled program), one layer at a time, and decoded again for its module's
backward (``_Decode``): kept for the step, or until the backward, the decodes would not fit beside the masters.
``weights_changed`` (called by the Megatron strategy at each optimizer step, checkpoint load and offload /
backload) drops them.

The engine's other rounding points (rows 2-5, 13-16, 22, 27-33): where the native trainer rounds a value to BF16
that the engine keeps in FP32, the forward takes the engine's value, straight-through to the native one:

- mHC: FP32 coefficients (``fn`` read as TF32, the reference's ``rsqrt(mean(x^2) + rms_norm_eps)``), FP32 collapse
  and residual update, each rounded once (``mhc_mappings``, ``_mhc_apply``).
- RoPE in FP32 with FP32 cos / sin, rounded once (``_fp32_rope_tables``).
- the compressor's GEMMs kept in FP32 through the pool and the norm (``_compressor_forward``).
- the attention output: the engine's sparse attention program recomputed in FP32 (BF16 P, lazy running max), its
  unnormalized output inverse-rotated in FP32 and cast with the normalization folded in (``attention_fp32``); the
  BF16 FlashMLA output stays the gradient path.
- the routed experts: FC1 kept in FP32, the clamped SwiGLU in FP32, unweighted (``_routed_fc2_input``); the routing
  weight enters after FC2 in the FP32 finalize, so the experts run with unit probabilities and the dispatcher's
  unpermute merges the FP32 probabilities (``_routed_experts_forward``, ``_combine_with_probs``).
- under tensor parallelism, ``wo_b`` and the shared expert's FC2 (the row-parallel linears): each rank's partial
  product in FP32, reduced (reduce-scattered under sequence parallelism) in FP32, rounded once
  (``_RowParallelFP32``); TE rounds each rank's partial to BF16 and reduces in BF16.

Not reproduced (none is a quantization point): every GEMM's accumulation order, the order of the attention's, the
finalize's and the TP reduction's FP32 sums, the math functions' last bits (``rsqrt``, ``exp2``, the approximate
reciprocal) and the shared expert's double-rounded SwiGLU (native rounds the same two points).

Training is unchanged otherwise: the optimizer, gradient dtypes and recompute see the BF16 masters; only the forward
values change, and gradients pass straight through every quantizer: dgrad multiplies with the decoded weight, wgrad
with the input before its quantizer (IsoExec's operand; ``wo_b`` takes its quantized input, as IsoExec does). With
gradient-accumulation fusion the weight-gradient GEMMs accumulate into the masters' FP32 ``main_grad`` as for
unquantized weights (``decoded_weight``). Under tensor / expert parallelism each rank quantizes its own shard, which
equals the shard of the full tensor's quantization because every shard of a quantized dimension starts on a block
edge (asserted).
"""

import functools
import math
import os
import weakref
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


def attention_output_fp32(o: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The engine's cast of its attention output (``lowbit_tile32``): ``o [..., heads, head_dim]`` the UNNORMALIZED FP32
    output after the inverse RoPE, ``scale [..., heads]`` its normalization ``1 / (l + sink)``. Per 32 dims of one
    head: ``amax = max(1e-4, max|o| * scale)``, the IEEE quotient ``amax / 448``, its exact power-of-two ceiling
    ``2^e``, codes ``cvt.rn.satfinite.e4m3(o * (scale * 2^-e))``; returns the decoded values (normalized)."""
    assert o.dtype == torch.float32 and scale.shape == o.shape[:-1], (o.dtype, tuple(scale.shape), tuple(o.shape))
    v = _blocks(o, MX_BLOCK)
    s = scale.float()[..., None, None]
    amax = torch.clamp(v.abs().amax(dim=-1, keepdim=True) * s, min=1e-4)
    e = _ceil_log2(amax / E4M3_MAX)
    return (_e4m3(v * (s * _pow2(-e))) * _pow2(e)).flatten(-2)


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
    """Indexer query (``fused_indexer_q``): one E4M3 scale per (token, head) of 128 dims. The scale is a power of two,
    so applying it in the logits MMA (IsoExec) or folding it into the weights (vLLM) changes no bit."""
    return _fq(q, functools.partial(mxfp8_pow2_floor, block=INDEX_BLOCK))


def index_scores(q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Rows 20-21: the indexer's logits as DeepGEMM's SM100 MQA logits kernel computes them (the engine's and
    IsoExec's): per (row, key) and head the FP32 dot product of the dequantized FP8 query and key, ``bf16(relu(d))``;
    four BF16 ``fma.rn`` chains over the heads ``4i + c`` in ascending ``i``; ``(c0 + c2) + (c1 + c3)`` in BF16.
    ``q [s, b, h, d]`` and ``k [t, b, d]`` hold the fake-quantized values, ``weights [s, b, h]`` BF16 values (the
    weights projection times the exact power of two ``(d * h)^-0.5``). Returns ``[s, b, t]`` FP32 holding BF16."""
    heads = q.size(2)
    assert heads % 4 == 0, heads
    d = torch.einsum("sbhd,tbd->sbht", q.float(), k.float())
    s = d.relu_().bfloat16().float()
    w = weights.float()
    chains = []
    for c in range(4):
        acc = torch.zeros_like(s[:, :, 0])
        for h in range(c, heads, 4):  # the product of two BF16 values is exact in FP32: one rounding, to BF16
            acc = torch.addcmul(acc, s[:, :, h], w[:, :, h, None]).bfloat16().float()
        chains.append(acc)
    low = (chains[0] + chains[2]).bfloat16().float()
    high = (chains[1] + chains[3]).bfloat16().float()
    return (low + high).bfloat16().float()


def index_topk(scores: torch.Tensor, k: int):
    """``torch.topk`` under the engine's top-k order: score descending, ties to the lower position (``dsa_topk``)."""
    order = scores.sort(dim=-1, descending=True, stable=True)
    return order.values[..., :k], order.indices[..., :k]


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


class _WeightStraightThrough(torch.autograd.Function):
    """Forward: ``value``, the decode of ``weight``; backward: the identity to ``weight``.

    Under gradient-accumulation fusion TE (and megatron-core's own linears) accumulate the weight-gradient GEMM into
    the FP32 ``main_grad`` of the tensor they were handed, mark that tensor ``grad_added_to_main_grad`` and return a
    placeholder gradient. Handed this node's output (``decoded_weight``), they find the master's ``main_grad`` on it;
    this backward moves the mark to the master before DDP's hook reads it, so the hook skips the placeholder as it
    does for an unquantized weight. Without fusion the gradient passes through and the hook adds it.

    The node runs once every reader of the decode in its forward has returned its weight gradient (TE's dgrad and
    wgrad, every MLP chunk), so it also releases the decode (``_Decode.reader_done``)."""

    @staticmethod
    def forward(ctx, weight, value, decode):
        out = value.view_as(value)
        ctx.weight = weight
        ctx.out = weakref.ref(out)
        ctx.decode = decode
        return out

    @staticmethod
    def backward(ctx, grad):
        out = ctx.out()
        if out is not None and getattr(out, "grad_added_to_main_grad", False):
            ctx.weight.grad_added_to_main_grad = True
        if ctx.decode is not None:
            _CACHE.reader_done(ctx.decode)
        return grad, None, None


def decoded_weight(weight: torch.Tensor, value: torch.Tensor, decode=None) -> torch.Tensor:
    """The tensor a linear multiplies with: ``value`` (the decode), straight-through to ``weight``, carrying
    ``weight``'s ``main_grad`` and an unset ``grad_added_to_main_grad`` for gradient-accumulation fusion. ``decode``:
    the ``_Decode`` holding ``value``, released when this node's backward has run."""
    assert value.shape == weight.shape and value.dtype == weight.dtype, (tuple(value.shape), value.dtype, weight.dtype)
    if not (torch.is_grad_enabled() and weight.requires_grad):
        return value
    out = _WeightStraightThrough.apply(weight, value, decode)
    if decode is not None:
        decode.pending += 1
    for attr in ("main_grad", "zero_out_wgrad"):
        if hasattr(weight, attr):
            setattr(out, attr, getattr(weight, attr))
    if hasattr(weight, "grad_added_to_main_grad"):
        out.grad_added_to_main_grad = False
    return out


class _Decode:
    """The decode of one weight (``[N, K]``), or of a grouped linear's local experts (``[E, N, K]``), for one model
    forward, holding memory only while its layer needs it.

    Kept for the step, the decodes would not fit beside the masters at 3 x 8 (46.4 GiB per GPU at TP4 / EP24, 42.2 of
    it routed experts). A decode is made at its first use in a forward (``fill`` writes it in place: per expert, or
    in 32-row pieces, so its temporaries stay small) and shared by the layer's MLP chunks. Its storage is released
    when the forward decodes another layer's weights, refilled with the same values when the backward reaches a module
    that reads it (``_refill_post_hook``), and released again once every reader's backward has run (``pending``
    straight-through nodes, ``_WeightStraightThrough``). TE saved views of ``value`` for its dgrad (and, under
    gradient-accumulation fusion, closes over them); the views keep their identity, storage and version, so they read
    the refill."""

    def __init__(self, obj, key, owner, shape, dtype, device, fill):
        self.ref = weakref.ref(obj)
        self.key = key  # (generation, forward, the weights' storages)
        self.owner = owner  # (layer, generation, forward): a forward releases the decodes of other layers
        self.fill = fill
        self.pending = 0  # straight-through nodes whose backward has not run
        self.streams = []  # the CUDA streams that read ``value``
        self.value = torch.empty(shape, dtype=dtype, device=device)
        self.nbytes = self.value.untyped_storage().nbytes()
        with torch.no_grad():
            fill(self.value)

    @property
    def live(self) -> bool:
        return self.value.untyped_storage().nbytes() > 0

    def use(self):
        """Record the current stream as a reader (megatron-core runs the overlapped shared expert on its own stream)."""
        if self.value.is_cuda:
            stream = torch.cuda.current_stream(self.value.device)
            if stream not in self.streams:
                self.streams.append(stream)
            self.value.record_stream(stream)

    def release(self):
        self.value.untyped_storage().resize_(0)

    def refill(self):
        storage = self.value.untyped_storage()
        storage.resize_(self.nbytes)
        # Written through an alias: an in-place write to ``value`` would bump the version its saved views carry.
        alias = self.value.new_empty(0).set_(storage, self.value.storage_offset(), self.value.shape, self.value.stride())
        with torch.no_grad():
            self.fill(alias)
        if self.value.is_cuda:
            current = torch.cuda.current_stream(self.value.device)
            for stream in self.streams:
                if stream != current:
                    stream.wait_stream(current)
                self.value.record_stream(stream)


def _layer_of_param(hf_param: str):
    parts = hf_param.split(".")
    return int(parts[1]) if parts[0] == "layers" and parts[1].isdigit() else hf_param


class _WeightCache:
    """The decoded weights of the running forward (``_Decode``) and, per module, the tensors handed to it.

    Within one model forward a weight is decoded once and a module's decoded weights (and their straight-through
    nodes) are built once, shared by its MLP chunks; a recompute in the backward reads the same decodes through its
    own nodes. ``invalidate`` (``weights_changed``: each optimizer step, checkpoint load and offload / backload)
    drops them all; a weight whose storage was replaced is decoded afresh."""

    def __init__(self):
        self.generation = 0
        self.forward = 0  # model forwards started (``run_forward``)
        self.decodes = {}  # id(weight or grouped module) -> its _Decode in the latest forward
        self.modules = {}  # id(module) -> (weakref(module), key, tensors handed to the module, its _Decodes)
        self.live = []  # the _Decodes holding memory
        self.callback_task = None  # the backward that releases them when it ends

    def invalidate(self):
        self.generation += 1
        self.release_all()
        self.decodes.clear()
        self.modules.clear()

    def _get(self, obj, key, owner, make) -> _Decode:
        hit = self.decodes.get(id(obj))
        if hit is not None and hit.ref() is obj and hit.key == key:
            self.make_live([hit])
            return hit
        if torch._C._current_graph_task_id() == -1:  # in a forward: one layer's decodes at a time
            self._release_others(owner)
        hit = make()
        self.decodes[id(obj)] = hit
        self.live.append(hit)
        return hit

    def decode(self, obj, weight: torch.Tensor, hf_param: str, layer=None) -> _Decode:
        """``weight`` (a 2-D weight or a view of one) decoded, once per forward; ``obj`` the tensor it is cached on."""
        key = (self.generation, self.forward, _storage_stamp(weight))
        owner = (_layer_of_param(hf_param) if layer is None else layer, self.generation, self.forward)
        return self._get(obj, key, owner, lambda: _Decode(obj, key, owner, weight.shape, weight.dtype, weight.device,
                                                          functools.partial(_decode_into, weight=weight,
                                                                            hf_param=hf_param)))

    def decode_group(self, module, weights, hf_param) -> _Decode:
        """A grouped linear's weights (one per local expert) decoded into one ``[E, N, K]`` tensor, once per forward."""
        key = (self.generation, self.forward, tuple(_storage_stamp(w) for w in weights))
        owner = (_layer_of_param(hf_param), self.generation, self.forward)
        w = weights[0]
        return self._get(module, key, owner, lambda: _Decode(module, key, owner, (len(weights), *w.shape), w.dtype,
                                                             w.device, functools.partial(_decode_experts_into,
                                                                                         weights=weights,
                                                                                         hf_param=hf_param)))

    def make_live(self, decodes):
        """Refill ``decodes`` if released. In a forward (a recompute, an MLP chunk after another layer decoded) the
        other layers' decodes are released first; in the backward they are released by their readers."""
        dead = [d for d in decodes if not d.live]
        if not dead:
            return
        if torch._C._current_graph_task_id() == -1:
            self._release_others(dead[0].owner)
        for d in dead:
            d.refill()
            self.live.append(d)

    def reader_done(self, decode):
        decode.pending -= 1
        if decode.pending <= 0 and decode.live:
            decode.release()
            self.live = [d for d in self.live if d is not decode]
        self.release_after_backward()

    def release_all(self):
        self._release_others(None)

    def release_after_backward(self):
        """Release whatever is still live when the running backward ends (decodes no gradient reached)."""
        task = torch._C._current_graph_task_id()
        if task != -1 and task != self.callback_task:
            self.callback_task = task
            torch.autograd.Variable._execution_engine.queue_callback(self.release_all)

    def _release_others(self, owner):
        keep = []
        for d in self.live:
            if d.owner == owner:
                keep.append(d)
            else:
                d.release()
        self.live = keep

    def module_weights(self, module, weights, hf_param):
        grad = torch.is_grad_enabled()
        key = (self.generation, self.forward, grad, torch._C._current_graph_task_id())
        hit = self.modules.get(id(module))
        if hit is not None and hit[0]() is module and hit[1] == key and len(hit[2]) == len(weights):
            self.make_live(hit[3])
            for d in hit[3]:
                d.use()
            return hit[2]
        if len(weights) > 1:
            decode = self.decode_group(module, weights, hf_param)
            values = list(decode.value.unbind(0))
        else:
            decode = self.decode(weights[0], weights[0], hf_param)
            values = [decode.value]
        decode.use()
        tensors = [decoded_weight(w, v, decode) for w, v in zip(weights, values)] if grad else values
        self.modules[id(module)] = (weakref.ref(module), key, tensors, [decode])
        return tensors

    def module_decodes(self, module):
        hit = self.modules.get(id(module))
        return hit[3] if hit is not None and hit[0]() is module else []


def _storage_stamp(weight):
    return weight.data_ptr(), tuple(weight.shape), weight.dtype, weight.device


def _release_weight_like(weight, hf_param):
    return release_weight(weight.reshape(-1, weight.size(-1)), hf_param).view_as(weight)


_DECODE_PIECE = 1 << 24  # elements: larger weights are decoded eagerly in pieces of this size, temporaries ~0.25 GiB


def _decode_into(out, weight, hf_param):
    """``out = _release_weight_like(weight)``. A contiguous CUDA weight of at most ``_DECODE_PIECE`` elements is decoded
    by a compiled program (``_decode_compiled``); a larger one (Engram) eagerly, 32-row pieces at a time, so its
    temporaries stay small (the release's blocks are 1 x 32 or 32 x 32: a piece's decode is the whole decode's rows)."""
    w2 = weight.reshape(-1, weight.size(-1))
    o2 = out.view(-1, out.size(-1))
    if w2.is_cuda and w2.is_contiguous() and w2.numel() <= _DECODE_PIECE:
        _decode_compiled([o2], [w2], hf_param)
        return
    _decode_eager(o2, w2, hf_param)


def _decode_eager(o2, w2, hf_param):
    step = max(1, _DECODE_PIECE // (w2.size(1) * MX_BLOCK)) * MX_BLOCK
    for start in range(0, w2.size(0), step):
        o2[start : start + step].copy_(_release_weight_like(w2[start : start + step], hf_param))


def _decode_experts_into(out, weights, hf_param):
    """``out[e] = _release_weight_like(weights[e])``: one expert per call of a compiled program, so the temporaries
    are one expert's (0.14 GiB above the slot at the 3 x 8 shape, against 2.9 GiB for the layer's experts in one
    program, which is also slower: 5.2 against 3.7-4.1 ms of GPU time per layer)."""
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        if weights[0].is_cuda and all(w.is_contiguous() for w in weights):
            _decode_compiled(list(out), weights, hf_param)
            return
        for o, w in zip(out, weights):
            _decode_eager(o.view(-1, o.size(-1)), w.reshape(-1, w.size(-1)), hf_param)


# (decoded name, shape, dtype, device) -> the compiled decode of one 2-D weight
_DECODERS = {}
COMPILE_SECONDS = 0.0  # the decoders' one-time compile (in the first forward with fake quantization)
EAGER_FALLBACKS = 0  # decodes run eagerly because a compiled program's guards failed (never recompiled mid-step)


def _decode_compiled(outs, weights, hf_param):
    """``outs[i] = release_weight(weights[i])`` for contiguous CUDA weights of one shape: one compiled program per name
    and shape, built at its first use and never recompiled. The eager decode's chain of FP32 and int64 temporaries is
    launch-bound for a dense weight and 5-6x slower for the experts at the 3 x 8 shape; the program's values equal it
    bit for bit. Should a call fail the program's guards (global state such as TF32 or the thread count changed since
    the compile), the remaining weights decode eagerly: same values, no compile."""
    global EAGER_FALLBACKS
    parts = hf_param.split(".")
    if parts[0] == "layers":  # one program for every layer: the layer enters only the export's error messages
        parts[1] = "0"
    w = weights[0]
    key = (".".join(parts), tuple(w.shape), w.dtype, w.device)
    decoder = _DECODERS.get(key)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        if decoder is None:
            decoder = _DECODERS[key] = _compile_decoder(key, w)
        i = 0
        try:
            with torch.compiler.set_stance("fail_on_recompile"):
                for i, (o, w) in enumerate(zip(outs, weights)):
                    o.copy_(decoder(w))
        except RuntimeError as exc:
            if "recompil" not in str(exc).lower():
                raise
            if not EAGER_FALLBACKS:
                logger.warning(f"DeepSeek-V4.1 fake quant: a compiled decode's guards failed; decoding eagerly (same "
                               f"values) instead of recompiling: {str(exc)[:300]}")
            EAGER_FALLBACKS += len(weights) - i
            for o, w in zip(outs[i:], weights[i:]):
                _decode_eager(o, w, hf_param)


def _compile_decoder(key, weight):
    import time

    global COMPILE_SECONDS
    name = key[0]

    def decode(w):
        return release_weight(w, name)

    # A code object of its own: dynamo keeps its compiled entries per code object, under a small limit.
    decode.__code__ = decode.__code__.replace(co_name=f"_dsv41_decode_{len(_DECODERS)}")
    decoder = torch.compile(decode, dynamic=False, fullgraph=True)
    start = time.perf_counter()
    decoder(weight)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    COMPILE_SECONDS += seconds
    logger.info(f"DeepSeek-V4.1 fake quant: compiled the decode of {key[:2]} in {seconds:.1f} s")
    return decoder


_CACHE = _WeightCache()


def weights_changed() -> None:
    """Drop every decoded weight: the masters changed (optimizer step, checkpoint load) or moved (offload /
    backload). The next forward decodes them afresh."""
    _CACHE.invalidate()


def _fake_quant_weights(module, original, hf_param):
    weights = original()
    if not ENABLED:
        return weights
    return list(_CACHE.module_weights(module, weights, hf_param))


def _decoded_group(module) -> torch.Tensor:
    """``[E, N, K]``: the decode of a grouped linear's weights (the values its forward multiplies), no autograd."""
    return _CACHE.decode_group(module, module._dsv41_fq_weights(), module._dsv41_fq_hf_param).value


def _refill_hook(decodes):
    """On the gradient of a module's output: refill its decodes before its backward reads them."""

    def hook(grad):
        _CACHE.make_live(decodes)
        _CACHE.release_after_backward()

    return hook


def _refill_post_hook(module, args, output):
    """Forward hook of every fake-quantized linear: its output's gradient refills the module's decodes."""
    if not (ENABLED and torch.is_grad_enabled()):
        return
    decodes = _CACHE.module_decodes(module)
    if not decodes:
        return
    for out in output if isinstance(output, (tuple, list)) else (output,):
        if isinstance(out, torch.Tensor) and out.requires_grad:
            out.register_hook(_refill_hook(decodes))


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
        param = w if w._base is None else w._base
        decode = _CACHE.decode(param, w, "attn.wo_a.weight", layer=_ATTENTION.get("layer"))
        decode.use()
        cast = _ATTENTION.pop("cast", None)
        if cast is None:  # no FP32 output recorded (the unfused attention kernel): cast the BF16 output
            cast = attention_output(o)
        else:
            assert cast.numel() == o.numel(), (tuple(cast.shape), tuple(o.shape))
            cast = straight_through(o, cast.view(o.shape).to(o.dtype))
        out = torch.einsum(equation, cast, decoded_weight(w, decode.value, decode))
        if out.requires_grad:
            out.register_hook(_refill_hook([decode]))
        return out


# The running V4.1 attention forward's FP32 output (rows 22c-22h): "o" (unnormalized) and "scale" from the sparse
# attention (``attention_fp32``), "cast" after the inverse RoPE (``_inverse_rope``); ``_AttentionTorch.einsum`` takes
# the cast.
_ATTENTION = {}
_LOG2E = 1.44269504  # the FP32 log2(e) of the engine's kernel (CUDART_L2E_F, FlashMLA's LOG_2_E)
_TILE = 64  # list slots per softmax step
_RESCALE_THRESHOLD = 6.0  # log2 units


def _bmm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` of BF16 batches with FP32 accumulation and output."""
    if a.is_cuda:
        return torch.bmm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _slot_order(groups) -> torch.Tensor:
    """The engine's list ``[b, sq, slots]`` from the attention's index groups ``[b, sq, k]`` (-1 = none): the window as
    built (ascending, its pads after), then the compressed top-k in ascending position order with its pads after (the
    indexer top-k emits ascending positions; native's ``topk`` is ordered by score)."""
    window, *compressed = groups
    big = torch.iinfo(torch.int32).max
    ordered = [torch.where(g < 0, big, g.int()).sort(dim=-1).values for g in compressed]
    return torch.cat([window.int(), *(torch.where(g == big, -1, g) for g in ordered)], dim=-1)


def attention_fp32(out, query, kv, sink, groups, softmax_scale, rows_per_chunk=2048) -> None:
    """Rows 22c-22h: the engine's sparse attention never rounds its output to BF16; FlashMLA's prefill (``out``, the
    trainer's output and its gradient path) normalizes it and rounds it to BF16 before the inverse RoPE and the cast.
    Recompute the engine's program (``dualrail_attn_lowbit``, vLLM's mega attention) from the same operands: query
    ``[sq, b, h, d]`` (RoPE applied, BF16), KV ``[skv, b, d]`` (K = V), the index groups ``[b, sq, k]`` (window,
    compressed; -1 = none) in the engine's slot order (``_slot_order``). Per 64-slot step: ``m_t`` = the step's max
    score times ``c = scale * log2 e``; the running max moves only when ``m_t`` exceeds it by more than 6 (then ``O``
    and ``l`` are rescaled by ``2^(m - m')``); ``P = bf16(2^(S c - m))``; ``l`` sums the FP32 ``P``; ``O += P V``
    (BF16 operands, FP32). Keeps the unnormalized ``O`` and ``1 / (l + 2^(sink log2 e - m))`` for ``_inverse_rope``
    and the cast. Runs only inside a fake-quant attention forward."""
    if not (ENABLED and _ATTENTION.get("active")):
        return
    with torch.no_grad():
        sq, b, heads, _ = query.shape
        dv = out.size(-1) // heads
        dev = query.device
        log2e = torch.tensor(_LOG2E, dtype=torch.float32)
        c = torch.tensor(softmax_scale * float(log2e), dtype=torch.float32, device=dev)  # host FP64 product, FP32
        sink_l2 = sink.detach().float() * log2e.to(dev)
        idxs = _slot_order(groups)
        pad = -idxs.size(-1) % _TILE
        o = torch.empty(sq, b, heads, dv, dtype=torch.float32, device=dev)
        scale = torch.empty(sq, b, heads, dtype=torch.float32, device=dev)
        for bi in range(b):
            kv_b = kv[:, bi]
            for start in range(0, sq, rows_per_chunk):
                rows = slice(start, start + rows_per_chunk)
                idx = torch.nn.functional.pad(idxs[bi, rows].long(), (0, pad), value=-1)  # [r, steps * 64]
                r = idx.size(0)
                kvg = kv_b[idx.clamp(min=0)]  # [r, slots, d] BF16
                scores = _bmm_fp32(query[rows, bi], kvg.transpose(1, 2))  # [r, h, slots]
                scores = scores.masked_fill((idx < 0)[:, None, :], float("-inf")).view(r, heads, -1, _TILE)
                step_max = scores.amax(dim=-1) * c  # [r, h, steps]
                m = torch.full((r, heads), -1e30, dtype=torch.float32, device=dev)
                acc = torch.zeros(r, heads, dv, dtype=torch.float32, device=dev)
                l = torch.zeros(r, heads, dtype=torch.float32, device=dev)
                for t in range(scores.size(2)):
                    rescale = (step_max[..., t] - m) > _RESCALE_THRESHOLD
                    new = torch.where(rescale, torch.maximum(step_max[..., t], m), m)
                    a = torch.where(rescale, torch.exp2(m - new), torch.ones_like(m))
                    m = new
                    # exp2(fma(S, c, -m)): the product is exact in FP64, one rounding to FP32 after the add
                    p = torch.exp2((scores[:, :, t].double() * c.double() - m.double()[..., None]).float())
                    l = l * a + p.sum(dim=-1)
                    acc = acc * a[..., None] + _bmm_fp32(p.bfloat16(), kvg[:, t * _TILE : (t + 1) * _TILE, :dv])
                o[rows, bi] = acc
                scale[rows, bi] = torch.where(l == 0, 0.0, 1.0 / (l + torch.exp2(sink_l2 - m)))
        _ATTENTION["o"], _ATTENTION["scale"] = o, scale


def _inverse_rope(rope):
    """megatron-core's out-of-place fused RoPE; on the attention output (``inverse``) it also inverse-rotates the
    unnormalized FP32 output (FP32 tables, ``_fp32_rope_tables``) and casts it as the engine does."""

    def wrapped(t, cos, sin, *args, **kwargs):
        out = rope(t, cos, sin, *args, **kwargs)
        o = _ATTENTION.pop("o", None)
        if o is not None and kwargs.get("inverse"):
            assert cos.dtype == torch.float32 and o.numel() == t.numel(), (cos.dtype, tuple(o.shape), tuple(t.shape))
            with torch.no_grad():
                roped = rope(o.view(t.shape), cos, sin, *args, **kwargs)
                _ATTENTION["cast"] = attention_output_fp32(roped, _ATTENTION.pop("scale").view(t.shape[:-1]))
        return out

    return wrapped


@contextmanager
def _wo_a_fake_quant(layer=None):
    from megatron.core.transformer.experimental_attention_variant import (
        deepseek_v4_hybrid_attention as dsv4_attn,
    )

    original, rope = dsv4_attn.torch, dsv4_attn.fused_mla_rope_out_of_place
    dsv4_attn.torch = _AttentionTorch()
    dsv4_attn.fused_mla_rope_out_of_place = _inverse_rope(rope)
    _ATTENTION.clear()
    _ATTENTION["active"] = True
    _ATTENTION["layer"] = layer
    try:
        yield
    finally:
        _ATTENTION.clear()
        dsv4_attn.torch, dsv4_attn.fused_mla_rope_out_of_place = original, rope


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
# The row-parallel linears: their TP partial sums are reduced in FP32 (``_RowParallelFP32``).
_ROW_PARALLEL = ("attn.wo_b.weight", "ffn.shared_experts.w2.weight")


def _layer_of(name: str):
    """``decoder.layers.{n}...`` -> (hybrid layer n, logical DeepSeek layer n // 2)."""
    parts = name.split(".")
    n = int(parts[parts.index("layers") + 1])
    return n, n // 2


def _input_pre_hook(rule, wgrad_on_input):
    """The linear's input quantizer. ``wgrad_on_input``: the weight gradient multiplies the pre-quantization input
    (IsoExec's straight-through backward: ``dW = dY^T X``), not the quantized one the forward multiplied; the
    linear saves the tensor it was handed for its weight gradient, so ``_input_post_hook`` puts ``X`` in it once
    the forward GEMM has run."""
    quantize = _ACTIVATION_RULES[rule]

    def hook(module, args):
        if not ENABLED:
            return None
        assert args, "fake quant expects the linear's input as its first positional argument"
        x = args[0]
        # Set by the routed experts: the engine's FC2 input and the pre-quantization operand of FC2's weight gradient.
        value, operand = module.__dict__.pop("_dsv41_fq_input", (None, x))
        if value is None:
            with torch.no_grad():
                value = quantize(x.detach()).to(x.dtype)
        assert value.shape == x.shape and value.dtype == x.dtype, (tuple(value.shape), tuple(x.shape))
        q = straight_through(x, value)
        if wgrad_on_input and torch.is_grad_enabled() and any(w.requires_grad for w in module._dsv41_fq_weights()):
            module._dsv41_fq_wgrad_operand = (q, operand)
        return (q, *args[1:])

    return hook


def _input_post_hook(module, args, output):
    pending = module.__dict__.pop("_dsv41_fq_wgrad_operand", None)
    if pending is not None:
        q, operand = pending
        # Not through autograd: the forward's quantized values are consumed; only the saved operand changes.
        q.data.copy_(operand.detach())


def _check_blocks(name, module, gated):
    for w in module._get_weight_tensors():
        out, inp = w.reshape(-1, w.size(-1)).shape
        rows = out // 2 if gated else out
        assert inp % MX_BLOCK == 0 and rows % MX_BLOCK == 0, (
            f"{name}: local weight {tuple(w.shape)} does not start every shard on a {MX_BLOCK}-wide block edge; "
            "fake quantization needs block-aligned tensor / expert parallel shards"
        )


# Row-parallel collectives of ``_RowParallelFP32`` (module level, so tests can stand in for the TP group).
def _reduce_scatter(x: torch.Tensor, group) -> torch.Tensor:
    world = torch.distributed.get_world_size(group)
    out = x.new_empty((x.size(0) // world, *x.shape[1:]))
    torch.distributed.reduce_scatter_tensor(out, x.contiguous(), group=group)
    return out


def _all_reduce(x: torch.Tensor, group) -> torch.Tensor:
    torch.distributed.all_reduce(x, group=group)
    return x


def _all_gather(x: torch.Tensor, group) -> torch.Tensor:
    world = torch.distributed.get_world_size(group)
    out = x.new_empty((x.size(0) * world, *x.shape[1:]))
    torch.distributed.all_gather_into_tensor(out, x.contiguous(), group=group)
    return out


class _RowParallelFP32(torch.autograd.Function):
    """A row-parallel linear (``x [S, ..., K / TP]`` by this rank's ``weight [N, K / TP]``) as the engine reduces it:
    the partial product in FP32, summed over the TP group in FP32 (reduce-scattered along dim 0 under sequence
    parallelism, else all-reduced), rounded once to ``x``'s dtype. The backward is TE's: all-gather of ``dy`` under
    sequence parallelism, ``dx = dy W``, ``dW = dy^T x`` accumulated into ``weight.main_grad`` in FP32 under
    gradient-accumulation fusion (TE's dummy-gradient protocol for megatron-core's DDP), else returned.

    ``reduce`` False: the FP32 partial product alone, for a linear whose TP reduction runs elsewhere (megatron-core's
    overlapped shared expert reduces it in ``post_forward_comm``, ``_ReduceFP32``); its ``dy`` is then the FP32 copy
    of ``_ReduceFP32``'s gradient, BF16 values."""

    @staticmethod
    def forward(ctx, x, weight, group, sequence_parallel, fuse_wgrad, overwrite_main_grad, reduce=True):
        part = _mm_fp32(x.reshape(-1, x.size(-1)), weight.t()).view(*x.shape[:-1], weight.size(0))
        ctx.save_for_backward(x, weight)  # ``x`` itself: the input hook may swap in the wgrad operand afterwards
        ctx.weight_ref = weakref.ref(weight)
        ctx.group, ctx.sequence_parallel, ctx.reduce = group, sequence_parallel, reduce
        ctx.fuse_wgrad, ctx.overwrite_main_grad = fuse_wgrad, overwrite_main_grad
        if not reduce:
            return part
        return _reduce_fp32(part, group, sequence_parallel).to(x.dtype)

    @staticmethod
    def backward(ctx, dy):
        x, weight = ctx.saved_tensors
        if ctx.reduce and ctx.sequence_parallel:
            dy = _all_gather(dy, ctx.group)
        dy = dy.to(x.dtype)  # exact: ``_ReduceFP32`` hands back its BF16 gradient as FP32
        dy2, x2 = dy.reshape(-1, dy.size(-1)), x.reshape(-1, x.size(-1))
        dx = (dy2 @ weight).view_as(x) if ctx.needs_input_grad[0] else None
        if not ctx.needs_input_grad[1]:
            return dx, None, None, None, None, None, None
        handed = ctx.weight_ref()
        if ctx.fuse_wgrad and handed is not None and getattr(handed, "main_grad", None) is not None:
            main_grad = handed.main_grad
            if ctx.overwrite_main_grad:
                main_grad.copy_(_mm_fp32(dy2.t(), x2))
            elif main_grad.is_cuda:
                torch.ops.aten.addmm.dtype_out(main_grad, dy2.t(), x2, torch.float32, out=main_grad)
            else:
                main_grad.add_(_mm_fp32(dy2.t(), x2))
            if hasattr(handed, "grad_added_to_main_grad"):
                handed.grad_added_to_main_grad = True
                make = torch.zeros if getattr(handed, "zero_out_wgrad", False) else torch.empty
                return dx, make(handed.shape, dtype=handed.dtype, device=handed.device), None, None, None, None, None
            return dx, None, None, None, None, None, None
        return dx, dy2.t() @ x2, None, None, None, None, None


def _reduce_fp32(part: torch.Tensor, group, sequence_parallel: bool) -> torch.Tensor:
    return _reduce_scatter(part, group) if sequence_parallel else _all_reduce(part, group)


class _ReduceFP32(torch.autograd.Function):
    """The TP reduction of ``_RowParallelFP32(group=None)``'s FP32 partial sums, as ``_RowParallelFP32`` does it:
    reduce-scattered along dim 0 under sequence parallelism, else all-reduced, in FP32, rounded once to ``dtype``.
    Backward: the all-gather of the ``dtype`` gradient under sequence parallelism (identity otherwise), returned as
    FP32 for the partial (exact)."""

    @staticmethod
    def forward(ctx, part, group, sequence_parallel, dtype):
        assert part.dtype == torch.float32, part.dtype
        ctx.group, ctx.sequence_parallel = group, sequence_parallel
        return _reduce_fp32(part, group, sequence_parallel).to(dtype)

    @staticmethod
    def backward(ctx, dy):
        if ctx.sequence_parallel:
            dy = _all_gather(dy, ctx.group)
        return dy.float(), None, None, None


def _row_parallel_fp32_forward(module, reduce=True):
    """``forward`` of a megatron-core TE row-parallel linear at TP > 1: ``_RowParallelFP32`` with fake quant on (the
    input already quantized by its pre-hook, the decoded weight from ``_get_weight_tensors``), TE's otherwise.
    ``reduce`` False: the linear of megatron-core's overlapped shared expert (``moe_shared_expert_overlap``: no TE
    parallel mode, the TP reduction in ``post_forward_comm``, ``_overlapped_post_forward_comm``); it returns the FP32
    partial product."""
    from megatron.core.extensions.transformer_engine import _resolve_is_first_microbatch

    te_forward = module.forward
    mode = "row" if reduce else None
    assert module.parallel_mode == mode and module.tp_size > 1, (module.parallel_mode, module.tp_size)
    assert not module.use_bias and not getattr(module, "ub_overlap_rs_fprop", False), "FP32 TP reduce: no bias / UB"
    assert getattr(module, "symmetric_ar_type", None) is None, "FP32 TP reduce replaces TE's all-reduce"

    def forward(x):
        if not ENABLED:
            return te_forward(x)
        first = _resolve_is_first_microbatch(module)
        (weight,) = module._get_weight_tensors()
        out = _RowParallelFP32.apply(x, weight, module.tp_group, module.sequence_parallel,
                                     module.fuse_wgrad_accumulation, first is True, reduce)
        if not reduce:
            module._dsv41_fq_out_dtype = x.dtype
        module.is_first_microbatch = False
        return out if module.te_return_bias else (out, None)

    return forward


def _overlapped_post_forward_comm(shared):
    """``post_forward_comm`` of megatron-core's ``SharedExpertMLP`` under ``moe_shared_expert_overlap`` with fake
    quant on: FC2's FP32 partial sums reduced in FP32 and rounded once (``_ReduceFP32``) where megatron-core
    reduce-scatters (sequence parallel) or all-reduces FC2's BF16 output; the same stream, state machine and backward
    ordering. Megatron-core's otherwise."""
    from megatron.core.transformer.moe import shared_experts

    assert isinstance(shared, shared_experts.SharedExpertMLP), type(shared)
    assert shared.config.moe_shared_expert_overlap and shared.linear_fc2.parallel_mode is None
    original = shared.post_forward_comm

    @shared_experts.overlap_state_check(
        shared_experts.SharedExpertState.FC2_FORWARD_DONE, shared_experts.SharedExpertState.POST_FORWARD_COMM_DONE
    )
    def fp32(self):
        with torch.cuda.stream(self.stream):
            self.cached_output = _ReduceFP32.apply(self.cached_fc2_output, self.tp_group,
                                                   self.config.sequence_parallel, self.linear_fc2._dsv41_fq_out_dtype)
            self.cached_fc2_output = None
            shared_experts.set_tensor_grad_fn_sequence_sr(self.cached_output, torch.iinfo(torch.int).max)

    def post_forward_comm():
        return fp32(shared) if ENABLED else original()

    return post_forward_comm


# ----------------------------------------------------------------------------------------------------------------
# The engine's precision between its quantization points (``docs/v41-native-precision.md`` rows 2-5, 12-16, 22b,
# 28-33, 41): FP32 where the engine keeps FP32, one BF16 rounding where it rounds once. Each replaces a BF16 value of
# the native forward by the engine's (straight-through) or runs the step in FP32; the backward is the native one.
# ----------------------------------------------------------------------------------------------------------------


def tf32_rne(x: torch.Tensor) -> torch.Tensor:
    """FP32 ``x`` rounded to TF32 (10 explicit mantissa bits), round-to-nearest-even, as FP32."""
    assert x.dtype == torch.float32
    bits = x.view(torch.int32)
    bits = (bits + 0xFFF + ((bits >> 13) & 1)) & ~0x1FFF
    return bits.view(torch.float32)


def mhc_mappings(module, x: torch.Tensor):
    """The engine's mHC coefficients (rows 2-3), FP32 and not rounded: ``fn`` rounded RN-even to TF32 (the MMA's
    operand read; BF16 ``x`` is exact in TF32), FP32 mixes, ``rsqrt(mean(x^2) + rms_norm_eps)`` over the flattened
    streams (megatron-core's ``1 / (rms + 1e-6)`` is not the reference's), FP32 sigmoid / Sinkhorn. megatron-core
    casts the three to BF16 before applying them; ``_mhc_apply`` keeps them FP32. The projection is computed here on
    both of megatron-core's paths (its fused kernel takes the same eps); the module's sigmoid and Sinkhorn ops run."""
    s, b, _ = x.shape
    x32 = x.reshape(s * b, -1).float()
    fn = module.mapping_proj.weight
    with torch.no_grad():
        fn_tf32 = tf32_rne(fn.detach())
    fn = straight_through(fn, fn_tf32)
    proj = torch.matmul(x32, fn.t())
    r = torch.rsqrt(x32.square().mean(dim=-1, keepdim=True) + module.config.layernorm_epsilon)
    h_pre, h_post, h_res = module._compute_h(proj.view(s, b, -1), r.view(s, b, 1))
    h_res = module._sinkhorn_op(h_res.view(s, b, module.n, module.n), module.sinkhorn_iterations, module.sinkhorn_eps)
    return h_pre, h_post, h_res


@torch.compile
def _mhc_collapse(x: torch.Tensor, h_pre: torch.Tensor) -> torch.Tensor:
    """Row 4: ``bf16(sum_j pre_j * x_j)`` in FP32 over the streams ``x [s, b, n, C]``."""
    return (x.float() * h_pre.unsqueeze(-1)).sum(dim=2).to(x.dtype)


@torch.compile
def _mhc_post(h_res, residual, h_post, x, bias):
    """Row 5: ``bf16(post_i * out + sum_j comb[j, i] * x_j)`` in FP32 (``residual [s, b, n, C]``, ``x [s, b, C]``)."""
    y = h_post.unsqueeze(-1) * x.unsqueeze(2).float()
    if bias is not None:
        y = y + h_post.unsqueeze(-1) * bias.float()
    y = y + (h_res.unsqueeze(-1) * residual.unsqueeze(3).float()).sum(dim=2)
    return y.to(x.dtype)


def _mhc_apply(module):
    """FP32 collapse and residual update of one ``HyperConnectionModule`` (its coefficients: ``mhc_mappings``)."""
    aggregate_op, post_op = module._h_aggregate_op, module._h_post_bda_op

    def aggregate(x, h_pre):
        return _mhc_collapse(x, h_pre) if ENABLED else aggregate_op(x, h_pre)

    def post(h_res, residual, h_post, x, bias):
        return _mhc_post(h_res, residual, h_post, x, bias) if ENABLED else post_op(h_res, residual, h_post, x, bias)

    module._h_aggregate_op = aggregate
    module._h_post_bda_op = post


def _fp32_rope_tables(rope):
    """The engine rotates in FP32 with FP32 cos / sin (rows 12, 16, 18-19, 22b) and rounds the result once; the fused
    MLA RoPE kernel does exactly that when handed FP32 tables (megatron-core hands it the activation dtype's)."""
    get = rope.get_cached_cos_sin

    @functools.wraps(get)
    def wrapped(seq_len, *args, **kwargs):
        if ENABLED:
            if len(args) >= 2:
                args = (args[0], torch.float32, *args[2:])
            else:
                kwargs["dtype"] = torch.float32
        return get(seq_len, *args, **kwargs)

    rope.get_cached_cos_sin = wrapped


def _mm_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a @ b`` of BF16 operands accumulated and returned in FP32 (cuBLAS ``CUBLAS_COMPUTE_32F``, no BF16 rounding).
    CPU (tests): the same products in FP32."""
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return a.float() @ b.float()


def _grouped_mm_fp32(x: torch.Tensor, w: torch.Tensor, counts: list) -> torch.Tensor:
    """Per expert ``e``: its ``counts[e]`` rows of ``x [T, K]`` times ``w[e]^T`` (``w [E, N, K]``), FP32 out: TE's
    grouped GEMM (the routed experts' own, ``TN``) writing an FP32 output (torch's ``grouped_mm`` requires the input
    dtype). CPU (tests): per-expert FP32 products."""
    if not x.is_cuda:
        return torch.cat([_mm_fp32(r, we.t()) for r, we in zip(x.split(counts), w)])
    from transformer_engine.pytorch.cpp_extensions import general_grouped_gemm

    out = torch.empty(x.size(0), w.size(1), dtype=torch.float32, device=x.device)
    general_grouped_gemm(list(w.unbind(0)), list(x.split(counts)), [out], [None] * len(counts), torch.float32,
                         single_output=True, m_splits=counts)
    return out


def _compressor_forward(compressor):
    """Rows 13-15: the ``[wkv | wgate]`` GEMM's FP32 result is not rounded; the pool (ratio > 1) and the RMSNorm run
    on it in FP32 and round the latent to BF16 once (the native compressor rounds each GEMM to BF16 first)."""
    forward = compressor.forward

    @functools.wraps(forward)
    def wrapped(x, *args):
        latent = forward(x, *args)
        if not ENABLED or latent is None:
            return latent
        with torch.no_grad():
            value = _compressor_latent(compressor, x.detach(), *args)
        return straight_through(latent, value)

    return wrapped


def _compressor_latent(compressor, x, packed=None):
    """``CSA2Compressor.forward`` in FP32 to its BF16 latent; ``packed``: a packed stream's per-document groups."""
    sq, b, hidden = x.shape
    rows = x.reshape(-1, hidden)
    kv = _mm_fp32(rows, compressor.linear_wkv.weight.t()).view(sq, b, -1)
    ratio = compressor.compress_ratio
    if ratio > 1:
        score = _mm_fp32(rows, compressor.linear_wgate.weight.t()).view(sq, b, -1)
        n_c = sq // ratio if packed is None else packed.count
        if packed is not None and packed.rows is not None:
            kv, score = kv.index_select(0, packed.rows), score.index_select(0, packed.rows)
        kv = kv[: n_c * ratio].view(n_c, ratio, b, -1)
        score = score[: n_c * ratio].view(n_c, ratio, b, -1)
        kv = (kv * torch.softmax(score, dim=1)).sum(dim=1)
    norm = compressor.norm
    assert not getattr(norm, "zero_centered_gamma", False)
    y = kv * torch.rsqrt(kv.square().mean(dim=-1, keepdim=True) + norm.eps) * norm.weight.float()
    return y.to(x.dtype)


def _routed_fc2_input(experts, hidden, tokens_per_expert):
    """Rows 27-30: FC1 of ``q_fi(x)`` with the decoded weights, kept in FP32; the clamped SwiGLU in FP32, unweighted;
    ``q_fi`` of the FP32 result. The native experts round FC1 and the SwiGLU to BF16 before the quantizer. Returns
    ``(FC2 input, FC2 weight-gradient operand)``."""
    config = experts.config
    assert config.gated_linear_unit and config.activation_func is torch.nn.functional.silu
    assert not getattr(config, "glu_linear_offset", 0.0), "glu_linear_offset"
    assert getattr(config, "activation_func_tanh_clamp_scale", None) is None
    w13 = _decoded_group(experts.linear_fc1)  # [E, 2I, H]
    xq = mxfp8_fi(hidden).to(hidden.dtype)
    counts = [int(c) for c in torch.as_tensor(tokens_per_expert).reshape(-1).tolist()]
    assert len(counts) == w13.size(0) and sum(counts) == hidden.size(0), (len(counts), tuple(w13.shape))
    proj = _grouped_mm_fp32(xq, w13, counts)
    if config.moe_mlp_glu_interleave_size is not None:
        proj = experts._remove_glu_interleaving(proj, config.moe_mlp_glu_interleave_size)
    gate, up = torch.chunk(proj, 2, dim=-1)
    limit = config.activation_func_clamp_value
    if limit is not None:
        gate = gate.clamp(max=limit)
        up = up.clamp(min=-limit, max=limit)
    h = torch.nn.functional.silu(gate) * up
    # FC2's input, and its weight gradient's operand: the pre-quantization h in BF16 (IsoExec's ``dW2 = dE^T h``).
    return mxfp8_fi(h).to(hidden.dtype), h.to(hidden.dtype)


def _routed_experts_forward(experts):
    """The engine's FC2 input is ``q_fi`` of the FP32, unweighted SwiGLU (``_routed_fc2_input``), and the routing
    weight enters after FC2, in the finalize (``_combine_with_probs``): run the experts with unit probabilities, FC2
    on the engine's input, and return the unweighted BF16 FC2 rows."""
    forward = experts.forward

    @functools.wraps(forward)
    def wrapped(hidden, tokens_per_expert, permuted_probs, *args, **kwargs):
        if not ENABLED:
            return forward(hidden, tokens_per_expert, permuted_probs, *args, **kwargs)
        with torch.no_grad():
            experts.linear_fc2._dsv41_fq_input = _routed_fc2_input(experts, hidden.detach(), tokens_per_expert)
        try:
            output, bias = forward(hidden, tokens_per_expert, torch.ones_like(permuted_probs), *args, **kwargs)
        finally:
            experts.linear_fc2.__dict__.pop("_dsv41_fq_input", None)
        assert bias is None and output.size(0) == permuted_probs.size(0)
        return output, bias

    return wrapped


def _combine_with_probs(dispatcher):
    """Row 33: the finalize sums ``w_k * row_k`` over a token's routes in FP32 and rounds once. The dispatcher's
    unpermute does exactly that given the routing probabilities (TE's ``moe_unpermute`` with merging probs; the
    unfused one promotes to FP32), so hand them to it; the experts return unweighted rows."""
    from megatron.core.transformer.moe import token_dispatcher

    combine = dispatcher.combine_postprocess

    @functools.wraps(combine)
    def wrapped(hidden_states):
        if not ENABLED:
            return combine(hidden_states)
        probs = dispatcher.probs
        assert probs.dtype == torch.float32, f"routing probabilities in {probs.dtype}; {RECIPE} needs FP32"
        unpermute = token_dispatcher.unpermute
        token_dispatcher.unpermute = functools.partial(unpermute, probs=probs)
        try:
            return combine(hidden_states)
        finally:
            token_dispatcher.unpermute = unpermute

    dispatcher.combine_postprocess = wrapped


def _attention_forward(attention, layer=None):
    forward = attention.forward

    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        if not ENABLED:
            return forward(*args, **kwargs)
        with _wo_a_fake_quant(layer):
            return forward(*args, **kwargs)

    return wrapped


def install(model) -> None:
    """Install every quantization point on a V4.1 ``HybridModel``. Idempotent."""
    if getattr(model, "_dsv41_fake_quant", False):
        return
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding
    from megatron.core.transformer.hyper_connection import HyperConnectionModule
    from megatron.core.transformer.moe.experts import TEGroupedMLP
    from megatron.core.transformer.moe.moe_layer import MoELayer
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    from skyrl.backends.skyrl_train.patches.megatron.deepseek_v41.attention import (
        CSA2Compressor,
        DSv41HybridSelfAttention,
    )

    config = model.config
    # Gradient-accumulation fusion is supported (``decoded_weight``); a deferred weight-gradient GEMM is not.
    assert not getattr(config, "delay_wgrad_compute", False), f"{RECIPE} fake quant needs delay_wgrad_compute=False"
    assert not getattr(config, "moe_apply_probs_on_input", False), f"{RECIPE} applies the routing weight after FC2"
    assert config.apply_rope_fusion, f"{RECIPE} fake quant rotates with the fused MLA RoPE kernel (FP32 tables)"
    glu_interleave = getattr(config, "moe_mlp_glu_interleave_size", None)
    assert glu_interleave is None or glu_interleave % MX_BLOCK == 0, "gate / up interleave splits a 32 x 32 block"
    counts = {}

    def count(key):
        counts[key] = counts.get(key, 0) + 1

    ropes = set()
    for name, module in model.named_modules():
        if isinstance(module, RotaryEmbedding) and id(module) not in ropes:
            ropes.add(id(module))
            _fp32_rope_tables(module)
            count("rope")
        if isinstance(module, HyperConnectionModule):
            _mhc_apply(module)
            count("mhc")
        if isinstance(module, CSA2Compressor):
            module.forward = _compressor_forward(module)
            count("compressor")
        if isinstance(module, MoELayer):
            assert isinstance(module.token_dispatcher, MoEAlltoAllTokenDispatcher), type(module.token_dispatcher)
            _combine_with_probs(module.token_dispatcher)
        if isinstance(module, DSv41HybridSelfAttention):
            module.forward = _attention_forward(module, _layer_of(name)[1])
            count("wo_a")
            continue
        if isinstance(module, TEGroupedMLP):
            assert not module._with_fused_impl, "the TE op-fuser MoE path bypasses the FC2 input quantizer"
            module.forward = _routed_experts_forward(module)
        point = next((p for suffix, p in _LINEARS.items() if name.endswith("." + suffix)), None)
        if point is None:
            continue
        hf_suffix, rule, gated = point
        _, layer_id = _layer_of(name)
        _check_blocks(name, module, gated)
        original = module._get_weight_tensors
        module._dsv41_fq_weights = original
        module._dsv41_fq_hf_param = f"layers.{layer_id}.{hf_suffix}"
        module._get_weight_tensors = functools.partial(_fake_quant_weights, module, original, module._dsv41_fq_hf_param)
        # wo_b's weight gradient multiplies its quantized input, as IsoExec's (wo_a's output is never BF16 there).
        module.register_forward_pre_hook(_input_pre_hook(rule, wgrad_on_input=hf_suffix != "attn.wo_b.weight"))
        module.register_forward_hook(_input_post_hook)
        module.register_forward_hook(_refill_post_hook)
        if hf_suffix in _ROW_PARALLEL and module.tp_size > 1:
            if module.parallel_mode is None:  # megatron-core's overlapped shared expert: FC2 reduced afterwards
                shared = model.get_submodule(name.rsplit(".", 1)[0])
                module.forward = _row_parallel_fp32_forward(module, reduce=False)
                shared.post_forward_comm = _overlapped_post_forward_comm(shared)
                count("fp32_tp_reduce_overlapped")
            else:
                module.forward = _row_parallel_fp32_forward(module)
                count("fp32_tp_reduce")
        count(hf_suffix)
    assert counts.get("wo_a"), "no DeepSeek-V4.1 attention found to fake-quantize"
    model._dsv41_fake_quant = True
    logger.info(f"DeepSeek-V4.1 fake quant ({RECIPE}): {sorted(counts.items())}")


def run_forward(model, forward):
    """Run ``forward()`` (one ``HybridModel.forward``) with fake quantization: install once; every weight is decoded
    afresh, one layer at a time (``_Decode``). After a forward without autograd the last layer's decodes are released
    (no backward will read them)."""
    install(model)
    _CACHE.forward += 1
    try:
        return forward()
    finally:
        if not torch.is_grad_enabled():
            _CACHE.release_all()
