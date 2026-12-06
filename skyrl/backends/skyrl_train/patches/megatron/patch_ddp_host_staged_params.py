"""Build megatron-core's DDP parameter buffers without a second device copy of their parameters.

With ``use_distributed_optimizer`` each ``_ParamAndGradBuffer`` allocates its ``param_data`` and ``grad_data``
first and only then moves every parameter into ``param_data`` (``param.data = view; view.copy_(old)``). While
a buffer is built, its parameters therefore sit on the device twice. For DeepSeek-V4.1 at 3x8 TP4/EP24 the
expert buffer's parameters are 42-45 GiB per GPU, and the FP32 expert grad buffer (84-90 GiB) cannot be
allocated next to both copies, in either arm.

This patch moves each plain-tensor parameter of the buffer to host memory before upstream's ``__init__`` runs.
Upstream then allocates the buffers on the device and copies the same bytes from the host copy into
``param_data``, so the values, layout and dtype are upstream's. A parameter the buffer did not move into its
storage (no ``param_data``, or a quantized or grouped tensor, which this patch leaves on the device anyway)
goes back to the device unchanged. The host copies are transient: one buffer's parameters at a time.
"""

import functools

import torch
from loguru import logger

_APPLIED = False


def _stageable(param) -> bool:
    # Upstream's plain-tensor path: ``param.data = view`` then ``copy_(old)``. Quantized (TE float8/NVFP4) and
    # grouped tensors keep their wrappers and remap storage in place, so they stay where they are.
    return param.is_cuda and type(param.data) is torch.Tensor and param.data._base is None


def apply_ddp_host_staged_params_patch() -> None:
    global _APPLIED
    if _APPLIED:
        return
    from megatron.core.distributed import param_and_grad_buffer as pgb

    original = pgb._ParamAndGradBuffer.__init__

    @functools.wraps(original)
    def __init__(self, ddp_config, param_dtype, grad_dtype, params_with_names, *args, **kwargs):
        staged = []
        if ddp_config.use_distributed_optimizer:
            for param, _ in params_with_names:
                if _stageable(param):
                    staged.append((param, param.device))
            if staged:
                for param, _ in staged:
                    param.data = param.data.to("cpu")
                # The staged blocks go back to the driver, so param_data and grad_data can take their place.
                torch.cuda.empty_cache()
        try:
            original(self, ddp_config, param_dtype, grad_dtype, params_with_names, *args, **kwargs)
        finally:
            for param, device in staged:
                if not param.is_cuda:
                    param.data = param.data.to(device)
        if staged:
            nbytes = sum(p.numel() * p.element_size() for p, _ in staged)
            logger.info(f"DDP buffer built from host-staged parameters: {len(staged)} tensors, {nbytes / 2**30:.2f} GiB")

    pgb._ParamAndGradBuffer.__init__ = __init__
    _APPLIED = True
