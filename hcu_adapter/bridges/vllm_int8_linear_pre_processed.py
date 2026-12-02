# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Enable the vLLM weight-cache IPC path for the stock INT8 scaled-MM kernel.

``vllm preload`` + ``--load-format ipc_cache`` reuses a resident daemon's
post-quantized weights through CUDA IPC. The daemon runs
``process_weights_after_loading`` once and exports the runtime-format tensors;
the engine then re-runs the same hook under ``weights_already_processed`` and
must not transform them again.

``TritonInt8ScaledMMLinearKernel.process_weights_after_loading`` transposes the
weight (``w_q.t()``), folds fused per-tensor scales into channelwise ones and
collapses static input scales. None of that is idempotent, so the engine side
must skip all of it. This bridge declares the support and installs that skip;
the normal (non-pre-processed) path delegates to the original unchanged.

The gate lives on the quant method (``check_ipc_quant_support`` walks
``module.quant_method``), while the transform lives on the kernel reached
through ``layer.scheme``. ``CompressedTensorsLinearMethod`` only forwards to
its scheme, so both are patched: the method declares support, the kernel skips
the transform.
"""
from __future__ import annotations

import logging

LOG = logging.getLogger("hcu.adapter")

_METHOD_MARKER = "_hcu_int8_linear_pre_processed"
_KERNEL_MARKER = "_hcu_int8_kernel_pre_processed"


def install() -> None:
    """Patch the stock CT INT8 linear method and kernel for the IPC path.

    Runs once per process, before the model is loaded, so both the weight
    cache daemon and the engine see the declared support. A missing class or
    hook is an ABI change and fails loudly rather than silently skipping.
    """
    from vllm.model_executor.kernels.linear.scaled_mm.triton import (
        TritonInt8ScaledMMLinearKernel,
    )
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (  # noqa: E501
        CompressedTensorsLinearMethod,
    )
    from vllm.model_executor.utils import is_weights_pre_processed

    if not getattr(CompressedTensorsLinearMethod, _METHOD_MARKER, False):
        CompressedTensorsLinearMethod.supports_pre_processed_weights = True
        setattr(CompressedTensorsLinearMethod, _METHOD_MARKER, True)
        LOG.info(
            "HCU adapter: stock CT linear method declared pre-processed-weight "
            "support for the vLLM weight-cache IPC path"
        )

    if getattr(TritonInt8ScaledMMLinearKernel, _KERNEL_MARKER, False):
        return

    original = TritonInt8ScaledMMLinearKernel.process_weights_after_loading
    if not callable(original):
        raise RuntimeError(
            "INT8 scaled-MM kernel process_weights_after_loading ABI changed"
        )

    def process_weights_after_loading(self, layer):
        if is_weights_pre_processed():
            # The daemon already transposed the weight and folded the scales,
            # and exported exactly those tensors. Re-running the transform
            # would transpose already-transposed storage.
            return
        return original(self, layer)

    TritonInt8ScaledMMLinearKernel.process_weights_after_loading = (
        process_weights_after_loading
    )
    setattr(TritonInt8ScaledMMLinearKernel, _KERNEL_MARKER, True)
    LOG.info(
        "HCU adapter: INT8 scaled-MM kernel skips weight transforms under the "
        "vLLM weight-cache IPC path"
    )
