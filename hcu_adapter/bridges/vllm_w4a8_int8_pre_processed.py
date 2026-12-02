# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Enable the vLLM weight-cache IPC path for the stock CT W4A8 Int8 MoE method.

``vllm preload`` + ``--load-format ipc_cache`` reuses a resident daemon's
post-quantized weights through CUDA IPC: the daemon packs the weights once and
the engine maps them zero-copy instead of re-reading and re-converting them.
The engine re-runs ``process_weights_after_loading`` under
``weights_already_processed``, and the quantization gate
(``check_ipc_quant_support``) refuses any method that does not declare
``supports_pre_processed_weights``.

The stock ``CompressedTensorsW4A8Int8MoEMethod`` only implements the normal
load path: it packs ``w13_weight``/``w2_weight`` into the KleidiAI layout and
replaces the layer parameters. Under the weight cache the daemon already did
that packing and exported the packed tensors, so the engine must skip the
transform and rebuild only the Python-side MoE kernel state. This bridge
declares the support and installs that skip; the normal (non-pre-processed)
path is delegated to the original method unchanged.
"""
from __future__ import annotations

import logging

LOG = logging.getLogger("hcu.adapter")

_MARKER = "_hcu_w4a8_int8_pre_processed"


def install() -> None:
    """Patch the stock CT W4A8 Int8 MoE method for the weight-cache IPC path.

    Runs once per process, before the model is loaded, so both the weight
    cache daemon and the engine see the declared support. A missing class or
    method is an ABI change and fails loudly rather than silently skipping.
    """
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8_int8 import (  # noqa: E501
        CompressedTensorsW4A8Int8MoEMethod,
    )
    from vllm.model_executor.layers.fused_moe.oracle.w4a8_int8 import (
        make_w4a8_int8_moe_kernel,
    )
    from vllm.model_executor.utils import is_weights_pre_processed

    if getattr(CompressedTensorsW4A8Int8MoEMethod, _MARKER, False):
        return

    original = CompressedTensorsW4A8Int8MoEMethod.process_weights_after_loading
    if not callable(original):
        raise RuntimeError(
            "CT W4A8 Int8 MoE process_weights_after_loading ABI changed"
        )

    def process_weights_after_loading(self, layer):
        if is_weights_pre_processed():
            # The weight-cache daemon already packed the weights and exported
            # them; skip the transform and rebuild only the Python-side kernel.
            quant_config = self.get_fused_moe_quant_config(layer)
            assert quant_config is not None
            assert self.experts_cls is not None
            self.moe_kernel = make_w4a8_int8_moe_kernel(
                moe_quant_config=quant_config,
                moe_config=self.moe,
                experts_cls=self.experts_cls,
                routing_tables=layer._expert_routing_tables(),
            )
            return
        return original(self, layer)

    CompressedTensorsW4A8Int8MoEMethod.process_weights_after_loading = (
        process_weights_after_loading
    )
    CompressedTensorsW4A8Int8MoEMethod.supports_pre_processed_weights = True
    setattr(CompressedTensorsW4A8Int8MoEMethod, _MARKER, True)
    LOG.info(
        "HCU adapter: CT W4A8 Int8 MoE declared pre-processed-weight support "
        "for the vLLM weight-cache IPC path"
    )
