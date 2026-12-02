# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Rebind DSV4.1 runtime state after core IPC replaces registered tensors."""
from __future__ import annotations

_ROUTER_GATE_FIELDS = (
    ("e_score_correction_bias", "e_score_correction_bias"),
    ("_hash_indices_table", "tid2eid"),
    ("bias_vl", "bias_vl"),
)
_SCRATCH_FIELDS = ("topk_indices_buffer", "candidate_block_buffer", "_mtp_hidden_buffer")


def capture_router_bindings(model):
    from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
        FusedTopKBiasRouter,
    )
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MoE

    bindings = []
    for moe in model.modules():
        if not isinstance(moe, DeepseekV4MoE):
            continue
        router = getattr(moe.experts, "router", None)
        if not isinstance(router, FusedTopKBiasRouter):
            continue
        for field, source in _ROUTER_GATE_FIELDS:
            original = getattr(moe.gate, source)
            if getattr(router, field) is not original:
                raise RuntimeError(f"Unexpected DSV4.1 IPC router binding for {field}")
            if original is not None:
                bindings.append((router, field, moe.gate, source))
        experts = moe.experts.routed_experts
        if experts.hash_indices_table is not moe.gate.tid2eid:
            raise RuntimeError("Unexpected DSV4.1 IPC routed-expert hash binding")
        if moe.gate.tid2eid is not None:
            bindings.append((experts, "hash_indices_table", moe.gate, "tid2eid"))
    return bindings


def restore_router_bindings(bindings):
    for owner, field, gate, source in bindings:
        param = getattr(gate, source)
        if not param.is_cuda:
            raise RuntimeError(f"DSV4.1 IPC did not restore gate parameter {source}")
        # These are plain references, including RoutedExperts.hash_indices_table.
        object.__setattr__(owner, field, param)


def restore_scratch(model, root, device_index):
    import torch

    device = torch.device("cuda", device_index)
    replacements = {}
    for field in _SCRATCH_FIELDS:
        scratch = getattr(root, field)
        if scratch is not None and scratch.is_meta:
            replacements[id(scratch)] = (scratch, torch.empty_like(scratch, device=device))
    if not replacements:
        return
    # Attention and indexer layers must retain the same shared scratch object.
    # Replace only exact aliases of the three audited transient allocations.
    for module in model.modules():
        for field, value in tuple(vars(module).items()):
            if replacement := replacements.get(id(value)):
                object.__setattr__(module, field, replacement[1])
