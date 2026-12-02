# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Defer Engram staging allocations until IPC supplies a real device."""
from __future__ import annotations

import inspect
from functools import wraps

_MARKER = "_hcu_engram_deferred_staging"


def install() -> None:
    import torch
    from vllm.models.deepseek_v41.common.engram import Engram

    original = Engram._init_staging
    if getattr(original, _MARKER, False):
        return
    if tuple(inspect.signature(original).parameters) != ("self", "max_tokens", "head_dim"):
        raise RuntimeError("Unexpected DSV4.1 Engram._init_staging signature")

    @wraps(original)
    def init_staging(self, max_tokens, head_dim):
        if torch.get_default_device().type == "meta":
            setattr(self, _MARKER, (max_tokens, head_dim))
            return
        original(self, max_tokens, head_dim)

    setattr(init_staging, _MARKER, True)
    Engram._init_staging = init_staging


def materialize(model, device_index: int) -> None:
    import torch

    with torch.device("cuda", device_index):
        for module in model.modules():
            config = getattr(module, _MARKER, None)
            if config is not None:
                module._init_staging(*config)
                delattr(module, _MARKER)
