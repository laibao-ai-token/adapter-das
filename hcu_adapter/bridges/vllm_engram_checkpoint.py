# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Reload CPU-offloaded DSV4.1 Engram shards from the local checkpoint.

The daemon exports rank-local descriptors instead of large CPU tensors. The
engine allocates storage with the normal Engram allocator and uses the normal
weight loader. A digest of the daemon's loaded bytes guards the checkpoint
mapping, including shape, rank slice and byte encoding of E8M0 scales.
"""
from __future__ import annotations

import gc
import hashlib
import inspect
import json
import re
from dataclasses import dataclass
from functools import wraps
from pathlib import Path

_MARKER = "_hcu_engram_checkpoint"
_DESCRIPTOR = "_hcu_engram_shard"
_MODULE = re.compile(r"(?:^|\.)layers\.(\d+)\.engram\.embed_tokens$")
_FIELDS = {"weight": "weight", "weight_scale_inv": "scale"}
_ARCH = "DeepseekV41ForCausalLM"


@dataclass(frozen=True)
class EngramShard:
    file: str
    key: str
    row_start: int
    shape: tuple[int, ...]
    digest: str


def _digest(tensor):
    import torch

    return hashlib.sha256(tensor.detach().view(torch.uint8).numpy()).hexdigest()


def _stats():
    import torch

    stats = torch.cuda.host_memory_stats()
    with open("/proc/self/status") as status:
        rss = next(int(line.split()[1]) * 1024 for line in status
                   if line.startswith("VmRSS:"))
    return (stats["active_bytes.current"], stats["allocated_bytes.current"], rss)


def _modules(model):
    from vllm.models.deepseek_v41.common.engram import ParallelEngramEmbedding

    for name, module in model.named_modules():
        if type(module) is ParallelEngramEmbedding and module.cpu_offload:
            match = _MODULE.search(name)
            if match is None or module.dp_shared_memory or module.peer_rows:
                raise RuntimeError(f"Unsupported IPC Engram layout: {name}")
            yield name, module, int(match[1])


def _checkpoint_key(layer, field):
    return f"layers.{layer}.engram.embed.{_FIELDS[field]}"


def _prepare_export(model, checkpoint):
    import torch
    from safetensors import safe_open

    modules = list(_modules(model))
    if not modules:
        return 0, 0
    root = Path(checkpoint).resolve(strict=True)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    plans = []
    total_bytes = 0
    for name, module, layer in modules:
        for field in _FIELDS:
            param = module.get_parameter(field)
            key = _checkpoint_key(layer, field)
            if param.device.type != "cpu" or not param.is_contiguous():
                raise RuntimeError(f"Expected contiguous CPU Engram parameter: {name}.{field}")
            path = (root / index[key]).resolve(strict=True)
            with safe_open(path, framework="pt", device="cpu") as shard:
                source = shard.get_slice(key)
                rows, width = source.get_shape()
                expected_dtype = "F8_E4M3" if field == "weight" else "F8_E8M0"
                if source.get_dtype() != expected_dtype:
                    raise RuntimeError(f"Unsupported checkpoint dtype for {key}")
            start = param.engram_vocab_start
            if start < 0 or start + param.shape[0] > rows or param.shape[1] != width:
                raise RuntimeError(f"Invalid checkpoint slice for {key}: {start}, {param.shape}")
            spec = EngramShard(str(path), key, start, tuple(param.shape), _digest(param))
            placeholder = torch.nn.Parameter(
                torch.empty_like(param, device="meta"), requires_grad=False
            )
            setattr(placeholder, _DESCRIPTOR, spec)
            plans.append((module, field, placeholder))
            total_bytes += param.nbytes
    # Preflight every entry before dropping any weights. _packed retains the
    # HIP-host-registered mapping even after both parameter views are gone.
    del param
    for module, field, placeholder in plans:
        module.register_parameter(field, placeholder)
    for _, module, _ in modules:
        module._views = module._view_src = module._packed = None
    return len(plans), total_bytes


def _restore_pair(module, specs):
    import torch
    from safetensors import safe_open

    params = {}
    for field, dst in zip(_FIELDS, module._allocate_weights(), strict=True):
        spec = specs[field]
        meta = module.get_parameter(field)
        if (spec.shape != tuple(meta.shape) or spec.shape != tuple(dst.shape)
                or spec.row_start != meta.engram_vocab_start or dst.dtype != meta.dtype
                or dst.device.type != "cpu" or not dst.is_pinned()):
            raise RuntimeError(f"IPC Engram geometry/pinning mismatch for {spec.key}")
        param = torch.nn.Parameter(dst, requires_grad=False)
        param.engram_vocab_start = meta.engram_vocab_start
        param.weight_loader = meta.weight_loader
        with safe_open(spec.file, framework="pt", device="cpu") as shard:
            # The CPU safetensors reader mmaps this tensor. The normal loader
            # narrows to this rank's rows before copying into pinned memory.
            param.weight_loader(param, shard.get_tensor(spec.key))
        if _digest(param) != spec.digest:
            raise RuntimeError(f"IPC Engram byte mismatch for {spec.key}")
        params[field] = param
    module.collapse_huge_pages()
    return params


def install_daemon(run_daemon):
    """Install on the exact class used by the real spawned daemon entrypoint."""
    daemon_cls = run_daemon.__globals__["WeightCacheDaemon"]
    original = daemon_cls.serve_forever
    if getattr(original, _MARKER, False):
        return
    if tuple(inspect.signature(original).parameters) != ("self", "ready_callback"):
        raise RuntimeError("Unexpected vLLM WeightCacheDaemon.serve_forever signature")
    logger = run_daemon.__globals__["logger"]

    @wraps(original)
    def serve_forever(self, ready_callback=None):
        if _ARCH in (self.model_config.hf_config.architectures or ()):
            import torch

            before = _stats()
            count, nbytes = _prepare_export(self.model, self.model_config.model)
            if count:
                gc.collect()
                torch.accelerator.empty_host_cache()
                logger.info(
                    "IPC Engram rank %d released %d tensors (%d bytes), "
                    "host active/allocated/RSS bytes %s -> %s",
                    self.global_rank, count, nbytes, before, _stats(),
                )
        return original(self, ready_callback=ready_callback)

    setattr(serve_forever, _MARKER, True)
    daemon_cls.serve_forever = serve_forever


def install():
    from vllm.model_executor.model_loader.weight_cache import ipc_loader, protocol

    tensor_entry = protocol.TensorEntry
    loader = ipc_loader.IpcModelLoader
    original_from_tensor = tensor_entry.from_tensor.__func__
    original_apply = loader._apply_entries
    original_load = loader.load_weights
    if getattr(original_apply, _MARKER, False):
        return
    if tuple(inspect.signature(original_apply).parameters) != (
        "self", "model", "state", "device_index"
    ):
        raise RuntimeError("Unexpected vLLM IpcModelLoader._apply_entries signature")

    @wraps(original_from_tensor)
    def from_tensor(cls, tensor, kind):
        spec = getattr(tensor, _DESCRIPTOR, None)
        if spec is None:
            return original_from_tensor(cls, tensor, kind)
        entry = cls(kind=kind)
        setattr(entry, _DESCRIPTOR, spec)
        return entry

    @wraps(original_apply)
    def apply_entries(self, model, state, device_index):
        specs = {name: getattr(entry, _DESCRIPTOR) for name, entry in state.entries.items()
                 if hasattr(entry, _DESCRIPTOR)}
        from vllm.models.deepseek_v41.amd.model import DeepseekV41LLMForCausalLM

        target_model = getattr(model, "language_model", model)
        if not isinstance(target_model, DeepseekV41LLMForCausalLM):
            if specs:
                raise RuntimeError("IPC Engram descriptor on an unsupported model")
            return original_apply(self, model, state, device_index)
        from hcu_adapter.bridges.vllm_dsv41_ipc_state import (
            capture_router_bindings,
            restore_router_bindings,
            restore_scratch,
        )
        from hcu_adapter.bridges.vllm_engram_meta_staging import materialize

        bindings = capture_router_bindings(model)
        modules = list(_modules(model))
        expected = {f"{name}.{field}" for name, _, _ in modules for field in _FIELDS}
        if specs.keys() != expected or (expected and self.mode != "zero_copy"):
            raise RuntimeError("IPC Engram requires zero_copy and all rank-local checkpoint descriptors")
        entries = state.entries.copy()
        nbytes = 0
        for name, module, layer in modules:
            pair = {field: specs[f"{name}.{field}"] for field in _FIELDS}
            if any(spec.key != _checkpoint_key(layer, field) for field, spec in pair.items()):
                raise RuntimeError(f"IPC Engram checkpoint key mismatch at {name}")
            for field, param in _restore_pair(module, pair).items():
                entries[f"{name}.{field}"] = tensor_entry(kind="param", cpu_tensor=param)
                nbytes += param.nbytes
        result = original_apply(self, model, state._replace(entries=entries), device_index)
        restore_router_bindings(bindings)
        restore_scratch(model, target_model.model, device_index)
        materialize(model, device_index)
        if specs:
            setattr(model, _MARKER, True)
            ipc_loader.logger.info(
                "IPC Engram verified %d tensors (%d bytes) against daemon SHA-256",
                len(specs), nbytes,
            )
        return result

    @wraps(original_load)
    def load_weights(self, model, model_config):
        if getattr(model, _MARKER, False):
            raise RuntimeError("In-place IPC reload for CPU-offloaded Engram is unsupported; restart the engine")
        return original_load(self, model, model_config)

    setattr(apply_entries, _MARKER, True)
    tensor_entry.from_tensor = classmethod(from_tensor)
    loader._apply_entries = apply_entries
    loader.load_weights = load_weights
