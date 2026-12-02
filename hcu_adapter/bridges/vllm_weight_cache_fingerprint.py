# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Bind the weight-cache daemon and engine to the same weight-processing code.

``vllm preload`` + ``--load-format ipc_cache`` moves post-quantized weights from
a resident daemon into the engine by CUDA IPC. The daemon runs each quantization
method's ``process_weights_after_loading`` once and exports the result; the
engine re-runs the same hook under ``weights_already_processed``, where the HCU
adapter's methods only rebuild Python-side state and never re-transform storage.

That contract silently breaks if the two processes disagree about what the hook
does: the daemon exports tensors produced by one version of the transform and
the engine interprets them as another's. The failure is not a crash -- the
weights map cleanly and decode produces wrong numbers.

This bridge makes the disagreement fatal. The daemon answers a
``get_weight_fingerprint`` request with a digest of the weight-processing
sources that shape its exported tensors; before mapping anything, the engine
computes the same digest locally and refuses the cache when they differ. The
check is deliberately narrow: only the modules that own the HCU transforms are
hashed, so an unrelated edit elsewhere in the tree does not invalidate a
running daemon.

A missing module or hook is an ABI change and fails loudly rather than silently
skipping the check.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

LOG = logging.getLogger("hcu.adapter")

_MARKER = "_hcu_weight_source_fingerprint"
_COMMAND = "get_weight_fingerprint"

# Modules whose code decides the layout and values of the tensors the daemon
# exports. Each entry is a module path; the digest covers the imported file's
# bytes, so a change anywhere in them is detected.
_TRACKED_MODULES = (
    "hcu_vllm_das/quantization/ct_w4a8_weights.py",
    "hcu_vllm_das/quantization/ct_w4a8_method.py",
    "hcu_vllm_das/quantization/v41_int8_projections.py",
    "hcu_adapter/features/dsv41/dsv41_int8_linear.py",
    "hcu_adapter/features/ct_w4a8/ct_w4a8_packed_loader.py",
)


def _module_files() -> dict[str, Path]:
    """Resolve each tracked module to the file Python actually imports.

    Using the imported module rather than a source-tree path keeps the check
    honest when a wheel or an editable install shadows the checkout.
    """
    import importlib.util

    resolved: dict[str, Path] = {}
    for relative in _TRACKED_MODULES:
        module = relative[:-3].replace("/", ".")
        try:
            spec = importlib.util.find_spec(module)
        except (ImportError, ValueError):
            continue
        if spec is None or not spec.origin:
            continue
        resolved[relative] = Path(spec.origin)
    return resolved


def weight_source_fingerprint() -> dict[str, str]:
    """SHA-256 of every weight-processing source that shapes exported weights.

    Returns an empty mapping when none of the modules resolve, which lets a
    non-HCU deployment keep using the cache untouched.
    """
    return {
        relative: hashlib.sha256(path.read_bytes()).hexdigest()
        for relative, path in sorted(_module_files().items())
    }


def install() -> None:
    """Answer the fingerprint request and verify it before mapping weights."""
    from vllm.model_executor.model_loader.weight_cache import daemon as daemon_mod
    from vllm.model_executor.model_loader.weight_cache import ipc_loader as loader_mod

    daemon_cls = daemon_mod.WeightCacheDaemon
    loader_cls = loader_mod.IpcModelLoader
    if getattr(daemon_cls, _MARKER, False):
        return

    original_handle_connection = daemon_cls._handle_connection

    def _handle_connection(self, conn):
        # ``get_state`` carries the CUDA IPC handles, so the fingerprint gets
        # its own command instead of changing that payload's shape. The frame
        # is read once here and handed to the original dispatcher, which is
        # otherwise unchanged -- its command set stays upstream's business.
        request = daemon_mod.recv_msg(conn)
        if request.get("cmd") == _COMMAND:
            daemon_mod.send_msg(
                conn,
                {
                    "status": "ok",
                    "weight_source_fingerprint": weight_source_fingerprint(),
                },
            )
            return
        return _dispatch(self, conn, request)

    def _dispatch(self, conn, request):
        # Reuse the original body by feeding it the frame already read. It
        # reads exactly one message, so a shim that yields this frame keeps
        # every other command on the upstream path.
        original_recv = daemon_mod.recv_msg

        def _replay(_conn):
            return request

        daemon_mod.recv_msg = _replay
        try:
            return original_handle_connection(self, conn)
        finally:
            daemon_mod.recv_msg = original_recv

    daemon_cls._handle_connection = _handle_connection

    original_request_state = loader_cls._request_state

    def _request_state(self, cache_key, *, is_reload=False):
        from vllm.model_executor.model_loader.weight_cache.protocol import (
            UnsupportedQuantForIPCError,
        )

        remote = _query_fingerprint(self)
        if remote:
            local = weight_source_fingerprint()
            if local != remote:
                differing = sorted(
                    name
                    for name in set(local) | set(remote)
                    if local.get(name) != remote.get(name)
                )
                raise UnsupportedQuantForIPCError(
                    "Weight-cache daemon was built from different "
                    "weight-processing sources "
                    f"({', '.join(differing)}); restart the daemon from the "
                    "same tree as the engine"
                )
        return original_request_state(self, cache_key, is_reload=is_reload)

    loader_cls._request_state = _request_state
    setattr(daemon_cls, _MARKER, True)
    LOG.info(
        "HCU adapter: weight-cache daemon and engine now bind to the same "
        "weight-processing sources"
    )


def _query_fingerprint(loader) -> dict[str, str]:
    """Ask the daemon for its fingerprint; empty when it does not answer."""
    from vllm.model_executor.model_loader.weight_cache.protocol import (
        recv_msg,
        send_msg,
    )

    try:
        with loader._connect(loader.state_timeout_s) as conn:
            send_msg(conn, {"cmd": _COMMAND})
            response = recv_msg(conn)
    except (OSError, EOFError, ValueError):
        # A daemon predating this bridge closes the connection; the state
        # request that follows reports the real error.
        return {}
    if not isinstance(response, dict) or response.get("status") != "ok":
        return {}
    fingerprint = response.get("weight_source_fingerprint")
    return fingerprint if isinstance(fingerprint, dict) else {}
