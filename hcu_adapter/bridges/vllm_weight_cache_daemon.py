# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Activate the HCU runtime inside the vLLM weight-cache daemon child.

``vllm preload`` spawns one daemon process per rank with
``multiprocessing.get_context("spawn")``. The spawned child runs
``weight_cache.daemon._run_daemon`` directly and never calls vLLM's
``load_general_plugins()``, so the adapter's ``hcu_runtime_plugin`` (which
installs the mHC / sparse-indexer / flashmla bridges) never runs there. The
daemon then hits ``require_runtime_healthy()`` from ``use_custom_allreduce``
and aborts with "mHC compatibility requested before runtime activation".

The general-plugin hook only runs in the parent (during CLI arg parsing), so
patching the daemon class from there does not reach the child. This bridge
replaces the spawn target ``_run_daemon`` with a module-level wrapper that
multiprocessing can pickle by reference; in the child the wrapper first runs
``load_general_plugins()`` (activating the HCU runtime) and then delegates to
the original entry point, which is kept in a module global resolved at call
time (never captured in the pickled object).
"""
from __future__ import annotations

import logging
from typing import Any, Callable

LOG = logging.getLogger("hcu.adapter")

_WRAP_MARKER = "_hcu_wraps_original"
_ORIGINAL_RUN_DAEMON: Callable[..., Any] | None = None


def _run_daemon_with_runtime(*args: Any, **kwargs: Any) -> Any:
    """Load vLLM general plugins (activating the HCU runtime), then run."""
    from vllm.plugins import load_general_plugins

    load_general_plugins()
    if _ORIGINAL_RUN_DAEMON is None:
        raise RuntimeError(
            "HCU adapter: weight-cache daemon wrapper lost its original entry "
            "point; runtime activation did not install the bridge in this "
            "process"
        )
    from hcu_adapter.bridges.vllm_engram_checkpoint import _MARKER, install, install_daemon

    install()
    install_daemon(_ORIGINAL_RUN_DAEMON)
    daemon_class = _ORIGINAL_RUN_DAEMON.__globals__["WeightCacheDaemon"]
    if not getattr(daemon_class.serve_forever, _MARKER, False):
        raise RuntimeError("HCU adapter: the spawned daemon lacks the Engram export hook")
    return _ORIGINAL_RUN_DAEMON(*args, **kwargs)


_run_daemon_with_runtime._hcu_wraps_original = True  # type: ignore[attr-defined]


def install() -> None:
    """Replace the weight-cache daemon spawn target with the runtime wrapper.

    Runs once in the parent process during HCU runtime activation, before
    ``vllm preload``'s ``cmd`` imports ``_run_daemon``. The wrapper is a
    module-level function so multiprocessing can pickle it by reference into
    the spawned child; the original entry point is kept in a module global
    that the child fills in when it runs ``load_general_plugins()``.
    """
    global _ORIGINAL_RUN_DAEMON
    if _ORIGINAL_RUN_DAEMON is not None:
        return

    try:
        import vllm.model_executor.model_loader.weight_cache.daemon as daemon_mod
    except ImportError:
        # This vLLM build has no weight-cache daemon (no ``vllm preload``),
        # so there is no spawn target to wrap.
        LOG.debug(
            "HCU adapter: weight-cache daemon module absent; skipping "
            "spawn-target runtime activation"
        )
        return

    current = daemon_mod._run_daemon
    if getattr(current, _WRAP_MARKER, False):
        # Already wrapped in this process.
        return

    _ORIGINAL_RUN_DAEMON = current
    daemon_mod._run_daemon = _run_daemon_with_runtime
    LOG.info(
        "HCU adapter: weight-cache daemon spawn target wrapped to activate "
        "the runtime in the spawned child"
    )
