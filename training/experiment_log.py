"""Structured per-run experiment logging for research provenance.

Every training run writes a small directory:

    experiments/<experiment>/<run-name>/
        manifest.json   run identity, full config, environment (git, versions,
                        CPUs, BLAS threads), and start time — written at start
        events.jsonl    one JSON object per event: step curves (loss/entropy),
                        checkpoint events, per-game validation records, and
                        other training-loop milestones; appended as they happen
        done.json       status, wall time, and final step — written at the end

The events file is append-only, so a crashed run still preserves everything up
to the crash (the absence of done.json is itself the crash signal). This module
has no third-party dependencies beyond the standard library.
"""

from __future__ import annotations

import json
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pkg_version(name: str) -> str | None:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "unknown"))
    except Exception:
        return None


def _git_commit() -> str | None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    try:
        out = os.popen(f'git -C "{root}" rev-parse HEAD 2>/dev/null').read().strip()
        return out or None
    except Exception:
        return None


def environment_info() -> dict:
    """Host + software facts needed to reproduce a run."""
    env_vars = {
        k: os.environ[k]
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_DYNAMIC")
        if k in os.environ
    }
    return {
        "python": platform.python_version(),
        "executable": sys.executable,
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "cpus": os.cpu_count(),
        "torch": _pkg_version("torch"),
        "numpy": _pkg_version("numpy"),
        "gymnasium": _pkg_version("gymnasium"),
        "onnx": _pkg_version("onnx"),
        "onnxruntime": _pkg_version("onnxruntime"),
        "blas_thread_env": env_vars,
        "git_commit": _git_commit(),
    }


class RunLogger:
    """Appends structured events for one training run under ``run_dir``."""

    def __init__(self, run_dir: str, name: str, manifest: dict | None = None) -> None:
        self.run_dir = run_dir
        self.name = name
        self._t0 = time.time()
        self._started_at = _utcnow()
        self._done = False
        manifest = dict(manifest or {})
        manifest.update(
            {
                "name": name,
                "run_dir": os.path.abspath(run_dir),
                "pid": os.getpid(),
                "started_at": self._started_at,
                "environment": environment_info(),
            }
        )
        self.manifest = manifest
        os.makedirs(run_dir, exist_ok=True)
        self._write_json("manifest.json", manifest)
        self._events_path = os.path.join(run_dir, "events.jsonl")

    def _write_json(self, filename: str, obj) -> None:
        path = os.path.join(self.run_dir, filename)
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(obj, f, indent=2, default=str)
        os.replace(tmp, path)

    def event(self, type: str, **fields) -> None:
        """Append one event. Never raises on a logging failure (logging must
        not be able to crash a long training run)."""
        try:
            rec = {"t": _utcnow(), "elapsed_s": round(time.time() - self._t0, 2), "type": type}
            rec.update(fields)
            with open(self._events_path, "a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        except Exception as exc:  # pragma: no cover - logging is best-effort
            print(f"[experiment-log] failed to record {type!r}: {exc}", file=sys.stderr, flush=True)

    def finish(self, status: str = "ok", **fields) -> None:
        wall = round(time.time() - self._t0, 2)
        self.event("done", status=status, wall_time_s=wall, **fields)
        self._done = True
        self._write_json("done.json", {"status": status, "finished_at": _utcnow(), "wall_time_s": wall, **fields})

    def __del__(self):  # pragma: no cover - best-effort crash marker
        if not self._done:
            try:
                self.finish(status="crashed")
            except Exception:
                pass


def make_run_logger(
    experiment_dir: str,
    experiment: str,
    name: str,
    manifest: dict | None = None,
    enabled: bool = True,
) -> RunLogger | None:
    """Create the per-run logger (or None when disabled)."""
    if not enabled:
        return None
    run_dir = os.path.join(experiment_dir, experiment, name)
    return RunLogger(run_dir, name, manifest)
