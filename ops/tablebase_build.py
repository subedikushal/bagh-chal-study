"""Build the movement-phase table from scratch, measure the build and compare it with the table in use.

    python -m ops.tablebase_build --threads 32 --out runs/tablebase/build.json

Runs ``native/tb_build`` (rebuilt from ``native/tablebase.cpp`` when missing or older) into a scratch file with
``--verify``, and records the wall-clock time, the processor time and the peak memory of the build, the number of
verification violations, and whether the fresh table is byte-identical to ``runs/tablebase/movement.tb``. The scratch
file is removed afterwards. Times depend on the machine; ``cpu`` names it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SRC = os.path.join(ROOT, "native", "tablebase.cpp")
BIN = os.path.join(ROOT, "native", "tb_build")


def _ensure_binary() -> None:
    if not os.path.exists(BIN) or os.path.getmtime(BIN) < os.path.getmtime(SRC):
        subprocess.run(["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-DTB_MAIN", "-o", BIN, SRC], check=True)


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _cpu() -> str:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Rebuild the movement-phase table and measure the build")
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--table", default="runs/tablebase/movement.tb")
    p.add_argument("--scratch", default="runs/tablebase/rebuild.tb")
    p.add_argument("--out", default="runs/tablebase/build.json")
    a = p.parse_args(argv)
    _ensure_binary()
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start = time.perf_counter()
    proc = subprocess.run([BIN, a.scratch, "--threads", str(a.threads), "--verify"], capture_output=True, text=True)
    wall = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    violations = None
    for line in proc.stderr.splitlines():
        if "verification violations:" in line:
            violations = int(line.rsplit(":", 1)[1])
    identical = os.path.exists(a.table) and os.path.getsize(a.table) == os.path.getsize(a.scratch) \
        and _sha256(a.table) == _sha256(a.scratch)
    result = {
        "threads": a.threads, "cpu": _cpu(), "exit_code": proc.returncode, "wall_seconds": round(wall, 1),
        "cpu_seconds": round((after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime), 1),
        "peak_memory_gb": round(after.ru_maxrss * 1024 / 1e9, 2), "table_bytes": os.path.getsize(a.scratch),
        "verification_violations": violations, "identical_to_table": identical,
    }
    os.remove(a.scratch)
    with open(a.out, "w") as f:
        json.dump(result, f, indent=1)
        f.write("\n")
    print(f"[tablebase_build] {json.dumps(result)} -> {a.out}")


if __name__ == "__main__":
    main()
