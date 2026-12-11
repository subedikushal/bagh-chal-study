"""Exact-guided chains run from the campaign's source snapshot: the code is imported from ``runs/exact-guided/source`` and the jobs
run in the repository root, so the values and the table must be found from the working directory, not from where the code lives.

The snapshot is built with the campaign's own functions in ``tmp_path``, which stands in for the repository root: the table is a symlink
to the real one and the values are copied in. Each test skips when the tablebase or the fitted values are absent."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from ops import competitive_campaign as campaign
from ops.matrix import SEEDS, Chain

REPO = Path(__file__).resolve().parents[2]
TABLE = REPO / "runs/tablebase/movement.tb"
VALUES = REPO / campaign.VALUES_SOURCE


@pytest.fixture
def snapshot_root(tmp_path, monkeypatch):
    """A repository root holding the campaign's snapshot of this checkout and the values copy; returns (root, environment)."""
    if not TABLE.exists():
        pytest.skip("tablebase not built")
    if not (VALUES / "manifest.json").exists():
        pytest.skip("placement values not fitted")
    (tmp_path / "runs/tablebase").mkdir(parents=True)
    (tmp_path / "runs/tablebase/movement.tb").symlink_to(TABLE)
    arm = tmp_path / "runs/exact-guided"
    arm.mkdir(parents=True)
    source = campaign.build_source_snapshot(arm, REPO)
    campaign.copy_exact_values(source, VALUES)
    monkeypatch.chdir(tmp_path)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join((str(source), os.environ.get("PYTHONPATH", ""))))
    return tmp_path, source, env


def tiny(chain: Chain, out: str, **options: str) -> list[str]:
    """The chain's argv with its budget values replaced and its output directory moved."""
    argv = chain.argv()
    for flag, value in {**options, "--out": out}.items():
        argv[argv.index(flag) + 1] = value
    return argv


def run(root: Path, env: dict, argv: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-P", *argv], cwd=root, env=env, capture_output=True, text=True, timeout=600)


def assert_ok(root: Path, out: str, result: subprocess.CompletedProcess) -> dict:
    assert result.returncode == 0, result.stderr[-3000:]
    assert json.loads((root / out / "done.json").read_text())["status"] == "ok"
    manifest = json.loads((root / out / "manifest.json").read_text())
    assert manifest["potential"] == "exact"
    return manifest


def test_the_snapshot_check_passes_from_the_snapshot(snapshot_root):
    root, source, env = snapshot_root
    result = subprocess.run([sys.executable, "-P", "-c", campaign.SNAPSHOT_PROBE,
                             "runs/exact-guided/source/results/exact-values", str(source)],
                            cwd=root, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0 and "snapshot ok" in result.stdout, result.stderr[-3000:]


def test_the_snapshot_check_names_what_a_broken_snapshot_lacks(snapshot_root, monkeypatch):
    root, source, env = snapshot_root
    (root / "runs/exact-guided/source/results/exact-values/manifest.json").unlink()
    monkeypatch.setenv("PYTHONPATH", env["PYTHONPATH"])
    with pytest.raises(RuntimeError) as error:
        campaign.check_exact_guided_snapshot(source)
    assert "no manifest.json in the values directory" in str(error.value)


def test_a_tiny_ppo_chain_runs_from_the_snapshot(snapshot_root):
    root, source, env = snapshot_root
    chain = Chain("exact-guided", "ppo", SEEDS[0])
    out = "runs/exact-guided/tiny/ppo"
    assert_ok(root, out, run(root, env, tiny(chain, out, **{"--steps-per-role": "300", "--phase-steps": "300"})))


def test_a_tiny_alphazero_chain_runs_from_the_snapshot(snapshot_root):
    root, source, env = snapshot_root
    chain = Chain("exact-guided", "alphazero", SEEDS[0])
    out = "runs/exact-guided/tiny/alphazero"
    assert_ok(root, out, run(root, env, tiny(chain, out, **{"--steps-per-role": "60", "--checkpoint-steps": "30"})))
