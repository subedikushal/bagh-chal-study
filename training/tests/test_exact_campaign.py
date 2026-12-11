"""``ops.competitive_campaign --arm exact-guided``: the preflight, the source snapshot with the exact values, and the job list."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

import pytest

from ops import competitive_campaign as campaign
from ops.matrix import COMPETITIVE, SEEDS, Chain
from training import placement

VALUES_IN_SOURCE = "runs/exact-guided/source/results/exact-values"


@pytest.fixture
def tree(tmp_path, monkeypatch):
    """A repository root with a source folder of each kind, the exact values and a stand-in for the tablebase."""
    for name, text in (("training/a.py", "A = 1\n"), ("ops/b.py", "B = 2\n"), ("native/c.cpp", "int c;\n")):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    (tmp_path / "results/exact-values").mkdir(parents=True)
    (tmp_path / "results/exact-values/manifest.json").write_text('{"fit": "fake"}\n')
    (tmp_path / "results/exact-values/layer00.npz").write_bytes(b"values")
    (tmp_path / "runs/tablebase").mkdir(parents=True)
    (tmp_path / "runs/tablebase/movement.tb").write_bytes(b"table")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(placement, "DEFAULT_TABLE", "runs/tablebase/movement.tb")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONUNBUFFERED", "PYTHONPATH"):
        monkeypatch.setenv(key, "")                    # main() sets these; the monkeypatch restores them afterwards
    return tmp_path


@pytest.fixture
def calls(monkeypatch):
    """Replaces the subprocesses: a training job writes done.json, nothing else runs."""
    class Calls(list):
        check_fails = False                              # set to make the snapshot check fail

    log, lock = Calls(), threading.Lock()

    def fake_run(cmd, **kwargs):
        record = {"cmd": list(cmd), "module": cmd[3] if cmd[2:3] == ["-m"] else None, "cwd": kwargs.get("cwd"), "env": kwargs.get("env"), "pythonpath": os.environ["PYTHONPATH"]}
        if record["module"] in ("training.cotrain", "training.selfplay"):
            record["values_present"] = os.path.isfile(os.path.join(VALUES_IN_SOURCE, "manifest.json"))
            out = Path(cmd[cmd.index("--out") + 1])
            out.mkdir(parents=True)
            (out / "done.json").write_text('{"status": "ok"}')
        if record["cmd"][2:3] == ["-c"]:                 # the snapshot check: what it sees is recorded, and it passes
            record["snapshot"] = os.path.isfile(os.path.join(VALUES_IN_SOURCE, "manifest.json"))
            record["argv"] = record["cmd"][4:]
        with lock:
            log.append(record)
        if record["cmd"][2:3] == ["-c"] and log.check_fails:
            return subprocess.CompletedProcess(cmd, 1, "", "FileNotFoundError: no values here")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(campaign.subprocess, "run", fake_run)
    return log


def _run(*argv):
    campaign.main(["--workers", "2", *argv])


def test_campaign_preflight_names_the_missing_table(tree, calls, monkeypatch):
    monkeypatch.setattr(placement, "DEFAULT_TABLE", str(tree / "elsewhere" / "movement.tb"))
    with pytest.raises(FileNotFoundError) as error:
        _run("--arm", "exact-guided")
    assert str(tree / "elsewhere" / "movement.tb") in str(error.value)
    assert calls == [] and not (tree / "runs/exact-guided").exists() and not (tree / "runs/competitive").exists()


def test_campaign_preflight_names_the_missing_values_manifest(tree, calls):
    (tree / "results/exact-values/manifest.json").unlink()
    with pytest.raises(FileNotFoundError) as error:
        _run("--arm", "exact-guided")
    assert "results/exact-values/manifest.json" in str(error.value)
    assert calls == [] and not (tree / "runs/exact-guided").exists()


def test_campaign_preflight_checks_the_table_before_any_directory_is_made(tree, calls):
    (tree / "runs/tablebase/movement.tb").unlink()
    (tree / "results/exact-values/manifest.json").unlink()
    with pytest.raises(FileNotFoundError) as error:
        _run("--arm", "exact-guided")
    assert "runs/tablebase/movement.tb" in str(error.value) and calls == []


def test_exact_guided_campaign_copies_the_values_and_runs_the_arm(tree, calls, capsys):
    _run("--arm", "exact-guided")
    assert "of the exact-guided arm exported" in capsys.readouterr().out
    source = tree / "runs/exact-guided/source"
    assert (source / "results/exact-values/manifest.json").read_text() == '{"fit": "fake"}\n'
    assert (source / "results/exact-values/layer00.npz").read_bytes() == b"values"
    assert (source / "training/a.py").is_file() and (source / "native/c.cpp").is_file()
    assert set(json.loads((tree / "runs/exact-guided/source-sha256.json").read_text())) == {"training/a.py", "ops/b.py", "native/c.cpp"}
    assert not (tree / "runs/competitive").exists()

    trained = [c for c in calls if c["module"] in ("training.cotrain", "training.selfplay")]
    expected = {tuple(Chain("exact-guided", a, s).argv()) for a in COMPETITIVE for s in SEEDS}
    assert {tuple(c["cmd"][2:]) for c in trained} == expected and len(trained) == 32
    assert all(c["values_present"] and c["cwd"] is None for c in trained)           # the path is relative to the working directory
    assert all(["--exact-values", VALUES_IN_SOURCE] == c["cmd"][c["cmd"].index("--exact-values"):][:2] for c in trained)
    assert all(c["pythonpath"].startswith(str((source).resolve())) for c in calls)

    evaluated = [c for c in calls if c["module"] == "training.evaluation.arena"]
    assert len(evaluated) == 32
    for c in evaluated:
        assert c["cmd"][c["cmd"].index("--opening-namespace") + 1] == "competitive" and "--final-only" in c["cmd"]
        assert c["cmd"][c["cmd"].index("--run-dir") + 1].startswith("runs/exact-guided/")
    export = [c for c in calls if c["module"] == "training.export"]
    assert len(export) == 1 and export[0]["cmd"][4:] == ["--arm", "exact-guided"]
    assert calls.index(export[0]) > max(calls.index(c) for c in evaluated) > max(calls.index(c) for c in trained)
    assert (tree / "runs/logs/bagh-exact-guided-ppo-s100.log").exists()


def test_exact_guided_campaign_keeps_the_values_snapshot_of_the_first_start(tree, calls):
    _run("--arm", "exact-guided")
    (tree / "results/exact-values/layer00.npz").write_bytes(b"changed")
    calls.clear()
    _run("--arm", "exact-guided")
    assert (tree / VALUES_IN_SOURCE / "layer00.npz").read_bytes() == b"values"
    assert [c for c in calls if c["module"] in ("training.cotrain", "training.selfplay")] == []        # every chain is done


def test_exact_guided_campaign_runs_the_snapshot_check_before_any_job(tree, calls):
    _run("--arm", "exact-guided")
    checks = [c for c in calls if c["cmd"][2:3] == ["-c"]]
    assert len(checks) == 1 and calls[0] is checks[0]
    check = checks[0]
    assert check["snapshot"]                                              # the values copy exists when the check runs
    assert check["pythonpath"].startswith(str((tree / "runs/exact-guided/source").resolve())) and check["cwd"] is None
    assert check["argv"] == [VALUES_IN_SOURCE, str((tree / "runs/exact-guided/source").resolve())]


def test_exact_guided_campaign_stops_with_the_error_of_the_snapshot_check(tree, calls):
    calls.check_fails = True
    with pytest.raises(RuntimeError) as error:
        _run("--arm", "exact-guided")
    assert "FileNotFoundError: no values here" in str(error.value) and "delete" in str(error.value)
    assert len(calls) == 1                                                # no job started


def test_the_competitive_campaign_has_no_snapshot_check(tree, calls):
    _run()
    assert not [c for c in calls if c["cmd"][2:3] == ["-c"]]


def test_the_competitive_campaign_is_unchanged(tree, calls):
    (tree / "runs/tablebase/movement.tb").unlink()                     # neither the table nor the values matter to this arm
    (tree / "results/exact-values/manifest.json").unlink()
    _run()
    assert not (tree / "runs/exact-guided").exists()
    source = tree / "runs/competitive/source"
    assert (source / "training/a.py").is_file() and not (source / "results").exists()
    trained = [c for c in calls if c["module"] in ("training.cotrain", "training.selfplay")]
    assert {tuple(c["cmd"][2:]) for c in trained} == {tuple(Chain("competitive", a, s).argv()) for a in COMPETITIVE for s in SEEDS}
    assert all("--exact-values" not in c["cmd"] for c in trained)
    evaluated = [c for c in calls if c["module"] == "training.evaluation.arena"]
    assert len(evaluated) == 32 and all(c["cmd"][c["cmd"].index("--opening-namespace") + 1] == "competitive" for c in evaluated)
    assert [c["cmd"][4:] for c in calls if c["module"] == "training.export"] == [["--arm", "competitive"]]
