"""Run the four-role-paired training chains in a bounded pool, evaluate, then export.

``--arm competitive`` (the default) runs the competitive campaign. ``--arm exact-guided`` runs the exact-guided arm with the same
algorithms, seeds and budgets: it needs the tablebase and the values of the exact score (``results/exact-values``), copies the values
into its own source snapshot and writes only under ``runs/exact-guided/``."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
from functools import partial
import hashlib
import json
import os
import shutil
from tempfile import TemporaryDirectory
from pathlib import Path
import subprocess
import sys

from .matrix import COMPETITIVE, SEEDS, Chain

ARMS = ("competitive", "exact-guided")
VALUES_SOURCE = "results/exact-values"


def preflight_exact_guided() -> None:
    """Fail at once, naming the path, when the tablebase or the values of the exact score are missing."""
    from training import placement

    for path in (Path(placement.DEFAULT_TABLE), Path(VALUES_SOURCE) / "manifest.json"):
        if not path.is_file():
            raise FileNotFoundError(f"the exact-guided arm needs {path}, which does not exist")


def copy_exact_values(source: Path, values: Path = Path(VALUES_SOURCE)) -> None:
    """Snapshot the values next to the code, once: a restart keeps reading the copy the first chains used."""
    target = source / VALUES_SOURCE
    if not target.exists():
        with TemporaryDirectory(dir=source.parent) as temporary:
            staged = Path(temporary) / "exact-values"
            shutil.copytree(values, staged)
            target.parent.mkdir(parents=True, exist_ok=True)
            staged.rename(target)


def build_source_snapshot(campaign: Path, repository: Path = Path(".")) -> Path:
    """The campaign's source snapshot, ``<campaign>/source``, made once from ``repository``'s code, with its hashes written to
    ``<campaign>/source-sha256.json``. An existing snapshot is kept, so a restart imports the code the first chains used."""
    source = (campaign / "source").resolve()
    if not source.exists():
        with TemporaryDirectory(dir=campaign) as temporary:
            staged = Path(temporary) / "source"
            for folder, pattern in (("training", "*.py"), ("ops", "*.py"), ("native", "*.cpp")):
                for path in (repository / folder).rglob(pattern):
                    target = staged / path.relative_to(repository)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, target)
            staged.rename(source)
    hashes = {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(source.rglob("*")) if p.suffix in (".py", ".cpp")}
    (campaign / "source-sha256.json").write_text(json.dumps(hashes, indent=2) + "\n")
    return source


# Run by the snapshot check with the jobs' PYTHONPATH and working directory: argv[1] is the jobs' ``--exact-values`` path and argv[2]
# the snapshot. It builds the exact score from that path, then scores a position from before the exact search starts, one with
# 14 or more goats placed (it needs the movement table) and one from the movement phase.
SNAPSHOT_PROBE = """
import os, random, sys
import training
from training import exact_score, exact_values
from training.baghchal import rules
source = os.path.realpath(sys.argv[2])
if not os.path.realpath(training.__file__).startswith(source + os.sep):
    sys.exit(f"the jobs would import training from {training.__file__}, not from the snapshot {source}")
score = exact_score.shared(sys.argv[1])
found = {"opening": rules.create_initial_state()}
rng = random.Random(0)
for _ in range(1000):
    state = rules.create_initial_state()
    while state.status == "playing" and len(found) < 3:
        if state.phase == "movement":
            found.setdefault("movement", state)
        elif state.goats_placed_total >= exact_values.EXACT_FROM:
            found.setdefault("late placement", state)
        state = rules.apply_move(state, rng.choice(rules.all_legal_moves(state)))
    if len(found) == 3:
        break
if len(found) != 3:
    sys.exit("the check could not reach a movement position")
for name, state in found.items():
    value = score(state)
    if not -1.0 < value < 1.0:
        sys.exit(f"the exact score of the {name} position is {value}")
print("snapshot ok: exact values", score.values)
"""


def check_exact_guided_snapshot(source: Path) -> None:
    """Prove that a job of the exact-guided arm can score positions from the snapshot: one subprocess with the jobs' PYTHONPATH and
    working directory builds the exact score from the argv's ``--exact-values`` path and scores a position at each phase, so
    it reads the table and the values the way a chain does. Stops the campaign with the subprocess's error."""
    argv = Chain("exact-guided", COMPETITIVE[0], SEEDS[0]).argv()
    values = argv[argv.index("--exact-values") + 1]
    result = subprocess.run([sys.executable, "-P", "-c", SNAPSHOT_PROBE, values, str(source)],
                            capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"the exact-guided jobs cannot score positions from the snapshot {source} (a snapshot made by older "
                           f"code has to be deleted first):\n{result.stderr.strip() or result.stdout.strip()}")


def run_chain(chain: Chain, *, evaluate: bool) -> None:
    directory = Path(chain.run_dir)
    done = directory / "done.json"
    if evaluate:
        if json.loads(done.read_text())["status"] != "ok":
            raise RuntimeError(f"unsuccessful training run: {directory}")
        args = ["-m", "training.evaluation.arena", "--run-dir", str(directory), "--final-only",
                "--modes", "greedy", "--games", "200", "--opening-namespace", "competitive"]
    elif done.exists() and json.loads(done.read_text())["status"] == "ok":
        return
    else:
        args = chain.argv()
    log = Path("runs/logs") / f"{chain.name}.log"
    print(f"{'evaluate' if evaluate else 'train'} {directory}", flush=True)
    with log.open("a") as stream:
        subprocess.run([sys.executable, "-P", *args], stdout=stream, stderr=subprocess.STDOUT, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--arm", choices=ARMS, default="competitive")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.arm == "exact-guided":
        preflight_exact_guided()
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
    Path("runs/logs").mkdir(parents=True, exist_ok=True)
    campaign = Path("runs") / args.arm
    campaign.mkdir(parents=True, exist_ok=True)
    with (campaign / "campaign.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # All seeds, including queued jobs, import the exact same source as the first wave.
        source = build_source_snapshot(campaign)
        if args.arm == "exact-guided":
            copy_exact_values(source)
        os.environ["PYTHONPATH"] = os.pathsep.join((str(source), os.environ.get("PYTHONPATH", "")))
        if args.arm == "exact-guided":
            check_exact_guided_snapshot(source)
        jobs = [Chain(args.arm, algorithm, seed) for seed in SEEDS for algorithm in COMPETITIVE]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for evaluate in (False, True):
                list(pool.map(partial(run_chain, evaluate=evaluate), jobs))
        subprocess.run([sys.executable, "-P", "-m", "training.export", "--arm", args.arm], check=True)
        subprocess.run(["npm", "test", "--", "src/computer/onnx/realModel.integration.test.ts"], check=True)
        subprocess.run(["npm", "run", "build"], check=True)
        print(f"All four rated opponents of the {args.arm} arm exported and the game rebuilt.", flush=True)


if __name__ == "__main__":
    main()
