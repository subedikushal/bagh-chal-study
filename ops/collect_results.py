"""Copy the compact outputs of both arms from ``runs/`` (checkpoints, event logs) into ``results/``.

    python -m ops.collect_results --runs runs --out results

For every chain of the competitive and the exact-guided arm, ``results/<arm>/<algorithm>/seed<N>/`` receives the chain's
``manifest.json`` (hyperparameters, seed, command line and environment; machine-specific fields removed and the output directory made
relative to the repository), ``done.json`` and ``eval.jsonl`` (its final games against the reference players and random play). Each
arm also receives its ``ratings.json`` (the Elo rating of every chain and role on the reference ladder) and ``source-sha256.json``
(the SHA-256 of every source file the campaign trained with), and the exact-guided arm its ``role-comparison.json`` (the change of
each algorithm's mean rating from the competitive arm). The reference ladder's games and fit and the movement-phase table's summary
are copied when ``runs/`` holds them. Checkpoints and event logs stay in ``runs/``.

    python -m ops.collect_results --candidates runs/experiments

copies the rating table and the description (``experiment.json``) of every run that ``ops.candidate_intervals`` compares into
``results/exact-guided/candidates/<run>/``, with the absolute paths in the description made relative to the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil

from ops.matrix import COMPETITIVE, SEEDS

ARMS = ("competitive", "exact-guided")
ROOT_FILES = ("anchors.jsonl", "anchors.jsonl.fit.json")
TABLEBASE_FILES = ("layers.json", "dtm.json", "build.json")
RUN_FILES = ("done.json", "eval.jsonl")
ARM_FILES = {"competitive": ("ratings.json", "source-sha256.json"),
             "exact-guided": ("ratings.json", "role-comparison.json", "source-sha256.json")}
MACHINE_FIELDS = ("hostname", "executable")
CANDIDATES_OUT = "results/exact-guided/candidates"


def _scrub_manifest(src: str, dst: str, run_id: str) -> None:
    with open(src) as f:
        manifest = json.load(f)
    manifest["run_dir"] = run_id
    manifest.pop("pid", None)
    if isinstance(manifest.get("cli"), dict) and "out" in manifest["cli"]:
        manifest["cli"]["out"] = f"runs/{run_id}"
    for key in MACHINE_FIELDS:
        manifest.get("environment", {}).pop(key, None)
    with open(dst, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def collect(runs: str, out: str, arms: tuple[str, ...] = ARMS) -> int:
    """Copy every finished chain of ``arms``; a chain without ``done.json`` or with a status other than ok is an error."""
    copied = 0
    for arm in arms:
        for algorithm in COMPETITIVE:
            for seed in SEEDS:
                run_id = f"{arm}/{algorithm}/seed{seed}"
                src = os.path.join(runs, run_id)
                with open(os.path.join(src, "done.json")) as f:
                    if json.load(f).get("status") != "ok":
                        raise ValueError(f"unfinished chain: {src}")
                dst = os.path.join(out, run_id)
                os.makedirs(dst, exist_ok=True)
                _scrub_manifest(os.path.join(src, "manifest.json"), os.path.join(dst, "manifest.json"), run_id)
                for name in RUN_FILES:
                    shutil.copyfile(os.path.join(src, name), os.path.join(dst, name))
                copied += 1
        for name in ARM_FILES[arm]:
            shutil.copyfile(os.path.join(runs, arm, name), os.path.join(out, arm, name))
    for name in ROOT_FILES:
        if os.path.exists(os.path.join(runs, name)):
            shutil.copyfile(os.path.join(runs, name), os.path.join(out, name))
    for name in TABLEBASE_FILES:
        if os.path.exists(os.path.join(runs, "tablebase", name)):
            os.makedirs(os.path.join(out, "tablebase"), exist_ok=True)
            shutil.copyfile(os.path.join(runs, "tablebase", name), os.path.join(out, "tablebase", name))
    return copied


def _relative(value, root: str):
    """``value`` with every absolute path under the repository ``root`` written relative to it."""
    if isinstance(value, str):
        return value.replace(root.rstrip("/") + "/", "")
    if isinstance(value, list):
        return [_relative(v, root) for v in value]
    if isinstance(value, dict):
        return {k: _relative(v, root) for k, v in value.items()}
    return value


def collect_candidates(experiments: str, out: str = CANDIDATES_OUT) -> int:
    """Copy ``ratings.json`` and ``experiment.json`` of every run the settings comparison (``ops.candidate_intervals``) reads."""
    from ops.candidate_intervals import CANDIDATES
    root = os.path.dirname(os.path.dirname(os.path.abspath(os.path.realpath(experiments))))
    runs = sorted({c["run"] for c in CANDIDATES} | {c["baseline"] for c in CANDIDATES})
    for run in runs:
        os.makedirs(os.path.join(out, run), exist_ok=True)
        shutil.copyfile(os.path.join(experiments, run, "ratings.json"), os.path.join(out, run, "ratings.json"))
        with open(os.path.join(experiments, run, "experiment.json")) as f:
            description = _relative(json.load(f), root)
        with open(os.path.join(out, run, "experiment.json"), "w") as f:
            json.dump(description, f, indent=2)
            f.write("\n")
    return len(runs)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Copy the compact outputs of both arms from runs/ into results/")
    p.add_argument("--runs", default="runs")
    p.add_argument("--out", default="results")
    p.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    p.add_argument("--candidates", default=None, help="runs/experiments: copy the runs of the settings comparison instead")
    args = p.parse_args(argv)
    if args.candidates:
        print(f"collected {collect_candidates(args.candidates)} candidate runs into {CANDIDATES_OUT}")
        return
    print(f"collected {collect(args.runs, args.out, tuple(args.arms))} chains into {args.out}")


if __name__ == "__main__":
    main()
