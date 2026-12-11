"""Every number the Documentation page (``/guide/``) shows, computed by the training code.

``make guide-data`` writes ``src/guide/guide-data.json``; ``training/tests/test_guide_data.py`` rebuilds it and fails
when the reward, the search or the published models have changed since. Positions are lists of action ids replayed
from the opening, and board points are indices ``row * 5 + col``. Values use the side to move's perspective unless a
key says otherwise.

    python -m training.guide_data
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch

from ops import matrix

from . import cotrain, exact_score, exact_values, pools, selfplay
from .algorithms import DISPLAY_NAMES, ppo, search
from .algorithms.alphazero import AlphaZero
from .algorithms.muzero import MuZero
from .baghchal import encoding, rules
from .baghchal.opponents import RandomOpponent
from .evaluation.anchors import ANCHORS
from .baghchal.board_value import tiger_routes

OUT = "src/guide/guide-data.json"
ROOT = Path(__file__).resolve().parents[1]

#: The running example: a goat on C1, then the A1 tiger steps to B1 and threatens to jump C1 onto D1.
RUNNING = [2, 26]


def replay(actions) -> rules.GameState:
    state = rules.create_initial_state()
    for action in actions:
        state = encoding.apply_encoded_action(state, action)
    return state


def _point(position) -> int:
    row, col = position
    return row * rules.BOARD_SIZE + col


def marks(state: rules.GameState) -> dict:
    """What the board score looks at: each tiger's reachable points, its jumps, and which goats are safe."""
    tigers = [piece[1:] for piece in state.pieces.values() if piece[0] == "tiger"]
    routes = tiger_routes(state)
    jumps = sorted((_point(tiger), _point(move.captured), _point(move.to))
                   for tiger, options in zip(tigers, routes) for move in options if move.kind == "capture")
    threatened = sorted({goat for _, goat, _ in jumps})
    goats = sorted(_point(piece[1:]) for piece in state.pieces.values() if piece[0] == "goat")
    exits = sorted((_point(tiger), sorted(_point(move.to) for move in options)) for tiger, options in zip(tigers, routes))
    return {
        "safe": [goat for goat in goats if goat not in threatened],
        "threatened": threatened,
        "jumps": [{"tiger": tiger, "goat": goat, "landing": landing} for tiger, goat, landing in jumps],
        "exits": [{"tiger": tiger, "to": to} for tiger, to in exits],
        "trapped": sorted(_point(tiger) for tiger, options in zip(tigers, routes) if not options),
    }


def _flag(argv: list[str], name: str) -> str:
    """The value that follows ``name`` in an arm's extra argv."""
    return argv[argv.index(name) + 1]


RESULTS = {1: "win", 0: "draw", -1: "loss"}


def _opponent_share(argv: list[str]) -> float:
    """The share of episodes a model-free algorithm of the arm plays against the exact-score player (0 without the flag)."""
    return float(_flag(argv, "--exact-opponent-weight")) if "--exact-opponent-weight" in argv else 0.0


def _trap_share(argv: list[str]) -> float:
    """The share of self-play games a search algorithm of the arm plays against the trap-setting exact-score player."""
    return float(_flag(argv, "--trap-frac")) if "--trap-frac" in argv else 0.0


def _arm_algorithms(wanted) -> list[str]:
    """Display names of the exact-guided algorithms whose extra argv satisfies ``wanted``, in the arm's order."""
    return [DISPLAY_NAMES[a] for a, argv in matrix.EXACT_GUIDED.items() if wanted(argv)]


def _exact_teaching() -> dict:
    """How the exact-guided arm sees the running position: the goats' exact result after each legal placement, which
    placements the teaching oracle keeps, and who uses the exact score in which way. Everything comes from the tracked values (``results/exact-values``) through the same ``shared()`` score that training reads."""
    teaching = matrix.EXACT_GUIDED["ppo"]
    margin = float(_flag(teaching, "--teaching-margin"))
    score = exact_score.shared()
    state = replay(RUNNING)
    legal = encoding.get_legal_action_ids(state)
    mask = np.zeros(encoding.ACTION_COUNT, dtype=bool)
    mask[legal] = True
    taught = score.best_set(state, mask, margin)
    scores = score.mover_scores(state, legal)
    moves = [{"action": int(action), "result": RESULTS[score.result_class(encoding.apply_encoded_action(state, int(action)))],
              "score": round(float(value), 3), "taught": bool(taught[action])} for action, value in zip(legal, scores)]
    signature = score.signature()
    traps = [a for a, argv in matrix.EXACT_GUIDED.items() if _trap_share(argv) > 0]
    trap_argv = matrix.EXACT_GUIDED[traps[0]] if traps else []
    return {
        "actions": RUNNING,
        "mover": state.current,
        "moves": moves,
        "algorithms": {
            # who learns from the score as a shaped reward, who adds it to the search's value, who is taught by it, who plays
            # against an exact-score player (a share of its episodes) or a trap player (a share of its self-play games), who meets neither
            "shaped": [DISPLAY_NAMES[a] for a in matrix.MODEL_FREE if a in matrix.EXACT_GUIDED],
            "searchValue": [DISPLAY_NAMES[a] for a in matrix.SEARCH if a in matrix.EXACT_GUIDED],
            "taught": _arm_algorithms(lambda argv: "--teaching-oracle" in argv and _flag(argv, "--teaching-oracle") == "exact-score"),
            "opponent": _arm_algorithms(lambda argv: _opponent_share(argv) > 0),
            "trap": _arm_algorithms(lambda argv: _trap_share(argv) > 0),
            "neither": _arm_algorithms(lambda argv: _opponent_share(argv) == 0 and _trap_share(argv) == 0),
        },
        "settings": {"margin": margin, "exactFrom": signature["exact_from"],
                     "opponentShare": float(_flag(teaching, "--exact-opponent-weight")),
                     "opponentRandom": float(_flag(teaching, "--exact-opponent-epsilon")),
                     "trapShare": _trap_share(trap_argv), "trapRandom": float(_flag(trap_argv, "--trap-epsilon")) if traps else 0.0},
    }


# ---------- How the exact-guided arm was trained (``exactTraining``) ----------

CANDIDATES_JSON = "results/exact-guided/candidates.json"


def _args(algorithm: str):
    """The parsed command line of the arm's first chain of ``algorithm``, so every setting is the one the chain runs with."""
    argv = matrix.Chain("exact-guided", algorithm, matrix.SEEDS[0]).argv()[2:]
    return (selfplay if algorithm in matrix.SEARCH else cotrain).parse_args(argv)


def _layers() -> list[dict]:
    """Each fitted layer's agreement with its labels on held-out positions, as the tracked fit's manifest records it."""
    manifest = json.loads((Path(exact_values.resolve_values(exact_values.DEFAULT_VALUES)) / exact_values.MANIFEST).read_text())
    return [{"layer": layer, "agreement": manifest["layers"][str(layer)]["holdout_sign_agree"],
             "positions": manifest["layers"][str(layer)]["n"], "source": manifest["layers"][str(layer)]["source"]}
            for layer in range(exact_values.EXACT_FROM)]


def _source() -> dict:
    return {"exactFrom": exact_values.EXACT_FROM, "totalGoats": rules.TOTAL_GOATS, "layers": _layers()}


def _symmetry() -> dict:
    """Who sees each taught position under a random turn or mirror of the board, and who trains on a random turn or mirror of every sample."""
    return {
        "symmetricTeaching": _arm_algorithms(lambda argv: "--teaching-symmetric" in argv),
        "symmetricTraining": _arm_algorithms(lambda argv: "--symmetric-training" in argv),
    }


class _Marker:
    """A stand-in for a learner's policy in the pool: only its place in the mix matters here."""


def _model_free_mix(args) -> list[dict]:
    """Each opponent's share of a PPO or A2C learner's episodes, read from the pool the training builds."""
    latest, exact = _Marker(), _Marker()
    snapshots = [_Marker(), _Marker(), _Marker()]
    pool = pools.build_role_pool(latest, snapshots, np.random.default_rng(0), tuple(args.pool_weights),
                                 exact=exact, exact_weight=args.exact_opponent_weight)
    share = {id(opponent): float(weight) for opponent, weight in zip(pool.opponents, pool.weights)}
    return [
        {"key": "latest", "label": "The other side’s newest network", "share": share[id(latest)]},
        {"key": "snapshot", "label": "Earlier saved copies of that network", "share": sum(share[id(s)] for s in snapshots)},
        {"key": "random", "label": "Random play",
         "share": sum(w for o, w in zip(pool.opponents, pool.weights) if isinstance(o, RandomOpponent))},
        {"key": "exact", "label": "A player that follows the exact score", "share": share[id(exact)]},
    ]


def _search_mix(args) -> list[dict]:
    """Each kind of game's share of a search learner's games: one draw decides random, trap or itself (``play_game``)."""
    mix = [{"key": "self", "label": "Games against itself", "share": 1.0 - args.random_frac - args.trap_frac},
           {"key": "random", "label": "One side plays at random", "share": args.random_frac}]
    if args.trap_frac > 0:
        mix.append({"key": "trap", "label": "Against the trap player", "share": args.trap_frac})
    return mix


def _opponents() -> dict:
    out = []
    for algorithm in matrix.EXACT_GUIDED:
        args = _args(algorithm)
        mix = _search_mix(args) if algorithm in matrix.SEARCH else _model_free_mix(args)
        out.append({"algorithm": DISPLAY_NAMES[algorithm], "searches": algorithm in matrix.SEARCH, "bars": mix})
    ppo_args, trap_args = _args("ppo"), _args(next(a for a, argv in matrix.EXACT_GUIDED.items() if _trap_share(argv) > 0))
    return {"algorithms": out, "exactRandom": ppo_args.exact_opponent_epsilon, "trapRandom": trap_args.trap_epsilon,
            "anchors": [name for name in ANCHORS if name.startswith("ab")]}


def _schedule() -> dict:
    model_free = [a for a in matrix.EXACT_GUIDED if a in matrix.MODEL_FREE]
    search_side = [a for a in matrix.EXACT_GUIDED if a in matrix.SEARCH]
    mf_args = {a: _args(a) for a in model_free}
    sr_args = {a: _args(a) for a in search_side}
    first, second = mf_args[model_free[0]], sr_args[search_side[0]]
    for args in mf_args.values():
        assert (args.steps_per_role, args.phase_steps, args.horizon) == (first.steps_per_role, first.phase_steps, first.horizon)
    for args in sr_args.values():
        assert (args.steps_per_role, args.sims, args.checkpoint_steps) == (second.steps_per_role, second.sims, second.checkpoint_steps)
    return {
        "seeds": list(matrix.SEEDS),
        "modelFree": {"algorithms": [{"name": DISPLAY_NAMES[a], "learningRate": mf_args[a].lr or cotrain.DEFAULT_LR[a]} for a in model_free],
                      "stepsPerRole": first.steps_per_role, "phaseSteps": first.phase_steps,
                      "phases": first.steps_per_role // first.phase_steps, "order": list(cotrain.ROLES), "horizon": first.horizon},
        "search": {"algorithms": [{"name": DISPLAY_NAMES[a], "learningRate": sr_args[a].lr} for a in search_side],
                   "stepsPerRole": second.steps_per_role, "sims": second.sims, "checkpointSteps": second.checkpoint_steps,
                   "checkpoints": second.steps_per_role // second.checkpoint_steps},
    }


def _candidates() -> dict:
    """Which candidate settings of ``ops.candidate_intervals`` passed the inclusion rule, as the tracked file records them."""
    stored = json.loads((ROOT / CANDIDATES_JSON).read_text())
    out = [{"id": c["id"], "label": c["label"], "algorithm": DISPLAY_NAMES[c["algorithm"]], "included": c["included"]}
           for c in stored["candidates"]]
    return {"seeds": stored["seeds"], "rule": stored["rule"], "candidates": out}


def _exact_training() -> dict:
    """How the published opponents were trained: where the exact score comes from, who sees the board turned and mirrored, who each
    algorithm trained against, the budgets and which candidate settings passed."""
    return {"source": _source(), "symmetry": _symmetry(), "opponents": _opponents(), "schedule": _schedule(), "candidates": _candidates()}


def untrained_alphazero() -> AlphaZero:
    """A competitive AlphaZero whose network output layers are zero: uniform move priors and a zero residual, so
    the search knows the rules, the placement credit and the board score and nothing else."""
    agent = AlphaZero(reward="competitive")
    with torch.no_grad():
        for layer in (agent.net.policy_head, agent.net.value_head[-1]):
            layer.weight.zero_()
            layer.bias.zero_()
    return agent


def _ranked(children: dict) -> list[tuple[int, search.Node]]:
    """Visited children, most visited first and the lowest action id first among equals."""
    return sorted(((action, child) for action, child in children.items() if child.visits),
                  key=lambda item: (-item[1].visits, item[0]))


def _searched(state, model, sims: int, c_puct: float) -> search.Node:
    return search.search_tree(state, model, sims, c_puct, np.random.default_rng(0))


def _search(model, sims: int, c_puct: float) -> dict:
    state = replay(RUNNING)
    root = _searched(state, model, sims, c_puct)
    ranked = _ranked(root.children)
    best_action, best = ranked[0]

    def edge(action, child):
        return {"action": action, "prior": child.prior, "visits": child.visits,
                "q": child.reward - child.value_sum / child.visits}

    return {"actions": RUNNING, "sims": sims, "legal": len(root.legal), "rootValue": root.value_sum / root.visits,
            "children": [edge(a, c) for a, c in ranked], "best": best_action,
            "replies": [edge(a, c) for a, c in _ranked(best.children or {})], "marks": marks(state)}


def _muzero(model, sims: int, c_puct: float, unroll: int) -> dict:
    """One training stretch of ``unroll`` plies from the running example, each move the untrained search's choice: the real moves
    whose positions MuZero learns to predict inside its own picture of the board."""
    state = replay(RUNNING)
    plies = []
    for _ in range(unroll):
        action = _ranked(_searched(state, model, sims, c_puct).children)[0][0]
        plies.append({"action": int(action), "mover": state.current})
        state = encoding.apply_encoded_action(state, action)
    return {"actions": RUNNING, "plies": plies}


def _policies() -> list[dict]:
    """What each published network prefers for the goat in the running example, under the legal mask."""
    import onnxruntime

    registry = json.loads((ROOT / "public/models/registry.json").read_text())
    enabled = json.loads((ROOT / "public/opponents.json").read_text())["enabled"]
    entries = {entry["algorithmId"]: entry for entry in registry["algorithms"]}
    state = replay(RUNNING)
    legal = encoding.get_legal_action_ids(state)
    observation = encoding.encode_state(state)[None, :].astype(np.float32)
    out = []
    for algorithm in enabled:
        metadata = entries.get(algorithm, {}).get("metadata", {})
        artifact = metadata.get("artifacts", {}).get("goat")
        if artifact is None:
            continue
        path = ROOT / "public/models" / artifact
        data = path.read_bytes()
        session = onnxruntime.InferenceSession(data, providers=["CPUExecutionProvider"])
        logits = session.run(["logits"], {"observation": observation})[0][0].astype(np.float64)
        chosen = logits[legal]
        probabilities = np.exp(chosen - chosen.max())
        probabilities /= probabilities.sum()
        out.append({"algorithmId": algorithm, "displayName": entries[algorithm]["displayName"],
                    "checksum": hashlib.sha256(data).hexdigest(),
                    "probabilities": {str(a): float(p) for a, p in zip(legal, probabilities)},
                    "pick": int(legal[int(np.argmax(chosen))])})
    return out


COST_JSON = "results/compute/cost.json"
GOAT_SAFETY_JSON = "results/exact-guided/goat-safety.json"
GOAT_LESSONS_JSON = "results/exact-guided/goat-lesson2.json"
TIGER_LESSONS_JSON = "results/exact-guided/tiger-lesson1.json"
HEAD_TO_HEAD_JSON = "results/exact-guided/head-to-head.json"
REGISTRY_JSON = "public/models/registry.json"
ANCHOR_FIT_JSON = "results/anchors.jsonl.fit.json"
ARMS = ("competitive", "exact-guided")
ROLES = ("goat", "tiger")
RESULT_ALGORITHMS = ("ppo", "a2c", "alphazero", "muzero")
MODEL_FREE_BASELINE = ("ppo", "a2c")


def _tracked(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def _cost_arm(cost: dict, arm: str) -> dict:
    block = cost["arms"][arm]
    assert block["status"] == "complete" and not block["problems"], f"{arm} cost data is incomplete: {block['problems']}"
    return block["algorithms"]


def _anchors(fit: dict) -> list[dict]:
    """The fixed reference opponents, weakest first: random moves, then alpha-beta looking 1 to 6 moves ahead."""
    assert fit["ratings"]["random"] == 0.0, "the ladder's zero is random play"
    out = []
    for name in ANCHORS:
        low, high = fit["ci95"][name]
        out.append({"id": name, "depth": int(name[2:]) if name.startswith("ab") else 0, "rating": fit["ratings"][name],
                    "low": low, "high": high})
    return out


def _seed_points(role_block: dict) -> list[dict]:
    strength = role_block["strength"]["per_seed"]
    training = role_block["training"]["per_seed"]
    return [{"seed": int(seed), "rating": strength[seed]["rating"], "cpuHours": training[seed]["cpu_hours"]}
            for seed in sorted(strength, key=int)]


def _published(entry: dict, role: str, anchors: list[dict], seeds: list[dict], goat_lessons: dict, tiger_lessons: dict) -> dict:
    """The rating the game shows for a published opponent, which is that network's own measured rating, and where it sits on the anchor ladder: the
    strongest anchor below it (passed), the weakest above it (next), and any anchor with exactly its rating (level). Both the goat and the tiger
    had short extra lessons after the arm's measurement, so the arm's rating of the same run (``armRating``) is kept beside each."""
    shown = entry["ratings"][role]
    own = entry["metadata"]["checkpointRatings"][role]
    assert shown == own, f"{entry['algorithmId']} {role}: the registry rating is not the published network's own rating"
    algorithm, seed = entry["algorithmId"], entry["metadata"]["training"]["seed"]
    arm = next(point["rating"] for point in seeds if point["seed"] == seed)
    if role == "goat":
        record = goat_lessons[algorithm]
        assert record["seed"] == seed and round(record["campaign_goat"]["finetuned"]["elo"]) == shown["elo"], f"{algorithm}: the goat-lessons file and the registry disagree"
        assert abs(record["campaign_goat"]["original"]["elo"] - arm) < 1, f"{algorithm}: the goat before its lesson is not the arm's run"
    else:
        record = tiger_lessons[algorithm]
        assert record["seed"] == seed and round(record["campaign_tiger"]["finetuned"]["elo"]) == shown["elo"], f"{algorithm}: the tiger-lessons file and the registry disagree"
        assert abs(record["campaign_tiger"]["original"]["elo"] - arm) < 1, f"{algorithm}: the tiger before its lesson is not the arm's run"
    below = [a for a in anchors if a["rating"] < shown["elo"]]
    above = [a for a in anchors if a["rating"] > shown["elo"]]
    return {"shown": shown["elo"], "low": shown["lo"], "high": shown["hi"], "armRating": arm, "extraLesson": True,
            "passed": below[-1]["id"] if below else None, "next": above[0]["id"] if above else None,
            "level": [a["id"] for a in anchors if a["rating"] == shown["elo"]]}


def _strength() -> dict:
    """Every run's final rating on the anchor ladder, both arms, with the middle value, and the published opponents."""
    cost, registry, fit = _tracked(COST_JSON), _tracked(REGISTRY_JSON), _tracked(ANCHOR_FIT_JSON)
    anchors = _anchors(fit)
    arms = {arm: _cost_arm(cost, arm) for arm in ARMS}
    goat_lessons = _tracked(GOAT_LESSONS_JSON)["algorithms"]
    tiger_lessons = _tracked(TIGER_LESSONS_JSON)["algorithms"]
    entries = {entry["algorithmId"]: entry for entry in registry["algorithms"]}
    roles = {}
    for role in ROLES:
        rows = []
        for algorithm in RESULT_ALGORITHMS:
            row = {"algorithm": DISPLAY_NAMES[algorithm], "id": algorithm}
            for arm in ARMS:
                block = arms[arm][algorithm]["roles"][role]
                seeds = _seed_points(block)
                row[arm] = {"seeds": seeds, "median": block["strength"]["median"], "medianCpuHours": block["training"]["median"]["cpu_hours"]}
            published = entries[algorithm]
            seed = published["metadata"]["training"]["seed"]
            assert seed == arms["exact-guided"][algorithm]["representative_seed"], f"{algorithm}: the registry and the cost data publish different seeds"
            row["published"] = {"seed": seed, **_published(published, role, anchors, row["exact-guided"]["seeds"], goat_lessons, tiger_lessons)}
            low = min(point["rating"] for point in row["exact-guided"]["seeds"])
            high = max(point["rating"] for point in row["competitive"]["seeds"])
            row["change"] = row["exact-guided"]["median"] - row["competitive"]["median"]
            row["separated"] = low > high
            rows.append(row)
        roles[role] = rows
    return {"anchors": anchors, "roleOffset": float(fit["role_offset"]), "roles": roles}


def _interval(cell: dict) -> dict:
    return {"rating": cell["elo"], "low": cell["ci_lo"], "high": cell["ci_hi"]}


def _quality(cell: dict) -> dict:
    """A class-drop rate in percent of graded moves, with the half-width of its 95% interval in points."""
    return {"drop": cell["drop"], "half": cell["half"]}


def _exact_games(cell: dict) -> dict:
    """A goat's games against the exact-score tiger: its mean score, its losses and the lost games whose first result-losing move allowed a fork."""
    return {"score": cell["score"], "losses": cell["losses"], "forks": cell["first_blunders"]["kind"].get("fork", 0)}


def _goat_safety() -> dict:
    """The two short extra lessons of the published goats, from the tracked ``goat-safety.json`` (lesson 1: not leaving goats to be captured) and
    ``goat-lesson2.json`` (lesson 2: avoiding the tiger's double threats). For each algorithm: lesson 1's hang rates before and after against the
    capture-first tiger and the strongest tigers; the goat's rating under the campaign's protocol before the lessons, after lesson 1 and as published,
    with the one-ply rule's rating as a reference; the goat's move quality at the same three points and the published tiger's (the original
    network); lesson 2's games against the exact-score tiger before and after; which lesson-2 network was published and whether the rule or the
    user's decision accepted it; and each lesson's CPU time."""
    first, second = _tracked(GOAT_SAFETY_JSON)["algorithms"], _tracked(GOAT_LESSONS_JSON)["algorithms"]
    tigers = _tracked(TIGER_LESSONS_JSON)["algorithms"]
    rows = []
    for algorithm in RESULT_ALGORITHMS:
        e, s, t = first[algorithm], second[algorithm], tigers[algorithm]
        assert e["acceptance"]["as_published"]["accepted"], f"{algorithm}: the lesson-1 goat did not pass its rule"
        assert s["published"]["tiger"]["network"] == "original", f"{algorithm}: goat lesson 2 did not carry the original tiger"
        assert t["evaluation"]["passed"], f"{algorithm}: tiger lesson 1 did not pass its rule"
        assert t["base"]["goat_sha256"] == s["published"]["goat"]["sha256"], f"{algorithm}: tiger lesson 1 did not keep the lesson-2 goat"
        assert s["lesson1"]["goat_sha256"] == e["published"]["goat"]["sha256"], f"{algorithm}: lesson 2 did not start from lesson 1's goat"
        assert abs(s["campaign_goat"]["lesson1"]["elo"] - e["campaign_goat"]["finetuned"]["elo"]) < 0.5, f"{algorithm}: lesson 1's rating does not reproduce"
        assert s["decision"].get("failed", []) in ([], ["c"]), f"{algorithm}: the page explains only a decision on the hang condition"
        assert abs(s["class_drop_goat"]["lesson1"]["drop"] - e["class_drop_goat"]["finetuned"]["drop"]) < 0.05, f"{algorithm}: lesson 1's move quality does not reproduce"
        campaign = e["campaign_goat"]
        exact = s["exact_tiger"]
        hours = {"first": e["finetune"]["cpu_seconds"]["total"] / 3600, "second": s["cpu_seconds"] / 3600}
        rows.append({
            "id": algorithm, "algorithm": DISPLAY_NAMES[algorithm], "seed": e["seed"],
            "hangs": {"capture": {"before": e["hangs"]["capture"]["before"], "after": e["hangs"]["capture"]["after"]},
                      "strongest": {"before": e["hangs"]["strongest"]["before"], "after": e["hangs"]["strongest"]["after"]}},
            "elo": {"before": _interval(campaign["original"]), "lesson1": _interval(campaign["finetuned"]),
                    "after": _interval(s["campaign_goat"]["finetuned"]), "rule": _interval(campaign["rule"])},
            "quality": {"goatBefore": _quality(e["class_drop_goat"]["original"]), "goatLesson1": _quality(e["class_drop_goat"]["finetuned"]),
                        "goatAfter": _quality(s["class_drop_goat"]["published"]),
                        "tigerBefore": _quality(t["class_drop_tiger"]["original"]), "tiger": _quality(t["class_drop_tiger"]["published"])},
            "exact": {"games": exact["published"]["wins"] + exact["published"]["draws"] + exact["published"]["losses"],
                      "before": _exact_games(exact["lesson1"]), "after": _exact_games(exact["published"])},
            "second": {"network": s["decision"]["published"], "byRule": s["decision"]["by"] == "the rule",
                       "hangs": {"before": s["hangs"]["strongest"]["before"], "after": s["hangs"]["strongest"]["after"]}},
            "lessonHours": hours,
            "cpuHours": hours["first"] + hours["second"],
        })
    return {"algorithms": rows, "strongest": ["ab5", "ab6", "exact", "az-net"]}


def _tiger_lesson() -> dict:
    """The short extra lesson of the published tigers, from the tracked ``tiger-lesson1.json``."""
    tigers = _tracked(TIGER_LESSONS_JSON)["algorithms"]
    rows = []
    for algorithm in RESULT_ALGORITHMS:
        t = tigers[algorithm]
        assert t["evaluation"]["passed"], f"{algorithm}: tiger lesson 1 did not pass its rule"
        hl = t["headline_az_goat"]
        rule_c = t["evaluation"]["rule"]["c"]
        rows.append({
            "id": algorithm, "algorithm": DISPLAY_NAMES[algorithm], "seed": t["seed"],
            "elo": {"before": _interval(t["campaign_tiger"]["original"]), "after": _interval(t["campaign_tiger"]["finetuned"])},
            "quality": {"before": _quality(t["class_drop_tiger"]["original"]), "after": _quality(t["class_drop_tiger"]["published"])},
            "headline": {
                "games": hl["published"]["wins"] + hl["published"]["draws"] + hl["published"]["losses"],
                "before": {"score": hl["original"]["score"], "wins": hl["original"]["wins"], "losses": hl["original"]["losses"],
                           "trapped": hl["original"]["first_blunders"]["kind"].get("trapped_1ply", 0)},
                "after": {"score": hl["published"]["score"], "wins": hl["published"]["wins"], "losses": hl["published"]["losses"],
                          "trapped": hl["published"]["first_blunders"]["kind"].get("trapped_1ply", 0)},
            },
            "strongScore": {"before": rule_c["strong_paired"]["before"], "after": rule_c["strong_paired"]["after"]},
            "cpuHours": t["cpu_seconds"] / 3600,
        })
    return {"algorithms": rows}


def _head_to_head() -> dict:
    """4x4 head-to-head matrix of the four published goats against the four published tigers."""
    h2h = _tracked(HEAD_TO_HEAD_JSON)
    goats = _tracked(GOAT_LESSONS_JSON)["algorithms"]
    tigers = _tracked(TIGER_LESSONS_JSON)["algorithms"]
    for algo in RESULT_ALGORITHMS:
        assert h2h["checkpoints_sha256"][algo]["goat"] == goats[algo]["published"]["goat"]["sha256"], f"{algo}: head-to-head goat hash mismatch"
        assert h2h["checkpoints_sha256"][algo]["tiger"] == tigers[algo]["published"]["tiger"]["sha256"], f"{algo}: head-to-head tiger hash mismatch"
    rows = []
    for g in RESULT_ALGORITHMS:
        cells = []
        for t in RESULT_ALGORITHMS:
            c = h2h["matrix"][g][t]
            cells.append({
                "tigerId": t, "tiger": DISPLAY_NAMES[t], "games": c["games"],
                "goatWins": c["goat_wins"], "draws": c["draws"], "tigerWins": c["tiger_wins"],
                "goatScore": c["goat_score"], "tigerScore": c["tiger_score"],
            })
        rows.append({"goatId": g, "goat": DISPLAY_NAMES[g], "cells": cells,
                     "meanScore": sum(c["goatScore"] for c in cells) / len(cells)})
    return {
        "gamesPerCell": h2h["protocol"]["games_per_cell"],
        "openingPlies": h2h["protocol"]["opening_plies"],
        "maxPlies": h2h["protocol"]["max_plies"],
        "algorithms": [{"id": a, "name": DISPLAY_NAMES[a]} for a in RESULT_ALGORITHMS],
        "rows": rows,
    }


def _training_row(algorithm: str, arms: dict[str, dict]) -> dict:
    work = arms["exact-guided"][algorithm]["work_per_decision"]
    row = {"algorithm": DISPLAY_NAMES[algorithm], "id": algorithm,
           "work": {"networkEvaluations": work["network_evaluations"], "simulations": work["simulations"]}}
    for arm in ARMS:
        baseline = statistics.fmean(arms[arm][name]["chain"]["median"]["cpu_hours"] for name in MODEL_FREE_BASELINE)
        hours = arms[arm][algorithm]["chain"]["median"]["cpu_hours"]
        row[arm] = {"cpuHours": hours, "baselineHours": baseline, "ratio": hours / baseline}
    return row


def _play_row(algorithm: str, block: dict) -> dict:
    roles, searches = {}, {}
    for role in ROLES:
        play = block["roles"][role]["play_time"]
        roles[role] = {"parameters": play["parameters"], "multiplyAdds": play["multiply_adds_per_move"],
                       "publishedMs": play["latency"]["median_ms"]}
        searches[role] = play.get("with_training_search")
    first = roles[ROLES[0]]
    assert all(roles[role]["parameters"] == first["parameters"] and roles[role]["multiplyAdds"] == first["multiplyAdds"] for role in ROLES)
    search = searches[ROLES[0]]
    assert all(searches[role] == search for role in ROLES)
    return {"algorithm": DISPLAY_NAMES[algorithm], "id": algorithm, "parameters": first["parameters"], "multiplyAdds": first["multiplyAdds"],
            "tries": search["simulations"] if search else None,
            "searchMultiplyAdds": search["multiply_adds_per_move"] if search else None,
            "searchFactor": search["multiply_adds_per_move"] / first["multiplyAdds"] if search else None,
            "roles": roles}


def _one_time(cost: dict) -> dict:
    block = cost["arms"]["exact-guided"]["one_time_costs"]
    book, fitting = block["tablebase_build"], block["value_fit"]
    return {"answerBook": {"wallSeconds": book["wall_seconds"], "cpuSeconds": book["cpu_seconds"], "threads": book["threads"]},
            "valueFit": {"wallSeconds": fitting["total_seconds"], "threads": fitting["torch_threads"], "cpuRecorded": False}}


def _cost_summary(training: list[dict], roles: dict) -> dict:
    """What each algorithm's strength cost: its middle rating (Elo above the random player, which is rated 0) per CPU hour of
    that role's share, and the strongest algorithm of each arm and role."""
    per_hour = {}
    for arm in ARMS:
        per_hour[arm] = {}
        for role in ROLES:
            rows = [{"algorithm": row["algorithm"], "id": row["id"], "eloPerHour": row[arm]["median"] / row[arm]["medianCpuHours"]}
                    for row in roles[role]]
            per_hour[arm][role] = sorted(rows, key=lambda r: -r["eloPerHour"])
    strongest = {}
    for arm in ARMS:
        strongest[arm] = {}
        for role in ROLES:
            top = max(roles[role], key=lambda row: row[arm]["median"])
            best = next(r for r in roles[role] if r["id"] == per_hour[arm][role][0]["id"])
            # The guide prints whole Elo points, so the gap over the best-for-its-time algorithm is taken from the rounded scores
            # (half up, as JavaScript's Math.round does) and always agrees with the two scores shown.
            shown = lambda value: math.floor(value + 0.5)
            strongest[arm][role] = {"algorithm": top["algorithm"], "id": top["id"], "median": top[arm]["median"],
                                    "cpuHours": top[arm]["medianCpuHours"],
                                    "eloOverBestPerHour": shown(top[arm]["median"]) - shown(best[arm]["median"])}
    totals = {arm: sum(row[arm]["cpuHours"] for row in training) for arm in ARMS}
    return {"perHour": per_hour, "strongest": strongest, "totalCpuHours": totals}


def _cost() -> dict:
    """Training cost per algorithm, the cost of one move in the browser, and the exact-guided arm's one-time costs."""
    cost = _tracked(COST_JSON)
    arms = {arm: _cost_arm(cost, arm) for arm in ARMS}
    training = [_training_row(algorithm, arms) for algorithm in RESULT_ALGORITHMS]
    roles = _strength()["roles"]
    play = [_play_row(algorithm, arms["exact-guided"][algorithm]) for algorithm in RESULT_ALGORITHMS]
    machine = cost["machine_for_latency"]
    return {"training": training, "play": play,
            "machine": {"cpu": machine["cpu_model"], "threads": machine["threads_used"], "onnxruntime": machine["onnxruntime"],
                        "positions": cost["latency_positions"]["per_role"]},
            "oneTime": _one_time(cost), "summary": _cost_summary(training, roles)}


def _config() -> dict:
    """The settings the algorithm cards and the comparison table name, from the exact-guided chains' own command lines and the learners' defaults."""
    model_free = {a: _args(a) for a in matrix.MODEL_FREE if a in matrix.EXACT_GUIDED}
    searching = {a: _args(a) for a in matrix.SEARCH if a in matrix.EXACT_GUIDED}
    ppo_args, search_args = model_free["ppo"], searching["alphazero"]
    assert all((args.hidden, args.horizon) == (ppo_args.hidden, ppo_args.horizon) for args in model_free.values())
    assert all((args.hidden, args.sims, args.random_frac) == (search_args.hidden, search_args.sims, search_args.random_frac) for args in searching.values())
    ppo_defaults = inspect.signature(ppo.PPO.__init__).parameters
    search_defaults = inspect.signature(AlphaZero.__init__).parameters
    assert inspect.signature(MuZero.__init__).parameters["temp_plies"].default == search_defaults["temp_plies"].default
    return {
        "observationSize": encoding.OBSERVATION_DIM,
        "actionCount": encoding.ACTION_COUNT,
        "horizon": ppo_args.horizon,
        "clip": ppo_defaults["clip"].default,
        "epochs": ppo_defaults["epochs"].default,
        "hidden": {"modelFree": ppo_args.hidden, "search": search_args.hidden},
        "sims": search_args.sims,
        "cPuct": search_args.c_puct,
        "unroll": searching["muzero"].unroll,
        "tempPlies": search_defaults["temp_plies"].default,
        "randomFraction": search_args.random_frac,
    }


def build_guide_data(exact: bool = True) -> dict:
    """Every number the Documentation page shows. ``exact=False`` leaves out ``exactTeaching`` and ``exactTraining``, which need the exact-score values."""
    config = _config()
    model = untrained_alphazero()._model
    sims, c_puct = config["sims"], config["cPuct"]
    data = {
        "config": config,
        "search": _search(model, sims, c_puct),
        "muzero": _muzero(model, sims, c_puct, config["unroll"]),
        "policies": _policies(),
        "strength": _strength(),
        "goatSafety": _goat_safety(),
        "tigerLesson": _tiger_lesson(),
        "headToHead": _head_to_head(),
        "cost": _cost(),
    }
    if exact:
        data["exactTeaching"] = _exact_teaching()
        data["exactTraining"] = _exact_training()
    return data


def _rounded(value):
    if isinstance(value, float):
        rounded = round(value, 6)
        return 0.0 if rounded == 0 else rounded
    if isinstance(value, dict):
        return {key: _rounded(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(item) for item in value]
    if isinstance(value, np.generic):
        return _rounded(value.item())
    return value


def dumps(data: dict) -> str:
    return json.dumps(_rounded(data), indent=1, sort_keys=True) + "\n"


def main() -> None:
    (ROOT / OUT).write_text(dumps(build_guide_data()))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
