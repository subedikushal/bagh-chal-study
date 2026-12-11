"""The Documentation page's numbers come from the training code; these tests keep them that way."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from training import cotrain, exact_score, exact_values, guide_data, placement, selfplay
from training.baghchal import encoding
from training.evaluation.anchors import ANCHORS
from training.pools import build_role_pool

ROOT = Path(__file__).resolve().parents[2]
# The exact-score blocks need the fitted values and the movement table (the placement search reads it).
HAS_VALUES = (ROOT / "results/exact-values/manifest.json").exists() and (ROOT / placement.DEFAULT_TABLE).exists()
needs_values = pytest.mark.skipif(not HAS_VALUES, reason="results/exact-values or the movement table is absent")


@pytest.fixture(scope="module")
def data():
    return guide_data.build_guide_data(exact=HAS_VALUES)


def test_guide_data_is_current(data):
    stored = json.loads((ROOT / guide_data.OUT).read_text())
    if not HAS_VALUES:
        stored.pop("exactTeaching", None)
        stored.pop("exactTraining", None)
    assert stored == json.loads(guide_data.dumps(data)), (
        "src/guide/guide-data.json is out of date with the training code or the published models: run `make guide-data`")


def test_search_blocks_and_marks_the_running_threat(data):
    search = data["search"]
    assert search["actions"] == guide_data.RUNNING
    assert search["best"] == 3
    assert sum(child["visits"] for child in search["children"]) == search["sims"] == data["config"]["sims"]
    visits = [child["visits"] for child in search["children"]]
    assert visits == sorted(visits, reverse=True)
    assert search["marks"] == guide_data.marks(guide_data.replay(guide_data.RUNNING))
    assert search["marks"]["jumps"] and search["marks"]["threatened"]


def test_muzero_stretch_is_legal_and_alternates_sides(data):
    plies = data["muzero"]["plies"]
    assert len(plies) == data["config"]["unroll"]
    state = guide_data.replay(data["muzero"]["actions"])
    for ply in plies:
        assert state.current == ply["mover"] and ply["action"] in encoding.get_legal_action_ids(state)
        state = encoding.apply_encoded_action(state, ply["action"])
    assert plies[0]["action"] == data["search"]["best"]


def test_config_is_the_exact_guided_chains_own(data):
    from ops import matrix

    config = data["config"]
    for algorithm in matrix.EXACT_GUIDED:
        args = guide_data._args(algorithm)
        assert args.hidden == config["hidden"]["search" if algorithm in matrix.SEARCH else "modelFree"]
        if algorithm in matrix.SEARCH:
            assert args.sims == config["sims"] == 40 and args.random_frac == config["randomFraction"]
        else:
            assert args.horizon == config["horizon"]
    assert (config["observationSize"], config["actionCount"]) == (encoding.OBSERVATION_DIM, encoding.ACTION_COUNT) == (54, 650)


def test_policies_match_registry_checksums(data):
    registry = json.loads((ROOT / "public/models/registry.json").read_text())
    published = {entry["algorithmId"]: entry for entry in registry["algorithms"]}
    for policy in data["policies"]:
        entry = published[policy["algorithmId"]]
        path = ROOT / "public/models" / entry["metadata"]["artifacts"]["goat"]
        assert policy["checksum"] == entry["metadata"]["checksums"]["goat"] == hashlib.sha256(path.read_bytes()).hexdigest()
        probabilities = policy["probabilities"]
        assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-4)
        assert policy["pick"] == int(max(probabilities, key=lambda a: (probabilities[a], -int(a))))


@needs_values
def test_exact_teaching_matches_the_score(data):
    teaching = data["exactTeaching"]
    state = guide_data.replay(teaching["actions"])
    assert state.current == teaching["mover"] == "goat"
    score = exact_score.shared()
    legal = encoding.get_legal_action_ids(state)
    mask = encoding.get_legal_action_mask(state)
    taught = score.best_set(state, mask, teaching["settings"]["margin"])
    assert [move["action"] for move in teaching["moves"]] == [int(a) for a in legal]
    assert any(move["taught"] for move in teaching["moves"])
    for move in teaching["moves"]:
        child = encoding.apply_encoded_action(state, move["action"])
        assert move["taught"] == bool(taught[move["action"]])
        assert move["result"] == guide_data.RESULTS[score.result_class(child)]
        assert move["score"] == pytest.approx(score(child), abs=5e-4)
    best = max(move["score"] for move in teaching["moves"])
    assert all(move["score"] >= best - teaching["settings"]["margin"] - 1e-3 for move in teaching["moves"] if move["taught"])


@needs_values
def test_exact_teaching_settings_come_from_the_arm(data):
    settings = data["exactTeaching"]["settings"]
    assert settings["margin"] == 0.02 and settings["exactFrom"] == exact_values.EXACT_FROM
    assert settings["opponentShare"] == 0.25 and settings["opponentRandom"] == 0.1
    assert settings["trapShare"] == 0.25 and settings["trapRandom"] == 0.1


@needs_values
def test_exact_teaching_names_the_algorithms_from_the_arm(data):
    from ops import matrix

    algorithms = data["exactTeaching"]["algorithms"]
    names = {"ppo": "PPO", "a2c": "A2C", "alphazero": "AlphaZero", "muzero": "MuZero"}
    for key, flag in (("taught", "--teaching-oracle"), ("opponent", "--exact-opponent-weight"), ("trap", "--trap-frac")):
        assert algorithms[key] == [names[a] for a, argv in matrix.EXACT_GUIDED.items() if flag in argv]
    assert algorithms["neither"] == [names[a] for a, argv in matrix.EXACT_GUIDED.items()
                                     if "--exact-opponent-weight" not in argv and "--trap-frac" not in argv]
    assert algorithms["shaped"] == ["PPO", "A2C"] and algorithms["searchValue"] == ["AlphaZero", "MuZero"]


NAMES = {"ppo": "PPO", "a2c": "A2C", "alphazero": "AlphaZero", "muzero": "MuZero"}


def _argv(algorithm):
    from ops import matrix

    return matrix.EXACT_GUIDED[algorithm]


def _flag(algorithm, name):
    argv = _argv(algorithm)
    return argv[argv.index(name) + 1]


@needs_values
def test_layer_agreement_equals_the_manifest(data):
    manifest = json.loads((ROOT / "results/exact-values/manifest.json").read_text())
    layers = data["exactTraining"]["source"]["layers"]
    assert [layer["layer"] for layer in layers] == list(range(exact_values.EXACT_FROM))
    for layer in layers:
        entry = manifest["layers"][str(layer["layer"])]
        assert layer["agreement"] == pytest.approx(entry["holdout_sign_agree"], abs=1e-6)
        assert layer["positions"] == entry["n"] and layer["source"] == entry["source"]


@needs_values
def test_symmetry_settings_come_from_the_arm(data):
    symmetry = data["exactTraining"]["symmetry"]
    from ops import matrix

    assert symmetry["symmetricTeaching"] == [NAMES[a] for a, argv in matrix.EXACT_GUIDED.items() if "--teaching-symmetric" in argv]
    assert symmetry["symmetricTraining"] == [NAMES[a] for a, argv in matrix.EXACT_GUIDED.items() if "--symmetric-training" in argv]
    assert symmetry["symmetricTeaching"] == ["PPO", "A2C"] and symmetry["symmetricTraining"] == ["AlphaZero", "MuZero"]


@needs_values
def test_opponent_shares_sum_to_one_and_equal_the_pool_weights(data):
    from ops import matrix

    opponents = {row["algorithm"]: row for row in data["exactTraining"]["opponents"]["algorithms"]}
    assert list(opponents) == [NAMES[a] for a in matrix.EXACT_GUIDED]
    for row in opponents.values():
        assert sum(bar["share"] for bar in row["bars"]) == pytest.approx(1.0, abs=1e-9)
    weights = cotrain.parse_args(["--algorithm", "ppo", "--seed", "0", "--out", "unused"]).pool_weights
    exact = float(_flag("ppo", "--exact-opponent-weight"))
    for algorithm in ("ppo", "a2c"):
        bars = {bar["key"]: bar["share"] for bar in opponents[NAMES[algorithm]]["bars"]}
        assert bars["latest"] == pytest.approx(weights[0] * (1 - exact)) and bars["snapshot"] == pytest.approx(weights[1] * (1 - exact))
        assert bars["random"] == pytest.approx(weights[2] * (1 - exact)) and bars["exact"] == pytest.approx(exact)
        # the same split that the pool itself makes
        marker = object()
        pool = build_role_pool(object(), [object()], np.random.default_rng(0), tuple(weights), exact=marker, exact_weight=exact)
        assert [float(w) for w in pool.weights] == pytest.approx([bars["latest"], bars["snapshot"], bars["random"], bars["exact"]])
    default_random = selfplay.parse_args(["--algorithm", "alphazero", "--seed", "0", "--out", "unused"]).random_frac
    alphazero = {bar["key"]: bar["share"] for bar in opponents["AlphaZero"]["bars"]}
    assert alphazero["trap"] == pytest.approx(float(_flag("alphazero", "--trap-frac")))
    assert alphazero["random"] == pytest.approx(default_random)
    assert alphazero["self"] == pytest.approx(1 - default_random - alphazero["trap"])
    muzero = {bar["key"]: bar["share"] for bar in opponents["MuZero"]["bars"]}
    assert set(muzero) == {"self", "random"} and muzero["random"] == pytest.approx(default_random)
    assert muzero["self"] == pytest.approx(1 - default_random)
    assert data["exactTraining"]["opponents"]["exactRandom"] == float(_flag("ppo", "--exact-opponent-epsilon"))
    assert data["exactTraining"]["opponents"]["trapRandom"] == float(_flag("alphazero", "--trap-epsilon"))


@needs_values
def test_no_anchor_is_a_training_opponent(data):
    opponents = data["exactTraining"]["opponents"]
    assert opponents["anchors"] == [name for name in ANCHORS if name != "random"] == ["ab1", "ab2", "ab3", "ab4", "ab5", "ab6"]
    for row in opponents["algorithms"]:
        assert not {bar["key"] for bar in row["bars"]} & set(opponents["anchors"])
    from ops import matrix

    for algorithm in matrix.EXACT_GUIDED:
        argv = _argv(algorithm)
        assert "--anchor-depths" not in argv and "--anchor-weight" not in argv


@needs_values
def test_schedule_reads_the_matrix_and_the_command_lines(data):
    from ops import matrix

    schedule = data["exactTraining"]["schedule"]
    assert schedule["seeds"] == list(matrix.SEEDS) == list(range(100, 108))
    mf, search = schedule["modelFree"], schedule["search"]
    assert mf["stepsPerRole"] == matrix.STEPS_PER_ROLE["model_free"] and mf["phaseSteps"] == matrix.PHASE_STEPS
    assert mf["phases"] * mf["phaseSteps"] == mf["stepsPerRole"] and mf["order"] == ["goat", "tiger"]
    assert search["stepsPerRole"] == matrix.STEPS_PER_ROLE["search"] and search["checkpointSteps"] == matrix.SEARCH_CHECKPOINT_STEPS
    assert search["checkpoints"] * search["checkpointSteps"] == search["stepsPerRole"]
    assert search["sims"] == selfplay.parse_args(["--algorithm", "alphazero", "--seed", "0", "--out", "unused"]).sims
    assert {row["name"]: row["learningRate"] for row in search["algorithms"]} == {NAMES[a]: matrix.SEARCH_LR[a] for a in matrix.SEARCH}
    assert {row["name"]: row["learningRate"] for row in mf["algorithms"]} == {NAMES[a]: cotrain.DEFAULT_LR[a] for a in ("ppo", "a2c")}


def test_candidates_equal_the_tracked_file(data):
    if "exactTraining" not in data:
        pytest.skip("the exact-score blocks are absent")
    stored = json.loads((ROOT / "results/exact-guided/candidates.json").read_text())
    block = data["exactTraining"]["candidates"]
    assert block["seeds"] == stored["seeds"] and block["rule"] == stored["rule"]
    assert [c["id"] for c in block["candidates"]] == [c["id"] for c in stored["candidates"]]
    for shown, source in zip(block["candidates"], stored["candidates"]):
        assert (shown["algorithm"], shown["label"], shown["included"]) == (NAMES[source["algorithm"]], source["label"], source["included"])
    # the trap player of AlphaZero is the one candidate setting that passed the rule
    assert [c["id"] for c in block["candidates"] if c["included"]] == ["trap-selfplay-alphazero"]


# --- the result blocks: strength and cost -------------------------------------------------------------------------------

COST = json.loads((ROOT / "results/compute/cost.json").read_text())
REGISTRY = {e["algorithmId"]: e for e in json.loads((ROOT / "public/models/registry.json").read_text())["algorithms"]}
FIT = json.loads((ROOT / "results/anchors.jsonl.fit.json").read_text())
LEARNERS = ("ppo", "a2c", "alphazero", "muzero")
ARMS = ("competitive", "exact-guided")


def _cost_role(arm: str, algorithm: str, role: str) -> dict:
    return COST["arms"][arm]["algorithms"][algorithm]["roles"][role]


def test_anchors_equal_the_fit(data):
    anchors = data["strength"]["anchors"]
    assert [a["id"] for a in anchors] == list(ANCHORS)
    for anchor in anchors:
        assert anchor["rating"] == FIT["ratings"][anchor["id"]]
        assert [anchor["low"], anchor["high"]] == FIT["ci95"][anchor["id"]]
    assert anchors[0]["rating"] == 0 and [a["rating"] for a in anchors] == sorted(a["rating"] for a in anchors)


def test_every_seed_rating_and_median_equals_the_cost_file(data):
    for role in ("goat", "tiger"):
        rows = data["strength"]["roles"][role]
        assert [row["id"] for row in rows] == list(LEARNERS)
        for row in rows:
            for arm in ARMS:
                stored = _cost_role(arm, row["id"], role)
                block = row[arm]
                assert [p["seed"] for p in block["seeds"]] == list(range(100, 108))
                for point in block["seeds"]:
                    assert point["rating"] == stored["strength"]["per_seed"][str(point["seed"])]["rating"]
                    assert point["cpuHours"] == stored["training"]["per_seed"][str(point["seed"])]["cpu_hours"]
                assert block["median"] == stored["strength"]["median"] == pytest.approx(np.median([p["rating"] for p in block["seeds"]]))
                assert block["medianCpuHours"] == stored["training"]["median"]["cpu_hours"]
            assert row["change"] == pytest.approx(row["exact-guided"]["median"] - row["competitive"]["median"])
            worst = min(p["rating"] for p in row["exact-guided"]["seeds"])
            best = max(p["rating"] for p in row["competitive"]["seeds"])
            assert row["separated"] == (worst > best)


SAFETY = json.loads((ROOT / "results/exact-guided/goat-safety.json").read_text())["algorithms"]
LESSONS = json.loads((ROOT / "results/exact-guided/goat-lesson2.json").read_text())["algorithms"]
TIGER_LESSONS = json.loads((ROOT / "results/exact-guided/tiger-lesson1.json").read_text())["algorithms"]


def test_published_seeds_and_ratings_equal_the_registry(data):
    for role in ("goat", "tiger"):
        for row in data["strength"]["roles"][role]:
            entry = REGISTRY[row["id"]]
            published = row["published"]
            assert published["seed"] == entry["metadata"]["training"]["seed"]
            assert published["shown"] == entry["ratings"][role]["elo"] == entry["metadata"]["checkpointRatings"][role]["elo"]
            assert (published["low"], published["high"]) == (entry["ratings"][role]["lo"], entry["ratings"][role]["hi"])
            assert entry["ratings"][role] == entry["metadata"]["checkpointRatings"][role]
            # the arm's measurement of the same run is one of the plotted seeds
            seeds = {p["seed"]: p["rating"] for p in row["exact-guided"]["seeds"]}
            assert published["armRating"] == seeds[published["seed"]]
            if role == "tiger":
                assert published["extraLesson"] and published["shown"] == round(TIGER_LESSONS[row["id"]]["campaign_tiger"]["finetuned"]["elo"])
                assert abs(TIGER_LESSONS[row["id"]]["campaign_tiger"]["original"]["elo"] - published["armRating"]) < 1 and published["shown"] > published["armRating"]
            else:
                # the goat had the extra lessons: the game shows the published goat's campaign rating from the lesson-2 results file
                assert published["extraLesson"] and published["shown"] == round(LESSONS[row["id"]]["campaign_goat"]["finetuned"]["elo"])
                assert abs(SAFETY[row["id"]]["campaign_goat"]["original"]["elo"] - published["armRating"]) < 1 and published["shown"] > published["armRating"]


def test_published_opponents_sit_where_the_anchor_ladder_says(data):
    ladder = {a["id"]: a["rating"] for a in data["strength"]["anchors"]}
    for role in ("goat", "tiger"):
        for row in data["strength"]["roles"][role]:
            published = row["published"]
            if published["passed"]:
                assert ladder[published["passed"]] < published["shown"]
            if published["next"]:
                assert ladder[published["next"]] > published["shown"]
            for between in published["level"]:
                assert ladder[between] == published["shown"]
            if published["passed"] and published["next"]:
                names = list(ladder)
                assert names.index(published["next"]) - names.index(published["passed"]) == 1 + len(published["level"])


def test_goat_safety_block_equals_the_tracked_results_file(data):
    block = data["goatSafety"]
    assert [row["id"] for row in block["algorithms"]] == list(LEARNERS)
    for row in block["algorithms"]:
        stored, second = SAFETY[row["id"]], LESSONS[row["id"]]
        assert row["seed"] == stored["seed"] == second["seed"] == REGISTRY[row["id"]]["metadata"]["training"]["seed"]
        # lesson 2 started from lesson 1's goat, and its replay of lesson 1's rating reproduces it
        assert second["lesson1"]["goat_sha256"] == stored["published"]["goat"]["sha256"]
        assert abs(second["campaign_goat"]["lesson1"]["elo"] - stored["campaign_goat"]["finetuned"]["elo"]) < 0.5
        for key in ("capture", "strongest"):
            assert row["hangs"][key] == {"before": stored["hangs"][key]["before"], "after": stored["hangs"][key]["after"]}
            assert row["hangs"][key]["after"] < row["hangs"][key]["before"]
        for key, cell in (("before", stored["campaign_goat"]["original"]), ("lesson1", stored["campaign_goat"]["finetuned"]),
                          ("after", second["campaign_goat"]["finetuned"]), ("rule", stored["campaign_goat"]["rule"])):
            assert row["elo"][key] == {"rating": cell["elo"], "low": cell["ci_lo"], "high": cell["ci_hi"]}
        assert row["elo"]["after"]["rating"] > row["elo"]["lesson1"]["rating"] > row["elo"]["before"]["rating"]
        # move quality: the goat before the lessons, after the first and as published, and the tiger before its lesson and as published
        tiger_rec = TIGER_LESSONS[row["id"]]
        quality = {"goatBefore": stored["class_drop_goat"]["original"], "goatLesson1": stored["class_drop_goat"]["finetuned"],
                   "goatAfter": second["class_drop_goat"]["published"], "tigerBefore": tiger_rec["class_drop_tiger"]["original"],
                   "tiger": tiger_rec["class_drop_tiger"]["published"]}
        for key, cell in quality.items():
            assert row["quality"][key] == {"drop": cell["drop"], "half": cell["half"]}
        assert stored["published"]["tiger"]["network"] == second["published"]["tiger"]["network"] == "original"
        assert tiger_rec["evaluation"]["passed"] and tiger_rec["base"]["goat_sha256"] == second["published"]["goat"]["sha256"]
        # lesson 2's games against the exact-score tiger: the score rises, and the decision names the network that was published
        exact = second["exact_tiger"]
        assert row["exact"]["games"] == sum(exact["published"][k] for k in ("wins", "draws", "losses"))
        for key, source in (("before", "lesson1"), ("after", "published")):
            cell = exact[source]
            assert row["exact"][key] == {"score": cell["score"], "losses": cell["losses"], "forks": cell["first_blunders"]["kind"].get("fork", 0)}
        assert row["exact"]["after"]["score"] > row["exact"]["before"]["score"]
        assert row["second"] == {"network": second["decision"]["published"], "byRule": second["decision"]["by"] == "the rule",
                                 "hangs": {"before": second["hangs"]["strongest"]["before"], "after": second["hangs"]["strongest"]["after"]}}
        hours = {"first": stored["finetune"]["cpu_seconds"]["total"] / 3600, "second": second["cpu_seconds"] / 3600}
        assert row["lessonHours"] == pytest.approx(hours)
        assert row["cpuHours"] == pytest.approx(hours["first"] + hours["second"])
        # the goat shown in the game is the one this block describes
        assert REGISTRY[row["id"]]["ratings"]["goat"]["elo"] == round(row["elo"]["after"]["rating"])
    assert not set(block["strongest"]) & {"random", "ab1", "ab2", "ab3", "ab4"}
    for row in data["tigerLesson"]["algorithms"]:
        t = TIGER_LESSONS[row["id"]]
        assert row["elo"]["after"]["rating"] > row["elo"]["before"]["rating"]
        assert row["quality"]["after"]["drop"] < row["quality"]["before"]["drop"]
        assert row["headline"]["after"]["score"] > row["headline"]["before"]["score"]
        assert REGISTRY[row["id"]]["ratings"]["tiger"]["elo"] == round(row["elo"]["after"]["rating"])
    h2h = data["headToHead"]
    assert h2h["gamesPerCell"] == 200 and len(h2h["rows"]) == 4
    for row in h2h["rows"]:
        assert len(row["cells"]) == 4
        for cell in row["cells"]:
            assert cell["goatWins"] + cell["draws"] + cell["tigerWins"] == cell["games"]
            assert cell["goatScore"] + cell["tigerScore"] == pytest.approx(1.0, abs=1e-3)


def test_training_cost_ratios_equal_the_cost_file(data):
    rows = {row["id"]: row for row in data["cost"]["training"]}
    assert list(rows) == list(LEARNERS)
    for arm in ARMS:
        algorithms = COST["arms"][arm]["algorithms"]
        baseline = (algorithms["ppo"]["chain"]["median"]["cpu_hours"] + algorithms["a2c"]["chain"]["median"]["cpu_hours"]) / 2
        for algorithm in LEARNERS:
            hours = algorithms[algorithm]["chain"]["median"]["cpu_hours"]
            assert rows[algorithm][arm]["cpuHours"] == hours
            assert rows[algorithm][arm]["ratio"] == pytest.approx(hours / baseline)
    # one look for PPO and A2C, 40 tries for the searching learners
    for algorithm in LEARNERS:
        work = COST["arms"]["exact-guided"]["algorithms"][algorithm]["work_per_decision"]
        assert rows[algorithm]["work"] == {"networkEvaluations": work["network_evaluations"], "simulations": work["simulations"]}
    assert rows["ppo"]["work"]["simulations"] is None and rows["a2c"]["work"]["simulations"] is None
    assert rows["alphazero"]["work"]["simulations"] == rows["muzero"]["work"]["simulations"] == 40


def test_play_cost_equals_the_published_networks_measurements(data):
    for row in data["cost"]["play"]:
        for role in ("goat", "tiger"):
            stored = _cost_role("exact-guided", row["id"], role)["play_time"]
            assert "published" in stored["network"]
            assert row["roles"][role]["parameters"] == stored["parameters"]
            assert row["roles"][role]["multiplyAdds"] == stored["multiply_adds_per_move"]
            assert row["roles"][role]["publishedMs"] == stored["latency"]["median_ms"]
        search = _cost_role("exact-guided", row["id"], "goat")["play_time"].get("with_training_search")
        if search is None:
            assert row["searchMultiplyAdds"] is None and row["searchFactor"] is None and row["tries"] is None
        else:
            assert row["searchMultiplyAdds"] == search["multiply_adds_per_move"]
            assert row["searchFactor"] == pytest.approx(search["multiply_adds_per_move"] / row["multiplyAdds"])
            assert row["tries"] == search["simulations"] == 40
    machine = data["cost"]["machine"]
    assert machine["cpu"] == COST["machine_for_latency"]["cpu_model"]


def test_one_time_costs_equal_the_cost_file_and_say_what_was_not_recorded(data):
    stored = COST["arms"]["exact-guided"]["one_time_costs"]
    book, fit = data["cost"]["oneTime"]["answerBook"], data["cost"]["oneTime"]["valueFit"]
    assert (book["wallSeconds"], book["cpuSeconds"], book["threads"]) == (stored["tablebase_build"]["wall_seconds"], stored["tablebase_build"]["cpu_seconds"], stored["tablebase_build"]["threads"])
    assert fit["wallSeconds"] == stored["value_fit"]["total_seconds"]
    assert fit["threads"] == stored["value_fit"]["torch_threads"]
    assert fit["cpuRecorded"] is False and "processor time is not recorded" in stored["value_fit"]["note"]
    assert sum(layer["seconds"] for layer in stored["value_fit"]["layer_seconds"].values()) == pytest.approx(fit["wallSeconds"], abs=0.5)


def test_cost_summary_is_derived_from_the_ratings_and_hours(data):
    summary = data["cost"]["summary"]
    for arm in ARMS:
        for role in ("goat", "tiger"):
            expected = {a: _cost_role(arm, a, role)["strength"]["median"] / _cost_role(arm, a, role)["training"]["median"]["cpu_hours"] for a in LEARNERS}
            ranked = summary["perHour"][arm][role]
            assert [r["id"] for r in ranked] == sorted(expected, key=lambda a: -expected[a])
            for entry in ranked:
                assert entry["eloPerHour"] == pytest.approx(expected[entry["id"]])
            best = max(LEARNERS, key=lambda a: _cost_role(arm, a, role)["strength"]["median"])
            assert summary["strongest"][arm][role]["id"] == best
    for arm in ARMS:
        assert summary["totalCpuHours"][arm] == pytest.approx(sum(COST["arms"][arm]["algorithms"][a]["chain"]["median"]["cpu_hours"] for a in LEARNERS))
