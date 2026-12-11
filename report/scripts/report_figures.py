"""Every data figure, the generated board of the teacher figure, and every number of the report.

Run from the repository root:
    .venv/bin/python report/scripts/report_figures.py      (make report also builds report.pdf)

Inputs (all tracked): src/guide/guide-data.json (per-seed ratings and CPU hours of both arms, the anchor
ladder, the lessons and the teacher example), results/{competitive,exact-guided}/*/seed*/eval.jsonl (games against random
play), results/compute/cost.json (CPU hours per chain), results/exact-guided/candidates.json (the settings tried).
Outputs: report/figs/<name>.pdf and <name>.csv (the numbers drawn), report/generated/numbers.tex (\\V{key}
macros used by the text), report/generated/teacher_board.tex and candidates.tex.
"""
from __future__ import annotations

import csv
import glob
import json
import math
import statistics
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report"
FIGS, GEN = OUT / "figs", OUT / "generated"
GUIDE = json.loads((ROOT / "src/guide/guide-data.json").read_text())
COST = json.loads((ROOT / "results/compute/cost.json").read_text())

ALGS = [("ppo", "PPO"), ("a2c", "A2C"), ("alphazero", "AlphaZero"), ("muzero", "MuZero")]
ARMS = [("competitive", "without the solver"), ("exact-guided", "with the solver")]
ROLES = ("goat", "tiger")
TEXT_WIDTH = 6.5  # inches: article, 11 pt, 1 in margins

# One theme for every figure and diagram of the report, taken from the website's Documentation page (src/index.css,
# src/guide/guide.css, src/guide/results.ts): its text green-greys, grid colour and arm and role colours. Without the
# solver is the site's grey-green #6D786F, drawn as a light fill with that edge so the arms also differ in greyscale;
# with the solver is the site's green #16835C. Goats are #16835C and tigers #B8510F, as in the site's charts by role.
INK, MUTED, FAINT, GRID = "#283930", "#59685D", "#B9C0B3", "#E3E6DC"
GREEN, ORANGE, GREY_GREEN = "#16835C", "#B8510F", "#6D786F"


def tint(hex_color: str, share: float) -> str:
    """The colour mixed with white: share 1 keeps it, share 0 gives white."""
    rgb = [int(hex_color[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(255 - share * (255 - v)):02X}" for v in rgb)


ARM_STYLE = {"competitive": dict(facecolor=tint(GREY_GREEN, 0.28), edgecolor=GREY_GREEN, hatch=None),
             "exact-guided": dict(facecolor=GREEN, edgecolor=GREEN, hatch=None)}
ROLE_COLOR = {"goat": GREEN, "tiger": ORANGE}
ROLE_STYLE = {r: dict(facecolor=c, edgecolor=c, hatch=None) for r, c in ROLE_COLOR.items()}
# The lessons: each role in its own colour, lighter before and darker after.
STAGE_SHARE = {"before": 0.25, "lesson1": 0.6, "after": 1.0}


def stage_style(role: str, stage: str) -> dict:
    c = ROLE_COLOR[role]
    return dict(facecolor=tint(c, STAGE_SHARE[stage]), edgecolor=c, hatch=None)


REF = "#8B948B"

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120}


def t975(df: float) -> float:
    """Two-sided 95% Student-t quantile; linear in df between the tabulated integers."""
    lo = max(1, min(15, int(math.floor(df))))
    return T975[lo] + (T975[lo + 1] - T975[lo]) * (df - lo)


def mean_ci(values: list[float]) -> tuple[float, float, float]:
    m = statistics.fmean(values)
    h = t975(len(values) - 1) * statistics.stdev(values) / math.sqrt(len(values))
    return m, m - h, m + h


def welch(a: list[float], b: list[float]) -> tuple[float, float, float]:
    """Difference of means b - a with a Welch 95% interval."""
    va, vb = statistics.variance(a) / len(a), statistics.variance(b) / len(b)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    d = statistics.fmean(b) - statistics.fmean(a)
    h = t975(df) * math.sqrt(va + vb)
    return d, d - h, d + h


INTER_OTF = Path("/usr/share/fonts/opentype/inter")
FONT_CACHE = OUT / ".fonts"
FONT_FAMILY = "Inter TT"


def inter_truetype() -> None:
    """Register TrueType copies of Inter Regular and SemiBold with matplotlib, converting them once from the installed
    OpenType files (Inter is under the SIL Open Font License). Matplotlib embeds an OpenType (CFF) font under a TrueType
    descriptor, which PDF readers flag as a font-type mismatch; TrueType outlines embed cleanly."""
    from matplotlib import font_manager
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    FONT_CACHE.mkdir(exist_ok=True)
    for weight in ("Regular", "SemiBold"):
        ttf = FONT_CACHE / f"InterTT-{weight}.ttf"
        if not ttf.exists():
            font = TTFont(INTER_OTF / f"Inter-{weight}.otf")
            glyphs, order = font.getGlyphSet(), font.getGlyphOrder()
            quadratic = {}
            for name in order:
                pen = TTGlyphPen(glyphs)
                glyphs[name].draw(Cu2QuPen(pen, 1.0, reverse_direction=True))
                quadratic[name] = pen.glyph()
            font["loca"], font["glyf"] = newTable("loca"), newTable("glyf")
            font["glyf"].glyphOrder, font["glyf"].glyphs = order, quadratic
            del font["CFF "]
            for table in ("VORG", "CFF2"):
                if table in font:
                    del font[table]
            font["glyf"].compile(font)
            for name, glyph in quadratic.items():
                if hasattr(glyph, "xMin"):
                    font["hmtx"][name] = (font["hmtx"][name][0], glyph.xMin)
            maxp = font["maxp"] = newTable("maxp")
            maxp.tableVersion = 0x00010000
            for field in ("maxZones", "maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs",
                          "maxStackElements", "maxSizeOfInstructions", "maxComponentElements"):
                setattr(maxp, field, 1 if field == "maxZones" else 0)
            font["post"].formatType, font["post"].extraNames, font["post"].mapping = 2.0, [], {}
            font["post"].glyphOrder = order
            for record in font["name"].names:
                if record.nameID in (1, 16, 21):
                    record.string = FONT_FAMILY
                elif record.nameID == 4:
                    record.string = f"{FONT_FAMILY} {weight}"
                elif record.nameID == 6:
                    record.string = f"InterTT-{weight}"
            font.sfntVersion = "\000\001\000\000"
            font.save(ttf)
        font_manager.fontManager.addfont(str(ttf))


def style() -> None:
    inter_truetype()
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [FONT_FAMILY], "font.size": 8, "text.color": INK,
        "axes.labelsize": 8, "axes.labelcolor": MUTED, "axes.edgecolor": FAINT, "axes.linewidth": 0.8,
        "xtick.labelsize": 8, "ytick.labelsize": 7.5, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK, "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 3,
        "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "grid.linewidth": 0.6, "grid.color": GRID,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "figure.dpi": 150})


def save(fig, name: str, rows: list[dict], width: float) -> None:
    """Write figs/<name>.pdf at exactly `width` inches and figs/<name>.csv with the numbers drawn."""
    pad = mpl.rcParams["savefig.pad_inches"]
    for _ in range(8):
        fig.canvas.draw()
        actual = fig.get_tightbbox(fig.canvas.get_renderer()).width + 2 * pad
        if abs(actual - width) < 0.004:
            break
        fig.set_figwidth(fig.get_figwidth() + width - actual)
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", metadata={"CreationDate": None})  # no timestamp, so a rebuild gives the same bytes
    plt.close(fig)
    with open(FIGS / f"{name}.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


LABEL_BOX = dict(boxstyle="square,pad=0.12", facecolor="white", edgecolor="none")


def bar(ax, x, height, width, style_, err=None, *, value=None, color=INK, fmt="{:,.0f}", offset=None):
    """One bar with its interval whisker and, if `value` is given, the value written above the whisker."""
    kw = dict(style_)
    ax.bar(x, height, width * 0.9, linewidth=0.8, zorder=2, **kw)
    top = height
    if err is not None:
        lo, hi = err
        ax.errorbar(x, height, yerr=[[max(0.0, height - lo)], [max(0.0, hi - height)]], fmt="none", ecolor=INK,
                    elinewidth=0.7, capsize=1.8, capthick=0.7, zorder=3)
        top = max(height, hi)
    if value is not None:
        pad = offset if offset is not None else 0.012 * ax.get_ylim()[1]
        ax.text(x, top + pad, fmt.format(value), ha="center", va="bottom", fontsize=6.8, color=color, zorder=5,
                fontweight="semibold", bbox=LABEL_BOX)


def ref_line(ax, y, label, x_right, *, va="center"):
    ax.axhline(y, color=REF, lw=0.7, ls=(0, (3, 3)), zorder=1)
    ax.text(x_right, y, label, color=MUTED, fontsize=7, ha="left", va=va, clip_on=False)


def frame(ax, *, ylim, ylabel=None, groups=None):
    """Theme axes: light horizontal grid, no left spine, category labels in ink."""
    ax.set_ylim(*ylim)
    ax.yaxis.grid(True, zorder=0)
    ax.set_axisbelow(True)
    if groups:
        ax.set_xticks(range(len(groups)), groups)
        ax.set_xlim(-0.6, len(groups) - 0.4)
    if ylabel:
        ax.set_ylabel(ylabel)


def title(ax, text):
    ax.text(0.0, 1.03, text, transform=ax.transAxes, fontweight="semibold", color=INK, ha="left", va="bottom", fontsize=8.5)


def legend(fig, items, *, y=1.06, ncol=None):
    handles = [Patch(linewidth=0.8, label=label, **st) for st, label in items]
    fig.legend(handles=handles, loc="upper center", ncol=ncol or len(items), bbox_to_anchor=(0.5, y), handlelength=1.4,
               handleheight=0.9, handletextpad=0.5, columnspacing=1.8)


# ----------------------------------------------------------------------------------------------------------------------
# Data

ANCHORS = {a["id"]: a["rating"] for a in GUIDE["strength"]["anchors"]}


def seeds(arm: str, alg: str, role: str) -> list[float]:
    row = next(r for r in GUIDE["strength"]["roles"][role] if r["id"] == alg)
    return [s["rating"] for s in sorted(row[arm]["seeds"], key=lambda s: s["seed"])]


def chain_hours(arm: str, alg: str) -> list[float]:
    per_seed = COST["arms"][arm]["algorithms"][alg]["chain"]["per_seed"]
    return [per_seed[k]["cpu_hours"] for k in sorted(per_seed)]


def random_rate(arm: str, alg: str, role: str) -> tuple[int, int]:
    wins = games = 0
    for f in sorted(glob.glob(str(ROOT / f"results/{arm}/{alg}/seed*/eval.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            if r["opponent"] == "random" and r["role"] == role and r["mode"] == "greedy":
                wins += r["wins"]
                games += r["games"]
    return wins, games


NUM: dict[str, str] = {}


def num(key: str, value, digits: int = 0) -> None:
    if isinstance(value, str):
        NUM[key] = value
    else:
        text = f"{value:,.{digits}f}"
        NUM[key] = text.replace("-", "\\textminus{}", 1) if text.startswith("-") else text


def numbers() -> None:
    for k, v in ANCHORS.items():
        num(f"anchor:{k}", v)
    for role in ROLES:
        for arm, _ in ARMS:
            means = {}
            for alg, _ in ALGS:
                r = seeds(arm, alg, role)
                m, lo, hi = mean_ci(r)
                means[alg] = m
                for k, v in (("mean", m), ("lo", lo), ("hi", hi), ("min", min(r)), ("max", max(r))):
                    num(f"{arm}:{alg}:{role}:{k}", v)
            num(f"spread:{arm}:{role}", max(means.values()) - min(means.values()))
        for alg, _ in ALGS:
            d, lo, hi = welch(seeds("competitive", alg, role), seeds("exact-guided", alg, role))
            num(f"gain:{alg}:{role}", d)
            num(f"gain:{alg}:{role}:lo", lo)
            num(f"gain:{alg}:{role}:hi", hi)
            sep = min(seeds("exact-guided", alg, role)) > max(seeds("competitive", alg, role))
            assert sep, f"{alg} {role}: the arms overlap"
    gains = [float(NUM[f"gain:{a}:{r}"].replace(",", "")) for a, _ in ALGS for r in ROLES]
    num("gain:min", min(gains))
    num("gain:max", max(gains))
    for role in ROLES:
        g = [float(NUM[f"gain:{a}:{role}"].replace(",", "")) for a, _ in ALGS]
        num(f"gain:{role}:min", min(g))
        num(f"gain:{role}:max", max(g))
    num("separation:odds", math.comb(16, 8))
    # The solver's effect against the algorithm's effect, per role: the mean gain over the four algorithms, and the gap
    # between the best and the worst algorithm when each algorithm's mean is averaged over the two arms.
    for role in ROLES:
        g = [float(NUM[f"gain:{a}:{role}"].replace(",", "")) for a, _ in ALGS]
        num(f"effect:arm:{role}", statistics.fmean(g))
        both = [statistics.fmean([mean_ci(seeds(arm, a, role))[0] for arm, _ in ARMS]) for a, _ in ALGS]
        num(f"effect:alg:{role}", max(both) - min(both))
    for arm, _ in ARMS:
        all_hours = 0.0
        for alg, _ in ALGS:
            h = chain_hours(arm, alg)
            all_hours += sum(h)
            num(f"cpu:{arm}:{alg}:median", statistics.median(h), 2)
            num(f"cpu:{arm}:{alg}:min", min(h), 2)
            num(f"cpu:{arm}:{alg}:max", max(h), 2)
        num(f"cpu:{arm}:total", all_hours)
        base = statistics.fmean([statistics.median(chain_hours(arm, a)) for a in ("ppo", "a2c")])
        for alg in ("alphazero", "muzero"):
            num(f"cpu:{arm}:{alg}:ratio", statistics.median(chain_hours(arm, alg)) / base, 1)
        for alg, _ in ALGS:
            for role in ROLES:
                w, n = random_rate(arm, alg, role)
                num(f"random:{arm}:{alg}:{role}", 100 * w / n, 1)
                num(f"random:{arm}:{alg}:{role}:games", n)
    # Half-widths of the 95% intervals of the four goat ratings Table 4 lists per network (start, first lesson,
    # published, safety rule); the table gives the range in its caption instead of the intervals themselves.
    halves = [(lesson["elo"][s]["high"] - lesson["elo"][s]["low"]) / 2 for lesson in GUIDE["goatSafety"]["algorithms"]
              for s in ("before", "lesson1", "after", "rule")]
    num("lesson:goat:ci:min", min(halves), 0)
    num("lesson:goat:ci:max", max(halves), 0)
    for lesson in GUIDE["goatSafety"]["algorithms"]:
        a = lesson["id"]
        for stage in ("before", "lesson1", "after", "rule"):
            for k, key in (("rating", "mean"), ("low", "lo"), ("high", "hi")):
                num(f"lesson:{a}:goat:{stage}:{key}", lesson["elo"][stage][k])
        num(f"lesson:{a}:goat:hours", lesson["cpuHours"], 1)
        num(f"lesson:{a}:goat:hours1", lesson["lessonHours"]["first"], 2)
        num(f"lesson:{a}:goat:hours2", lesson["lessonHours"]["second"], 2)
        for stage in ("before", "after"):
            e = lesson["exact"][stage]
            num(f"exact:{a}:{stage}:score", e["score"], 3)
            num(f"exact:{a}:{stage}:losses", e["losses"])
            num(f"exact:{a}:{stage}:forks", e["forks"])
        num("exact:games", lesson["exact"]["games"])
        for q in ("goatBefore", "goatLesson1", "goatAfter"):
            num(f"accuracy:{a}:{q}", 100 - lesson["quality"][q]["drop"], 1)
        num(f"lesson:{a}:goat:byrule", "yes" if lesson["second"]["byRule"] else "no")
    for lesson in GUIDE["tigerLesson"]["algorithms"]:
        a = lesson["id"]
        for stage in ("before", "after"):
            for k, key in (("rating", "mean"), ("low", "lo"), ("high", "hi")):
                num(f"lesson:{a}:tiger:{stage}:{key}", lesson["elo"][stage][k])
            num(f"accuracy:{a}:tiger:{stage}", 100 - lesson["quality"][stage]["drop"], 1)
        num(f"lesson:{a}:tiger:hours", lesson["cpuHours"], 2)
    GEN.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by report/scripts/report_figures.py; do not edit."]
    lines += [f"\\expandafter\\gdef\\csname v:{k}\\endcsname{{{v}}}" for k, v in sorted(NUM.items())]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------------------------------------------
# Figures

ARM_LEGEND = [(ARM_STYLE["competitive"], "trained without the solver"),
              (ARM_STYLE["exact-guided"], "trained with the solver (plays without it)")]


def fig_headline() -> None:
    """Goat and tiger Elo of each learner, trained without and with the solver: eight-run means with 95% intervals."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.6), sharey=True)
    rows, w = [], 0.38
    for ax, role in zip(axes, ROLES):
        frame(ax, ylim=(0, 980), groups=[n for _, n in ALGS])
        for k in ("ab1", "ab2", "ab4", "ab6"):
            ref_line(ax, ANCHORS[k], k, len(ALGS) - 0.36)
        for i, (alg, name) in enumerate(ALGS):
            for j, (arm, _) in enumerate(ARMS):
                m, lo, hi = mean_ci(seeds(arm, alg, role))
                bar(ax, i + (j - 0.5) * w, m, w, ARM_STYLE[arm], (lo, hi), value=m)
                rows.append({"role": role, "algorithm": name, "arm": arm, "mean": round(m, 1), "ci_lo": round(lo, 1),
                             "ci_hi": round(hi, 1)})
        title(ax, "Goats" if role == "goat" else "Tigers")
    axes[0].set_ylabel("Elo (random play = 0)")
    legend(fig, ARM_LEGEND)
    fig.subplots_adjust(wspace=0.2)
    save(fig, "headline", rows, TEXT_WIDTH)


def fig_random() -> None:
    """Tigers: win rate against random play (a) next to Elo (b), for both arms."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.25))
    rows, w = [], 0.38
    frame(axes[0], ylim=(0, 104), ylabel="Wins against a random goat (%)", groups=[n for _, n in ALGS])
    frame(axes[1], ylim=(0, 760), ylabel="Tiger Elo", groups=[n for _, n in ALGS])
    axes[0].set_yticks([0, 20, 40, 60, 80, 100])
    for i, (alg, name) in enumerate(ALGS):
        for j, (arm, _) in enumerate(ARMS):
            wins, games = random_rate(arm, alg, "tiger")
            p = 100 * wins / games
            bar(axes[0], i + (j - 0.5) * w, p, w, ARM_STYLE[arm])
            # The rates all sit near 100%, so they are written inside the bars, turned upright.
            axes[0].text(i + (j - 0.5) * w, p - 4, f"{p:.1f}", rotation=90, ha="center", va="top", fontsize=6.8, zorder=5,
                         fontweight="semibold", color="white" if arm == "exact-guided" else INK)
            m, lo, hi = mean_ci(seeds(arm, alg, "tiger"))
            bar(axes[1], i + (j - 0.5) * w, m, w, ARM_STYLE[arm], (lo, hi), value=m)
            rows.append({"algorithm": name, "arm": arm, "tiger_wins_vs_random": wins, "games": games,
                         "win_rate_pct": round(p, 2), "elo_mean": round(m, 1), "elo_ci_lo": round(lo, 1),
                         "elo_ci_hi": round(hi, 1)})
    for ax, letter in zip(axes, "ab"):
        title(ax, f"({letter})")
    legend(fig, ARM_LEGEND, y=1.08)
    fig.subplots_adjust(wspace=0.3)
    save(fig, "random_vs_elo", rows, TEXT_WIDTH)


def fig_gains() -> None:
    """Elo gained by training with the solver, per learner and role, with Welch 95% intervals."""
    fig, ax = plt.subplots(figsize=(4.4, 2.25))
    rows, w = [], 0.38
    frame(ax, ylim=(0, 880), ylabel="Elo gained with the solver", groups=[n for _, n in ALGS])
    for i, (alg, name) in enumerate(ALGS):
        for j, role in enumerate(ROLES):
            d, lo, hi = welch(seeds("competitive", alg, role), seeds("exact-guided", alg, role))
            bar(ax, i + (j - 0.5) * w, d, w, ROLE_STYLE[role], (lo, hi), value=d, fmt="+{:,.0f}")
            rows.append({"algorithm": name, "role": role, "gain": round(d, 1), "ci_lo": round(lo, 1), "ci_hi": round(hi, 1)})
    legend(fig, [(ROLE_STYLE["goat"], "goats"), (ROLE_STYLE["tiger"], "tigers")], y=1.08)
    save(fig, "gains", rows, 4.4)


def fig_cost() -> None:
    """CPU hours of one training run (both roles), median of eight with the range of the eight."""
    fig, ax = plt.subplots(figsize=(4.4, 2.25))
    rows, w = [], 0.38
    frame(ax, ylim=(0, 28), ylabel="CPU hours per training run", groups=[n for _, n in ALGS])
    for i, (alg, name) in enumerate(ALGS):
        for j, (arm, _) in enumerate(ARMS):
            h = chain_hours(arm, alg)
            med = statistics.median(h)
            bar(ax, i + (j - 0.5) * w, med, w, ARM_STYLE[arm], (min(h), max(h)), value=med, fmt="{:.1f}")
            rows.append({"algorithm": name, "arm": arm, "median_cpu_hours": round(med, 3), "min": round(min(h), 3),
                         "max": round(max(h), 3)})
    legend(fig, [(ARM_STYLE["competitive"], "trained without the solver"), (ARM_STYLE["exact-guided"], "trained with the solver")],
           y=1.08)
    save(fig, "cost", rows, 4.4)


def fig_lessons() -> None:
    """The published networks before and after their extra lessons: campaign Elo with 95% intervals. Each role has its
    own colour (goats green, tigers orange), lighter before the lessons and full after them, and its own legend."""
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.75), sharey=True)
    rows, w = [], 0.38
    lessons = {"goat": {l["id"]: l for l in GUIDE["goatSafety"]["algorithms"]},
               "tiger": {l["id"]: l for l in GUIDE["tigerLesson"]["algorithms"]}}
    for ax, role in zip(axes, ROLES):
        frame(ax, ylim=(0, 1110), groups=[n for _, n in ALGS])
        for k in ("ab2", "ab4", "ab6"):
            ref_line(ax, ANCHORS[k], k, len(ALGS) - 0.36)
        for i, (alg, name) in enumerate(ALGS):
            for j, stage in enumerate(("before", "after")):
                e = lessons[role][alg]["elo"][stage]
                bar(ax, i + (j - 0.5) * w, e["rating"], w, stage_style(role, stage), (e["low"], e["high"]),
                    value=e["rating"])
                rows.append({"role": role, "algorithm": name, "stage": stage, "elo": round(e["rating"], 1),
                             "ci_lo": round(e["low"], 1), "ci_hi": round(e["high"], 1)})
        ax.text(0.0, 1.11, "Goats" if role == "goat" else "Tigers", transform=ax.transAxes, fontweight="semibold",
                color=INK, ha="left", va="bottom", fontsize=8.5)
        handles = [Patch(linewidth=0.8, label=label, **stage_style(role, stage))
                   for stage, label in (("before", "before the lessons"), ("after", "after the lessons"))]
        ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncol=2, handlelength=1.4,
                  handleheight=0.9, handletextpad=0.5, columnspacing=1.4, borderaxespad=0.2, borderpad=0.1)
    axes[0].set_ylabel("Elo (random play = 0)")
    fig.subplots_adjust(wspace=0.2)
    save(fig, "lessons", rows, TEXT_WIDTH)


# ----------------------------------------------------------------------------------------------------------------------
# The teacher example: the position of guide-data's exactTeaching, every legal placement marked with its exact result.

def teacher_board() -> None:
    import sys
    sys.path.insert(0, str(ROOT))
    from training.baghchal import encoding, rules

    block = GUIDE["exactTeaching"]
    state = rules.create_initial_state()
    for a in block["actions"]:
        state = encoding.apply_encoded_action(state, a)
    letter = {"win": "W", "draw": "D", "loss": "L"}
    out = ["% Generated by report/scripts/report_figures.py; do not edit. Row 1 is at the top, as in the game.",
           "% Pieces: \\tchtiger{col}{row}, \\tchgoat{col}{row}; candidates: \\tchmove{col}{row}{letter}{taught}."]
    for pid, (player, r, c) in sorted(state.pieces.items()):
        out.append(f"\\tch{player}{{{c}}}{{{r}}}")
    for m in block["moves"]:
        move = encoding.decode_action(m["action"])
        r, c = move.to
        out.append(f"\\tchmove{{{c}}}{{{r}}}{{{letter[m['result']]}}}{{{1 if m['taught'] else 0}}}")
    (GEN / "teacher_board.tex").write_text("\n".join(out) + "\n")
    counts = {k: sum(1 for m in block["moves"] if m["result"] == k) for k in letter}
    num("teacher:moves", len(block["moves"]))
    for k, v in counts.items():
        num(f"teacher:{k}", v)
    num("teacher:taught", sum(1 for m in block["moves"] if m["taught"]))
    num("teacher:margin", block["settings"]["margin"], 2)


TABLE_POSITIONS = 705_743_500  # positions of the movement-phase table, as README.md and training/README.md state


def setup_numbers() -> None:
    """The settings the method section quotes: the solver's parts, the budgets, the opponent mix and the teacher example,
    all read from guide-data.json."""
    training = GUIDE["exactTraining"]
    num("table:positions", TABLE_POSITIONS)
    num("solver:exactFrom", training["source"]["exactFrom"])
    num("solver:fittedTo", training["source"]["exactFrom"] - 1)
    agree = [layer["agreement"] for layer in training["source"]["layers"] if layer["agreement"] is not None]
    num("solver:agree:min", 100 * min(agree), 0)
    num("solver:agree:max", 100 * max(agree), 0)
    sched, cfg = training["schedule"], GUIDE["config"]
    num("budget:modelFree:steps", sched["modelFree"]["stepsPerRole"])
    num("budget:modelFree:phase", sched["modelFree"]["phaseSteps"])
    num("budget:modelFree:phases", sched["modelFree"]["phases"])
    num("budget:search:steps", sched["search"]["stepsPerRole"])
    num("budget:search:sims", sched["search"]["sims"])
    num("budget:modelFree:width", cfg["hidden"]["modelFree"])
    num("budget:search:width", cfg["hidden"]["search"])
    num("budget:seeds", len(sched["seeds"]))
    settings = GUIDE["exactTeaching"]["settings"]
    num("opponent:share", 100 * settings["opponentShare"], 0)
    num("opponent:random", 100 * settings["opponentRandom"], 0)
    num("trap:share", 100 * settings["trapShare"], 0)
    for algo in training["opponents"]["algorithms"]:
        for b in algo["bars"]:
            pct = round(100 * b["share"], 1)
            num(f"mix:{algo['algorithm'].lower()}:{b['key']}", pct, 0 if pct == int(pct) else 1)
    # The solver-free arm's opponents: the model-free pool's default weights in the training code, and for the search
    # learners the share of games with one random side, which both arms keep (the exact-guided MuZero has nothing else).
    import inspect
    import sys
    sys.path.insert(0, str(ROOT))
    from training.pools import build_role_pool
    weights = inspect.signature(build_role_pool).parameters["weights"].default
    for key, w in zip(("latest", "snapshot", "random"), weights):
        num(f"mix:competitive:modelFree:{key}", 100 * w, 0)
    muzero = {b["key"]: b["share"] for a in training["opponents"]["algorithms"] if a["algorithm"] == "MuZero" for b in a["bars"]}
    num("mix:competitive:search:random", 100 * muzero["random"], 0)
    num("mix:competitive:search:self", 100 * (1 - muzero["random"]), 0)
    build = json.loads((ROOT / "results/tablebase/build.json").read_text())
    num("solver:build:cpuMinutes", build["cpu_seconds"] / 60, 0)
    row = json.loads((ROOT / "results/exact-guided/ppo/seed100/eval.jsonl").read_text().splitlines()[0])
    num("eval:games", row["games"])
    num("eval:openingPlies", row["opening_plies"])
    num("eval:maxPlies", row["max_plies"])
    hangs = [100 * g["hangs"]["strongest"]["before"] for g in GUIDE["goatSafety"]["algorithms"]]
    num("hang:before:min", min(hangs), 1)
    num("hang:before:max", max(hangs), 1)
    ppo_goat = mean_ci(seeds("exact-guided", "ppo", "goat"))[0]
    num("gap:ab4:ppo:goat", ANCHORS["ab4"] - ppo_goat)
    num("gap:alphazero:a2c:goat", mean_ci(seeds("exact-guided", "alphazero", "goat"))[0] - mean_ci(seeds("exact-guided", "a2c", "goat"))[0])
    for g in GUIDE["goatSafety"]["algorithms"]:
        num(f"hang:{g['id']}:rise", 100 * (g["second"]["hangs"]["after"] - g["second"]["hangs"]["before"]), 2)
        num(f"lesson:{g['id']}:seed", g["seed"])
        num(f"hang:{g['id']}:before", 100 * g["hangs"]["strongest"]["before"], 1)
        num(f"hang:{g['id']}:lesson1", 100 * g["hangs"]["strongest"]["after"], 2)
        num(f"hang:{g['id']}:after", 100 * g["second"]["hangs"]["after"], 2)
    moves = sorted(GUIDE["exactTeaching"]["moves"], key=lambda m: -m["score"])
    num("teacher:best", moves[0]["score"], 3)
    num("teacher:next", moves[1]["score"], 3)
    num("teacher:worst", moves[-1]["score"], 3)


def candidates_table() -> None:
    """The settings tried for the exact-guided arm and the rule's decision, as rows of a LaTeX table."""
    data = json.loads((ROOT / "results/exact-guided/candidates.json").read_text())
    names = dict(ALGS)

    def cell(r):
        def f(x):
            return f"{x:+.0f}".replace("-", "\\textminus{}")
        return f"{f(r['mean'])} [{f(r['low'])}, {f(r['high'])}]"

    rows = []
    for c in data["candidates"]:
        reason = c["reason"]
        short = "no role better" if reason == "no role above zero" else ("goat worse" if "goat" in reason else "tiger worse" if "tiger" in reason else reason)
        decision = "kept" if c["included"] else "left out: " + short
        label = {"512-wide networks": "Networks 512 wide", "Trap-setting pool opponent": "Trap-setting practice opponent",
                 "Trap player in some of its games": "Trap-setting practice opponent",
                 "Symmetric teaching": "Teaching on turned or mirrored boards", "Exact teaching": "Teacher"}.get(c["label"], c["label"])
        rows.append(f"{names[c['algorithm']]} & {label} & {cell(c['roles']['goat'])} & {cell(c['roles']['tiger'])} & {decision} \\\\")
    (GEN / "candidates.tex").write_text("% Generated by report/scripts/report_figures.py from results/exact-guided/candidates.json; do not edit.\n" + "\n".join(rows) + "\n")
    num("candidates:seeds", len(data["seeds"]))
    num("candidates:t", data["t"], 2)



def piece_images() -> None:
    """The website's piece portraits (public/pieces/*.webp) as PNG, which pdfLaTeX can include, for the board diagrams."""
    from PIL import Image

    out = OUT / "diagrams" / "pieces"
    out.mkdir(exist_ok=True)
    for name in ("tiger", "goat"):
        Image.open(ROOT / "public" / "pieces" / f"{name}.webp").save(out / f"{name}.png")


if __name__ == "__main__":
    style()
    GEN.mkdir(parents=True, exist_ok=True)
    piece_images()
    numbers()
    teacher_board()
    setup_numbers()
    candidates_table()
    fig_headline()
    fig_random()
    fig_gains()
    fig_cost()
    fig_lessons()
    lines = ["% Generated by report/scripts/report_figures.py; do not edit."]
    lines += [f"\\expandafter\\gdef\\csname v:{k}\\endcsname{{{v}}}" for k, v in sorted(NUM.items())]
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(NUM)} numbers; figures in {FIGS}")
