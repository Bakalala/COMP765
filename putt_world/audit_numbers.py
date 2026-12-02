"""Regenerate every headline number the paper and slides cite, from the raw CSVs in results/
and (where stated) from the simulator. Writes results/headline_numbers.md.

Run:  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python audit_numbers.py

Nothing in the markdown is typed by hand: every figure is computed here. The only typed
numbers are the *expected* values quoted from docs/reviews/01_fable_initial_review.md,
section 2, which are used to flag mismatches. Section 10 finds each number in the current
report/report.tex by regular expression and compares it with the recomputed value; numbers
no results file supports are listed with the reason. CPU only; no model is trained.
"""

from __future__ import annotations

import collections
import csv
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
RESULTS = HERE / "results"

from golf import (BALL_RADIUS, COURSES, DT, FRICTION, HOLE_RADIUS, MAX_SPEED, MAX_TICKS, WALL,  # noqa: E402
                  in_rects, simulate)
from evaluate import EPISODES, starts as eval_starts  # noqa: E402
from plan import MAX_SHOTS  # noqa: E402

SEEDS = (0, 1, 2)
MAIN = ("open", "gate", "slalom", "pocket")
N_ANGLES, N_POWERS = 3600, 200   # dense-search resolution (review section 1)


def read(name: str) -> list[dict]:
    with (RESULTS / name).open() as source:
        return list(csv.DictReader(source))


def f(x) -> float:
    return float(x)


def mean(xs) -> float:
    return float(np.mean(list(xs)))


def pct(x: float, d: int = 2) -> str:
    return f"{100 * x:.{d}f}"


# ---------------------------------------------------------------- check registry
CHECKS: list[dict] = []   # every comparison against an expected value (review section 2)
PAPER: list[dict] = []    # every comparison against report/report.tex


def check(group: str, label: str, expected, got, tol: float = 0.0, source: str = "") -> None:
    ok = (got == expected) if isinstance(expected, (str, tuple, list)) else abs(got - expected) <= tol + 1e-12
    CHECKS.append({"group": group, "label": label, "expected": expected, "got": got, "ok": ok, "source": source})


def show(v) -> str:
    if isinstance(v, (tuple, list)):
        return "(" + ", ".join(show(x) for x in v) + ")"
    if isinstance(v, (float, np.floating)):
        return f"{v:.4f}".rstrip("0").rstrip(".")
    return str(v)


# ---------------------------------------------------------------- blocked-start geometry
def blocked_mask(course, points: np.ndarray) -> np.ndarray:
    """128-point straight line from start to cup crosses a wall (gate_transfer.py:35-37)."""
    t = np.linspace(0, 1, 128)[None, :, None]
    lines = ((1 - t) * points[:, None] + t * np.array(course.hole)).reshape(-1, 2)
    walls = np.asarray(course.walls, dtype=float).reshape(-1, 4)
    return in_rects(lines, walls, BALL_RADIUS).reshape(len(points), -1).any(1)


START = {(c, s): eval_starts(COURSES[c], s) for c in MAIN for s in SEEDS}
BLOCKED = {(c, s): blocked_mask(COURSES[c], START[c, s]) for c in MAIN for s in SEEDS}


def fmt(k: int, n: int) -> str:
    return f"{k}/{n}"


MD: list[str] = []


def out(*lines: str) -> None:
    MD.extend(lines)


def table(header: list[str], rows: list[list]) -> None:
    out("| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        out("| " + " | ".join(str(c) for c in r) + " |")
    out("")


# ================================================================ 1. action swap
def section_action_swap() -> dict:
    rows = read("action_swap.csv")
    out("## 1. Action swap and probe floor", "",
        "Source: `results/action_swap.csv` (columns `median_*`, one row per course x seed x subset). "
        "Computation: mean over the three seeds of the per-seed median, times 100 (% of course width). "
        "`Stays put` = `median_stationary`; `Other action` = `median_swapped`; `Correct action` = `median_correct`; "
        "`Probe floor` = `median_encoded_true` (subset `all`); `Wall-blind sim` = `median_wall_ignored` and "
        "`Learned on same` = `median_correct` on subset `wall_affected` (the subset is defined as shots where the "
        "wall-blind simulator is wrong, so its error is nonzero by construction; on `all` shots it is "
        f"{mean(f(r['median_wall_ignored']) for r in rows if r['subset'] == 'all'):.1f}).", "")
    res = {}
    for c in ("gate", "slalom", "pocket"):
        def col(subset, name):
            return [100 * f(r[name]) for r in rows if r["course"] == c and r["subset"] == subset]
        res[c] = dict(stay=mean(col("all", "median_stationary")), other=mean(col("all", "median_swapped")),
                      correct=mean(col("all", "median_correct")), floor=mean(col("all", "median_encoded_true")),
                      n=int(next(r["shots"] for r in rows if r["course"] == c and r["subset"] == "wall_affected")),
                      blind=mean(col("wall_affected", "median_wall_ignored")),
                      same=mean(col("wall_affected", "median_correct")),
                      correct_seeds=col("all", "median_correct"),
                      all_n=int(next(r["shots"] for r in rows if r["course"] == c and r["subset"] == "all")))
    table(["Course", "Stays put", "Other action", "Correct action", "Probe floor", "Wall-affected n",
           "Wall-blind sim", "Learned on same", "Correct, per seed"],
          [[c.capitalize(), f"{v['stay']:.2f}", f"{v['other']:.2f}", f"{v['correct']:.2f}", f"{v['floor']:.2f}",
            f"{v['n']:,}", f"{v['blind']:.2f}", f"{v['same']:.2f}",
            ", ".join(f"{x:.2f}" for x in v["correct_seeds"])] for c, v in res.items()])
    out(f"Shots per course (subset `all`): {', '.join(f'{c} {v['all_n']:,}' for c, v in res.items())} "
        f"(two independent shots from each of {next(iter(res.values()))['all_n'] // 2:,} start positions). Cup radius = "
        f"{100 * HOLE_RADIUS:.0f}% of course width (`golf.HOLE_RADIUS`).", "")
    expected = {"gate": (23.90, 29.22, 4.53, 1.56, 891, 34.43, 5.24),
                "slalom": (20.61, 25.86, 5.54, 2.20, 1616, 30.74, 5.94),
                "pocket": (21.73, 27.23, 4.70, 2.05, 1189, 32.86, 7.10)}
    for c, vals in expected.items():
        for name, e, key in zip(("stays put", "other action", "correct action", "probe floor", "wall-affected n",
                                 "wall-blind sim", "learned on same"),
                                vals, ("stay", "other", "correct", "floor", "n", "blind", "same")):
            check("2a", f"{c}: {name}", e, res[c][key], 0 if key == "n" else 0.005, "action_swap.csv")
    for i, e in enumerate((4.58, 4.79, 4.23)):
        check("2a", f"gate: correct action, seed {i}", e, res["gate"]["correct_seeds"][i], 0.005, "action_swap.csv")
    return res


# ================================================================ 2. blocked-start benchmark
def load_episodes():
    ep = collections.defaultdict(dict)  # (course, planner) -> {(seed, episode): (sunk, shots)}
    for s in SEEDS:
        for r in read(f"episodes_seed{s}.csv"):
            ep["episodes", r["course"], r["planner"]][s, int(r["episode"])] = (int(r["sunk"]), int(r["shots"]))
    for r in read("factorial.csv"):
        s, e, c = int(r["seed"]), int(r["episode"]), r["course"]
        ep["factorial", c, r["planner"]][s, e] = (int(r["sunk"]), int(r["shots"]))
        # the factorial rows carry their own start coordinates: they must equal evaluate.starts
        assert np.allclose(START[c, s][e], [f(r["start_x"]), f(r["start_y"])], atol=1e-9), (c, s, e)
    for r in read("episodes_seedfinish.csv"):
        ep["episodes", r["course"], r["planner"]][int(r["seed"]), int(r["episode"])] = (int(r["sunk"]), int(r["shots"]))
    return ep


def count(ep, source, course, planner):
    d = ep[source, course, planner]
    allc = sum(v[0] for v in d.values())
    blk = sum(v[0] for (s, e), v in d.items() if BLOCKED[course, s][e])
    nb = sum(1 for (s, e) in d if BLOCKED[course, s][e])
    per_seed_blk = [sum(v[0] for (s, e), v in d.items() if s == sd and BLOCKED[course, s][e]) for sd in SEEDS]
    per_seed = [sum(v[0] for (s, e), v in d.items() if s == sd) for sd in SEEDS]
    return dict(all=(allc, len(d)), blocked=(blk, nb), unblocked=(allc - blk, len(d) - nb),
                per_seed=per_seed, per_seed_blocked=per_seed_blk)


PLANNER_ROWS = [  # label, source, planner key, in review table?
    ("Random shots", "episodes", "random"),
    ("Direct aim", "episodes", "aim"),
    ("Physics + straight-line score", "episodes", "true physics, straight cost"),
    ("Physics + learned score", "factorial", "physics, latent L2"),
    ("Learned predictor + learned score (episodes_seed*.csv, `latent L2, H=1`)", "episodes", "latent L2, H=1"),
    ("Physics + path score (episodes_seed*.csv, `true physics, geodesic cost`)", "episodes", "true physics, geodesic cost"),
    ("Learned predictor + learned score (factorial.csv, `predictor, latent L2`)", "factorial", "predictor, latent L2"),
    ("Learned predictor + path score (factorial.csv, `predictor, path length`)", "factorial", "predictor, path length"),
    ("Physics + shot graph (factorial.csv)", "factorial", "physics, shot graph"),
]


def section_blocked(ep) -> dict:
    out("## 2. Blocked-start benchmark", "",
        "Sources: `results/episodes_seed{0,1,2}.csv` (`sunk` per episode) and `results/factorial.csv`. "
        "The episode CSVs carry no start coordinates; starts are regenerated with `evaluate.starts(course, seed)` "
        f"(rng `1000+seed`, tee + {EPISODES - 1} random free positions). `factorial.csv` rows carry `start_x/start_y`, and the "
        "script asserts that they equal the regenerated starts for every row. A start is *blocked* when the 128-point "
        "straight line from start to cup enters a wall expanded by the ball radius (the test in `gate_transfer.py:35-37`). "
        f"Counts are model-start pairs ({len(SEEDS)} seeds x {EPISODES} starts = {len(SEEDS) * EPISODES}; the tee is counted once per seed).", "")
    out("Blocked pairs per seed (tee included):", "")
    table(["Course"] + [f"seed {s}" for s in SEEDS] + ["total"],
          [[c] + [fmt(int(BLOCKED[c, s].sum()), EPISODES) for s in SEEDS] + [f"{sum(int(BLOCKED[c, s].sum()) for s in SEEDS)}/{len(SEEDS) * EPISODES}"]
           for c in MAIN])
    res = {}
    for label, src, key in PLANNER_ROWS:
        res[key, src] = {c: count(ep, src, c, key) for c in MAIN}
    for c in MAIN:
        out(f"### {c.capitalize()}", "")
        table(["Planner", "Source", "All", "Blocked", "Unblocked", "Per seed (all)", "Per seed (blocked)"],
              [[label, src, fmt(*res[key, src][c]["all"]), fmt(*res[key, src][c]["blocked"]),
                fmt(*res[key, src][c]["unblocked"]), ", ".join(map(str, res[key, src][c]["per_seed"])),
                ", ".join(map(str, res[key, src][c]["per_seed_blocked"]))]
               for label, src, key in PLANNER_ROWS])
    out("### Every other planner in `episodes_seed*.csv`", "")
    others = sorted({k for (s, c, k) in ep if s == "episodes"} - {k for _, s, k in PLANNER_ROWS if s == "episodes"})
    table(["Planner"] + [f"{c} all / blocked" for c in ("open", "gate", "slalom", "pocket")],
          [[k] + [f"{fmt(*count(ep, 'episodes', c, k)['all'])} / {fmt(*count(ep, 'episodes', c, k)['blocked'])}"
                  for c in MAIN] for k in others])
    # review table
    E = {  # planner key -> (gate all, gate blocked, slalom blocked, pocket all)
        ("random", "episodes"): (8, 3, 3, 4), ("aim", "episodes"): (28, 5, 1, 6),
        ("true physics, straight cost", "episodes"): (44, 21, 6, 24),
        ("physics, latent L2", "factorial"): (57, 34, 38, 60),
        ("latent L2, H=1", "episodes"): (60, 37, 43, 29),
        ("true physics, geodesic cost", "episodes"): (60, 37, 45, 60)}
    for (key, src), (ga, gb, sb, pa) in E.items():
        r = res[key, src]
        for lbl, e, got in (("Gate all", ga, r["gate"]["all"][0]), ("Gate blocked", gb, r["gate"]["blocked"][0]),
                            ("Slalom blocked", sb, r["slalom"]["blocked"][0]), ("Pocket all", pa, r["pocket"]["all"][0])):
            check("2b", f"{key} [{src}]: {lbl}", e, got, 0, f"{'factorial.csv' if src == 'factorial' else 'episodes_seed*.csv'}")
    check("2b", "Gate blocked denominator", 37, res["aim", "episodes"]["gate"]["blocked"][1], 0, "evaluate.starts")
    check("2b", "Slalom blocked denominator", 45, res["aim", "episodes"]["slalom"]["blocked"][1], 0, "evaluate.starts")
    check("2b", "Gate blocked per seed", (9, 15, 13), tuple(int(BLOCKED['gate', s].sum()) for s in SEEDS), 0, "evaluate.starts")
    # unblocked comparisons quoted in the review (caveat 6)
    check("2b", "Pocket unblocked, learned (of 5)", 2, res["latent L2, H=1", "episodes"]["pocket"]["unblocked"][0], 0, "episodes_seed*.csv")
    check("2b", "Pocket unblocked, direct aim (of 5)", 5, res["aim", "episodes"]["pocket"]["unblocked"][0], 0, "episodes_seed*.csv")
    check("2b", "Open, learned", 56, res["latent L2, H=1", "episodes"]["open"]["all"][0], 0, "episodes_seed*.csv")
    check("2b", "Open, direct aim", 60, res["aim", "episodes"]["open"]["all"][0], 0, "episodes_seed*.csv")
    # consistency of the blocked test with gate_transfer.cases() (Gate tee + 60 starts there; different seed)
    return res


def section_pocket_four(ep) -> dict:
    out("## 3. Pocket, same starts, four search runs", "",
        "The same 60 Pocket model-start pairs (`evaluate.starts`, seeds 0-2) played by the learned predictor with "
        "the learned score under different search seeds. Sources: `episodes_seed*.csv` (`latent L2, H=1`), "
        "`factorial.csv` (`predictor, latent L2`), `pocket_matched.csv` (`dynamics == predictor`), and the selected-shot rerun "
        "`selected_shots_episodes.csv` (`planner == learned`, fresh search seeds `900000+10000*seed+episode`).", "")
    pm = read("pocket_matched.csv")
    for r in pm:
        assert np.allclose(START["pocket", int(r["seed"])][int(r["episode"])], [f(r["start_x"]), f(r["start_y"])], atol=1e-9)
    rows = {}
    for label, d in (("episodes_seed*.csv", ep["episodes", "pocket", "latent L2, H=1"]),
                     ("factorial.csv", ep["factorial", "pocket", "predictor, latent L2"]),
                     ("pocket_matched.csv", {(int(r["seed"]), int(r["episode"])): (int(r["sunk"]), int(r["shots"]))
                                              for r in pm if r["dynamics"] == "predictor"}),
                     ("selected_shots_episodes.csv", {(int(r["seed"]), int(r["episode"])): (int(r["sunk"]), int(r["shots"]))
                                                      for r in read("selected_shots_episodes.csv")
                                                      if r["course"] == "pocket" and r["planner"] == "learned"})):
        tot = sum(v[0] for v in d.values())
        blk = sum(v[0] for (s, e), v in d.items() if BLOCKED["pocket", s][e])
        nb = sum(1 for (s, e) in d if BLOCKED["pocket", s][e])
        per = [sum(v[0] for (s, e), v in d.items() if s == sd) for sd in SEEDS]
        tee = sum(v[0] for (s, e), v in d.items() if e == 0)
        rows[label] = (tot, len(d), blk, nb, per, tee)
    table(["Source", "Finishes", "Blocked", "Per seed", "Tee finishes"],
          [[k, fmt(v[0], v[1]), fmt(v[2], v[3]), ", ".join(map(str, v[4])), f"{v[5]}/3"] for k, v in rows.items()])
    check("2b", "Pocket episodes_seed finishes", 29, rows["episodes_seed*.csv"][0], 0, "episodes_seed*.csv")
    check("2b", "Pocket factorial finishes", 30, rows["factorial.csv"][0], 0, "factorial.csv")
    check("2b", "Pocket pocket_matched finishes", 24, rows["pocket_matched.csv"][0], 0, "pocket_matched.csv")
    check("2b", "Pocket selected-shot rerun finishes (the review's fourth value)", 32, rows["selected_shots_episodes.csv"][0], 0, "selected_shots_episodes.csv")
    return rows


# ================================================================ 4. strokes and tee routes
def section_strokes(ep) -> dict:
    out("## 4. Strokes and tee routes", "",
        "### 4a. Closed-loop stroke counts", "",
        "Source: `episodes_seed*.csv`, recomputed (not read from `stroke_efficiency.csv`, which is compared below). "
        f"Capped mean = mean of shots, with an unfinished trial counted as {MAX_SHOTS + 1} (`plan.MAX_SHOTS` + 1). "
        "Paired extra = mean(learned shots - reference shots) over trials both finish; reference = "
        "`true physics, geodesic cost`.", "")
    LEARN, REF = "latent L2, H=1", "true physics, geodesic cost"
    res, rows = {}, []
    for c in MAIN:
        for p in ("aim", LEARN, REF):
            d = ep["episodes", c, p]
            costs = [v[1] if v[0] else MAX_SHOTS + 1 for v in d.values()]
            by = {k: sum(1 for v in d.values() if v[0] and v[1] <= k) for k in (1, 2, 3, 5, MAX_SHOTS)}
            paired = [d[k][1] - ep["episodes", c, REF][k][1] for k in d if d[k][0] and ep["episodes", c, REF][k][0]]
            res[c, p] = dict(capped=mean(costs), by=by, paired_n=len(paired), extra=mean(paired))
            rows.append([c, p, len(d)] + [by[k] for k in (1, 2, 3, 5, MAX_SHOTS)] +
                        [f"{mean(costs):.2f}", len(paired), f"{mean(paired):+.2f}"])
    table(["Course", "Planner", "Trials", "sunk by 1", "by 2", "by 3", "by 5", f"by {MAX_SHOTS}", "Capped mean", "Paired n", "Paired extra"], rows)
    # compare with stroke_efficiency.csv
    diff = 0
    for r in read("stroke_efficiency.csv"):
        g = res[r["course"], r["planner"]]
        ok = (g["by"][1] == int(r["sunk_by_1"]) and g["by"][2] == int(r["sunk_by_2"]) and g["by"][10] == int(r["sunk_by_10"])
              and abs(g["capped"] - f(r["capped_mean_strokes"])) < 1e-9 and abs(g["extra"] - f(r["paired_mean_extra_strokes"])) < 1e-9
              and g["paired_n"] == int(r["paired_successes"]))
        diff += not ok
    out(f"Recomputed rows that differ from `stroke_efficiency.csv`: **{diff}** of {len(read('stroke_efficiency.csv'))}.", "")
    check("2c", "Gate learned capped mean strokes", 2.20, res["gate", LEARN]["capped"], 0.005, "episodes_seed*.csv")
    check("2c", "Gate physics (path) capped mean strokes", 2.33, res["gate", REF]["capped"], 0.005, "episodes_seed*.csv")

    out("### 4b. Tee strokes (episode 0 of each seed)", "",
        "Source: `episodes_seed*.csv`, episode 0 (the course tee), one entry per model seed: shots taken, `*` = not sunk in ten.", "")
    tee = {}
    rows = []
    for c in ("gate", "slalom", "pocket"):
        row = [c]
        for p in (LEARN, REF, "true physics, straight cost", "aim"):
            ent = [ep["episodes", c, p][s, 0] for s in SEEDS]
            tee[c, p] = [(v[1] if v[0] else None) for v in ent]
            row.append(", ".join(str(v[1]) if v[0] else f"{v[1]}*" for v in ent))
        rows.append(row)
    table(["Course", "Learned (seeds 0,1,2)", "Physics + path", "Physics + straight", "Direct aim"], rows)
    check("2c", "Gate tee strokes, learned (seeds 0,1,2)", [3, 2, 2], tee["gate", LEARN], 0, "episodes_seed*.csv")
    check("2c", "Gate tee strokes, physics + path (seeds 0,1,2)", [3, 3, 2], tee["gate", REF], 0, "episodes_seed*.csv")
    check("2c", "Pocket tee: learned planner misses with all three models", [None, None, None], tee["pocket", LEARN], 0, "episodes_seed*.csv")

    # ---- tee routes
    out("### 4c. Finite grid search and open-loop tee routes", "",
        "Source: `results/tee_routes.csv`. The 256-action grid (32 angles x 8 powers) gives 65,536 ordered pairs; "
        "`single_shot_solutions` and `two_shot_solutions` are counts over that grid. The simulator recount below uses "
        "`stroke_efficiency.shot_grid()` and `golf.simulate` directly. "
        "Forecast miss = Euclidean distance between the forecast stop and the true stop, in % of course width.", "")
    from stroke_efficiency import shot_grid
    actions = shot_grid()
    grid = np.arange(len(actions))
    first, second = np.repeat(grid, len(grid)), np.tile(grid, len(grid))
    sim_counts = {}
    for c in ("gate", "slalom", "pocket"):
        course = COURSES[c]
        stops, s1 = simulate(course, np.repeat([course.start], len(actions), axis=0), actions)
        two = np.zeros(len(first), dtype=bool)
        for i in range(0, len(first), 16384):
            sl = slice(i, i + 16384)
            _, sk = simulate(course, stops[first[sl]], actions[second[sl]])
            two[sl] = sk
        two |= s1[first]
        sim_counts[c] = (int(s1.sum()), int(two.sum()))
    tr = read("tee_routes.csv")
    table(["Course", "Pairs", "One-shot solutions (CSV)", "Two-shot solutions (CSV)", "One-shot (simulator)", "Two-shot (simulator)"],
          [[c, f"{len(actions) ** 2:,}", next(r["single_shot_solutions"] for r in tr if r["course"] == c),
            next(r["two_shot_solutions"] for r in tr if r["course"] == c), sim_counts[c][0], sim_counts[c][1]]
           for c in ("gate", "slalom", "pocket")])
    check("2c", "Gate grid: one-shot solutions", 0, sim_counts["gate"][0], 0, "simulator")
    check("2c", "Gate grid: two-shot solutions", 32, sim_counts["gate"][1], 0, "simulator")
    check("2c", "Slalom grid: two-shot solutions", 0, sim_counts["slalom"][1], 0, "simulator")
    check("2c", "Pocket grid: two-shot solutions", 0, sim_counts["pocket"][1], 0, "simulator")
    check("2c", "Grid pairs", 65536, len(actions) ** 2, 0, "simulator")
    rows, miss = [], {}
    for r in tr:
        if r["selector"] == "physics" and r["depth"] == "2" and r["sunk"] == "0":
            continue
        row = [r["course"], r["selector"], r["seed"] or "-", r["depth"], "yes" if r["sunk"] == "1" else "no"]
        for k in (1, 2):
            if r[f"stop_x{k}"]:
                stop = np.array([f(r[f"stop_x{k}"]), f(r[f"stop_y{k}"])])
                if r[f"forecast_x{k}"]:
                    fc = np.array([f(r[f"forecast_x{k}"]), f(r[f"forecast_y{k}"])])
                    m = 100 * np.linalg.norm(fc - stop)
                    miss[r["course"], r["selector"], r["seed"], r["depth"], k] = m
                    row += [f"({stop[0]:.3f}, {stop[1]:.3f})", f"({fc[0]:.3f}, {fc[1]:.3f})", f"{m:.1f}%"]
                else:
                    row += [f"({stop[0]:.3f}, {stop[1]:.3f})", "-", "-"]
            else:
                row += ["-", "-", "-"]
        rows.append(row)
    table(["Course", "Selector", "Seed", "Depth", "Sunk", "Stop 1", "Forecast 1", "Miss 1", "Stop 2", "Forecast 2", "Miss 2"], rows)
    sunk = {s: next(r["sunk"] for r in tr if r["course"] == "gate" and r["selector"] == "learned"
                    and r["seed"] == str(s) and r["depth"] == "2") for s in SEEDS}
    check("2c", "Gate open-loop best pair sinks (seeds 0,1,2)", ("1", "0", "1"), tuple(sunk[s] for s in SEEDS), 0, "tee_routes.csv")
    seed1 = next(r for r in tr if r["course"] == "gate" and r["selector"] == "learned" and r["seed"] == "1" and r["depth"] == "2")
    d1 = float(np.hypot(f(seed1["stop_x2"]) - 0.85, f(seed1["stop_y2"]) - 0.5))
    out(f"Gate seed 1's second shot stops {d1:.3f} from the cup centre (`tee_routes.csv` `stop_x2/stop_y2`).", "")
    check("2c", "Gate seed 1 stops this far from cup", 0.125, d1, 0.0006, "tee_routes.csv")
    check("2c", "Gate seed 0 first-stop forecast miss (%)", 9.9, miss["gate", "learned", "0", "2", 1], 0.05, "tee_routes.csv")
    check("2c", "Gate seed 0 first-stop forecast (0.543, 0.155)", (0.543, 0.155),
          tuple(round(f(next(r for r in tr if r["course"] == "gate" and r["selector"] == "learned" and r["seed"] == "0"
                             and r["depth"] == "2")[k]), 3) for k in ("forecast_x1", "forecast_y1")), 0, "tee_routes.csv")
    check("2c", "Gate seed 0 first-stop actual (0.604, 0.233)", (0.604, 0.233),
          tuple(round(f(next(r for r in tr if r["course"] == "gate" and r["selector"] == "learned" and r["seed"] == "0"
                             and r["depth"] == "2")[k]), 3) for k in ("stop_x1", "stop_y1")), 0, "tee_routes.csv")
    return dict(miss=miss, sim_counts=sim_counts, tee=tee)


# ================================================================ 5. dense one-shot search and roll bound
def section_dense() -> dict:
    out("## 5. Dense one-shot search from the Gate tee, and the roll-length bound", "",
        f"Computed directly with `golf.simulate` (no CSV). {N_ANGLES:,} angles (k x 360/{N_ANGLES} degrees, k = 0..{N_ANGLES - 1}) x {N_POWERS} powers "
        f"(j/{N_POWERS}, j = 1..{N_POWERS}; action = power x (cos, sin), so speed = power x `MAX_SPEED`) = {N_ANGLES * N_POWERS:,} shots from the Gate tee. "
        "Distance is from the final ball position to the cup centre; a shot that sinks is placed at the cup (distance 0).", "")
    course = COURSES["gate"]
    angles = np.arange(N_ANGLES) * 2 * np.pi / N_ANGLES
    powers = np.arange(1, N_POWERS + 1) / N_POWERS
    dirs = np.stack([np.cos(angles), np.sin(angles)], 1)
    acts = (dirs[:, None, :] * powers[None, :, None]).reshape(-1, 2)
    sunk_total, best = 0, np.inf
    best_shot = None
    nonsink_best = np.inf
    for i in range(0, len(acts), 40000):
        a = acts[i:i + 40000]
        fin, sk = simulate(course, np.repeat([course.start], len(a), axis=0), a)
        d = np.linalg.norm(fin - np.array(course.hole), axis=1)
        sunk_total += int(sk.sum())
        if (~sk).any():
            j = int(np.argmin(np.where(sk, np.inf, d)))
            if d[j] < nonsink_best:
                nonsink_best, best_shot = d[j], a[j]
        best = min(best, d.min())
    out(f"- Shots simulated: **{len(acts):,}**", f"- Shots that sink: **{sunk_total}**",
        f"- Closest stop to the cup centre among shots that do not sink: **{nonsink_best:.3f}** "
        f"(cup radius {HOLE_RADIUS}); action (power-scaled) = ({best_shot[0]:.4f}, {best_shot[1]:.4f})", "")
    check("2c", "Dense search: shots", 3600 * 200, len(acts), 0, "simulator")
    check("2c", "Dense search: sinks", 0, sunk_total, 0, "simulator")
    check("2c", "Dense search: closest stop", 0.343, nonsink_best, 0.0005, "simulator")

    # roll-length bound: replicate golf.simulate's speed schedule for a straight, wall-free roll at full power
    top = WALL + BALL_RADIUS + MAX_SPEED * DT
    unfolded = np.hypot(0.85 - 0.15, (1 - 2 * top) * 1.0) - HOLE_RADIUS
    speed, travelled, ticks = MAX_SPEED, 0.0, 0
    while ticks < MAX_TICKS:
        travelled += speed * DT          # per-tick displacement (axis-separated, never longer than speed*DT)
        speed = max(speed - FRICTION * DT, 0.0)
        ticks += 1
        if speed <= 1e-3:
            break
    closed = DT * sum(MAX_SPEED - FRICTION * DT * k for k in range(134))
    out("Roll-length bound (constants from `golf.py`):", "",
        f"- Highest ball-centre height at which a top-border bounce can occur: WALL + BALL_RADIUS + MAX_SPEED x DT = "
        f"{WALL} + {BALL_RADIUS} + {MAX_SPEED} x {DT} = **{top:.4f}**",
        f"- Unfolded path to the cup (cup reflected over that line): sqrt((0.85-0.15)^2 + (1 - 2 x {top:.4f})^2) - HOLE_RADIUS = "
        f"sqrt(0.70^2 + {1 - 2 * top:.4f}^2) - {HOLE_RADIUS} = **{unfolded:.4f}**",
        f"- Longest possible roll, closed form: DT x sum_(k=0..133) (MAX_SPEED - FRICTION x DT x k) = **{closed:.4f}**",
        f"- Longest possible roll, tick loop mirroring `simulate` (full power, no walls, stops when speed <= 1e-3, as in `simulate`): "
        f"**{travelled:.4f}** after {ticks} ticks (`MAX_TICKS` = {MAX_TICKS})",
        f"- Required travel exceeds the maximum roll: {unfolded:.4f} > {closed:.4f} -> **{unfolded > closed}**", "")
    check("2c", "Top-bounce height limit", 0.0608, top, 0.00005, "golf.py constants")
    check("2c", "Unfolded path lower bound", 1.083, unfolded, 0.0005, "golf.py constants")
    check("2c", "Maximum roll length", 0.8597, closed, 0.00005, "golf.py constants")
    return dict(sunk=sunk_total, closest=nonsink_best, top=top, unfolded=unfolded, closed=closed, travelled=travelled)


# ================================================================ 6. Pocket swap
def section_pocket_swap() -> dict:
    out("## 6. Pocket paired swap", "",
        "Source: `results/pocket_matched.csv` (same 60 model-start pairs; only the source of candidate landings differs; "
        "learned score fixed). Blocked flag from the regenerated starts (the CSV has `start_x/start_y`; the script asserts "
        "they equal `evaluate.starts`).", "")
    pm = read("pocket_matched.csv")
    res = {}
    for dyn in ("predictor", "physics"):
        g = [r for r in pm if r["dynamics"] == dyn]
        blk = [r for r in g if BLOCKED["pocket", int(r["seed"])][int(r["episode"])]]
        res[dyn] = dict(all=(sum(int(r["sunk"]) for r in g), len(g)), blocked=(sum(int(r["sunk"]) for r in blk), len(blk)),
                        per_seed=[sum(int(r["sunk"]) for r in g if r["seed"] == str(s)) for s in SEEDS],
                        tee=[(int(r["sunk"]), int(r["shots"])) for r in g if r["episode"] == "0"])
        res[dyn]["unblocked"] = (res[dyn]["all"][0] - res[dyn]["blocked"][0], res[dyn]["all"][1] - res[dyn]["blocked"][1])
    table(["Dynamics", "Finishes", f"Per seed (of {EPISODES})", "Blocked", "Unblocked", "Tee (sunk, shots) seeds 0,1,2"],
          [[d, fmt(*v["all"]), ", ".join(map(str, v["per_seed"])), fmt(*v["blocked"]), fmt(*v["unblocked"]),
            "; ".join(f"({a}, {b})" for a, b in v["tee"])] for d, v in res.items()])
    out("Holdout diagnostic (four frozen starts per model, `pocket_holdout_episodes.csv` rows with `physics_latent == 1`, "
        "learned rollouts; true-physics arm from `pocket_holdout_physics_latent.csv`):", "")
    he = read("pocket_holdout_episodes.csv")
    ph = read("pocket_holdout_physics_latent.csv")
    lm = [r for r in he if r["physics_latent"] == "1"]
    learned = sum(int(r["sunk"]) for r in lm)
    phys = sum(int(r["sunk"]) for r in ph)
    out(f"- Learned predictor: **{learned}/{len(lm)}**; true physics: **{phys}/{len(ph)}**", "")
    p, q = res["predictor"], res["physics"]
    check("2d", "Pocket swap: learned finishes", 24, p["all"][0], 0, "pocket_matched.csv")
    check("2d", "Pocket swap: physics finishes", 60, q["all"][0], 0, "pocket_matched.csv")
    check("2d", "Pocket swap: learned per seed", (6, 9, 9), tuple(p["per_seed"]), 0, "pocket_matched.csv")
    check("2d", "Pocket swap: tee, learned", 0, sum(a for a, _ in p["tee"]), 0, "pocket_matched.csv")
    check("2d", "Pocket swap: tee, physics", 3, sum(a for a, _ in q["tee"]), 0, "pocket_matched.csv")
    check("2d", "Pocket swap: physics tee strokes (seeds 0,1,2)", (4, 5, 3), tuple(b for _, b in q["tee"]), 0, "pocket_matched.csv")
    check("2d", "Pocket swap: blocked, learned", 22, p["blocked"][0], 0, "pocket_matched.csv + evaluate.starts")
    check("2d", "Pocket swap: blocked, physics", 55, q["blocked"][0], 0, "pocket_matched.csv + evaluate.starts")
    check("2d", "Pocket swap: blocked denominator", 55, q["blocked"][1], 0, "pocket_matched.csv + evaluate.starts")
    check("2d", "Holdout diagnostic: learned", 22, learned, 0, "pocket_holdout_episodes.csv")
    check("2d", "Holdout diagnostic: physics", 35, phys, 0, "pocket_holdout_physics_latent.csv")
    check("2d", "Holdout diagnostic: denominator", 36, len(ph), 0, "pocket_holdout_physics_latent.csv")
    return res


# ================================================================ 7. ghost wall
def section_ghost() -> dict:
    out("## 7. Ghost wall and zero-restitution ratios", "",
        "Source: `results/ghost_control.csv` (variants `ghost wall`, `dead wall`, `real wall`) and `results/geometry_all.csv` "
        "(course `gate`). Column `wall_gap` = mean latent distance across a wall divided by the matched distance beside it. "
        "Mean over seeds.", "")
    gc = read("ghost_control.csv")
    ga = [r for r in read("geometry_all.csv") if r["course"] == "gate"]
    res = {}
    rows = []
    for name, src in (("real wall", [r for r in gc if r["variant"] == "real wall"]), ("ghost wall", [r for r in gc if r["variant"] == "ghost wall"]),
                      ("dead wall (zero restitution)", [r for r in gc if r["variant"] == "dead wall"]),
                      ("real wall (geometry_all.csv, gate)", ga)):
        vals = [f(r["wall_gap"]) for r in sorted(src, key=lambda r: int(r["seed"]))]
        res[name] = vals
        rows.append([name, f"{mean(vals):.2f}", ", ".join(f"{v:.3f}" for v in vals)])
    table(["Variant", "Mean ratio", "Per seed"], rows)
    out(f"The two `real wall` sources agree exactly: **{res['real wall'] == res['real wall (geometry_all.csv, gate)']}**.", "")
    check("2d", "Ghost ratios: real wall mean", 7.88, mean(res["real wall"]), 0.005, "ghost_control.csv")
    check("2d", "Ghost ratios: real wall per seed", (8.95, 7.01, 7.69), tuple(round(v, 2) for v in res["real wall"]), 0, "ghost_control.csv")
    check("2d", "Ghost ratios: ghost mean", 0.96, mean(res["ghost wall"]), 0.005, "ghost_control.csv")
    check("2d", "Ghost ratios: ghost per seed", (0.975, 0.958, 0.961), tuple(round(v, 3) for v in res["ghost wall"]), 0, "ghost_control.csv")
    check("2d", "Ghost ratios: zero-restitution mean", 3.82, mean(res["dead wall (zero restitution)"]), 0.005, "ghost_control.csv")
    check("2d", "Ghost ratios: zero-restitution per seed", (4.04, 3.60, 3.83), tuple(round(v, 2) for v in res["dead wall (zero restitution)"]), 0, "ghost_control.csv")
    return res


# ================================================================ 8. Pocket holdout
def section_holdout() -> dict:
    out("## 8. Pocket holdout (landing accuracy and finishing)", "",
        "Sources: `pocket_holdout_prediction.csv` (3,000 core shots per arm x seed; column `error` is the decoded landing "
        "miss, `encoded_error` is the miss when the probe decodes the true endpoint image) and "
        "`pocket_holdout_episodes.csv` (core planning starts per arm x seed; counts in the table). Arms: full = A, withheld = B, nearby = C. "
        "Landing = mean over seeds of per-seed median, % of course width. The two outcomes are reported separately.", "")
    pr = read("pocket_holdout_prediction.csv")
    he = read("pocket_holdout_episodes.csv")
    arms = (("full", "A Full"), ("withheld", "B Withheld"), ("nearby", "C Nearby"))
    land, enc, blocked_land, fin = {}, {}, {}, {}
    for a, _ in arms:
        for s in SEEDS:
            core = [r for r in pr if r["arm"] == a and r["seed"] == str(s) and r["panel"] == "core"]
            land[a, s] = 100 * float(np.median([f(r["error"]) for r in core]))
            enc[a, s] = 100 * float(np.median([f(r["encoded_error"]) for r in core]))
            rb = [r for r in pr if r["arm"] == a and r["seed"] == str(s) and r["panel"] == "retained_blocked"]
            blocked_land[a, s] = 100 * float(np.median([f(r["error"]) for r in rb]))
            ep = [r for r in he if r["arm"] == a and r["seed"] == str(s) and r["panel"] == "core"]
            fin[a, s] = (sum(int(r["sunk"]) for r in ep), len(ep))
    table(["Arm", "Landing miss (mean)", "Per seed", "Encoded-endpoint miss (mean)", "Retained-blocked miss (mean)",
           "Finishes per seed (of n core starts)", "Finish rate (mean)", "Finish rate per seed"],
          [[lab, f"{mean(land[a, s] for s in SEEDS):.2f}", ", ".join(f"{land[a, s]:.2f}" for s in SEEDS),
            f"{mean(enc[a, s] for s in SEEDS):.2f}", f"{mean(blocked_land[a, s] for s in SEEDS):.2f}",
            ", ".join(str(fin[a, s][0]) for s in SEEDS),
            f"{mean(100 * fin[a, s][0] / fin[a, s][1] for s in SEEDS):.1f}%",
            ", ".join(f"{100 * fin[a, s][0] / fin[a, s][1]:.1f}%" for s in SEEDS)] for a, lab in arms])
    cb = [land["nearby", s] - land["withheld", s] for s in SEEDS]
    bb = [land["withheld", s] - land["full", s] for s in SEEDS]
    out(f"- C - B landing change per seed: {', '.join(f'{v:+.2f}' for v in cb)} points (mean {mean(cb):+.2f}).",
        f"- B - A landing change per seed: {', '.join(f'{v:+.2f}' for v in bb)} points (mean {mean(bb):+.2f}).",
        f"- Finish count, C - B per seed: {', '.join(f'{fin['nearby', s][0] - fin['withheld', s][0]:+d}' for s in SEEDS)}; "
        f"B - A per seed: {', '.join(f'{fin['withheld', s][0] - fin['full', s][0]:+d}' for s in SEEDS)} (signs differ across seeds).", "")
    refs = read("pocket_holdout_references.csv")
    rc = collections.Counter((r["planner"], r["panel"]) for r in refs if r["sunk"] == "1")
    rn = collections.Counter((r["planner"], r["panel"]) for r in refs)
    out("Reference planners on the same panels (`pocket_holdout_references.csv`):", "")
    table(["Planner", "Panel", "Finishes"], [[p, pn, fmt(rc[p, pn], rn[p, pn])] for (p, pn) in sorted(rn)])
    design = [r for r in read("pocket_coverage_training_design.csv") if r["record"] == "arm"]
    wall = {a: [100 * int(r["wall_affected_rows"]) / int(r["rows"]) for r in sorted(design, key=lambda r: int(r["seed"])) if r["arm"] == a]
            for a, _ in arms}
    out("Share of training examples whose landing depends on a wall (`pocket_coverage_training_design.csv`, `record == arm`: "
        "`wall_affected_rows / rows`, mean over seeds): " + "; ".join(f"{lab} {mean(wall[a]):.1f}%" for a, lab in arms) + ".", "")
    for a, e in zip((x[0] for x in arms), (7.38, 12.04, 9.95)):
        check("2d", f"Pocket holdout landing, {a}", e, mean(land[a, s] for s in SEEDS), 0.005, "pocket_holdout_prediction.csv")
    check("2d", "Pocket holdout C-B per seed", (-0.11, -3.65, -2.53), tuple(round(v, 2) for v in cb), 0, "pocket_holdout_prediction.csv")
    for a, e in zip(("full", "withheld", "nearby"), ((62, 65, 87), (103, 43, 31), (94, 73, 45))):
        check("2d", f"Pocket holdout finishes per seed, {a}", e, tuple(fin[a, s][0] for s in SEEDS), 0, "pocket_holdout_episodes.csv")
    for a, e in zip(("full", "withheld", "nearby"), (59.4, 49.2, 58.9)):
        check("2d", f"Pocket holdout finish rate, {a}", e, mean(100 * fin[a, s][0] / fin[a, s][1] for s in SEEDS), 0.05, "pocket_holdout_episodes.csv")
    return dict(land=land, enc=enc, fin=fin, blocked_land=blocked_land, wall=wall, cb=cb)


# ================================================================ 9. Flipped Gate
def section_flipped() -> dict:
    out("## 9. Flipped Gate (`gate_reflection.csv`)", "",
        "Source: `results/gate_reflection.csv`: one row per case; case 0 is the tee, the rest are uniform starts (counts below). `blocked` is the "
        "original-layout straight-line test applied to the start (the reflected start is the mirror image, so the flag carries over). "
        "Frozen models are the three Gate checkpoints with only the renderer swapped. Both counts with the tee (61 per model) and "
        "without it are shown.", "")
    rows = read("gate_reflection.csv")
    g = collections.defaultdict(list)
    for r in rows:
        g[r["course"], r["planner"], r["training_seed"]].append(r)

    def cnt(v, notee=False, blocked=None):
        v = [r for r in v if not (notee and r["case_id"] == "0") and (blocked is None or r["blocked"] == str(blocked))]
        return sum(int(r["sunk"]) for r in v), len(v)

    out(f"Cases per model: {len(g['gate', 'direct_aim', ''])} (tee included).", "")
    out_rows, res = [], {}
    for (course, planner, seed), v in g.items():
        res[course, planner, seed] = dict(
            tee=cnt(v), notee=cnt(v, True), blocked=cnt(v, False, 1), unblocked=cnt(v, False, 0),
            blocked_notee=cnt(v, True, 1), tee_row=[(r["sunk"], r["shots"]) for r in v if r["case_id"] == "0"][0])
    for course in ("gate", "gate_reflected"):
        out(f"### {course}", "")
        order = [("direct_aim", ""), ("physics_path_length", ""), ("frozen_gate", "0"), ("frozen_gate", "1"), ("frozen_gate", "2")]
        table(["Planner", "Seed", "With tee", "Without tee", "Blocked incl. tee", "Blocked excl. tee", "Unblocked", "Tee sunk, shots"],
              [[p, s or "-", fmt(*res[course, p, s]["tee"]), fmt(*res[course, p, s]["notee"]), fmt(*res[course, p, s]["blocked"]),
                fmt(*res[course, p, s]["blocked_notee"]), fmt(*res[course, p, s]["unblocked"]), "{}, {}".format(*res[course, p, s]["tee_row"])]
               for p, s in order])
    summ = {}
    for course in ("gate", "gate_reflected"):
        fr = [res[course, "frozen_gate", str(s)] for s in SEEDS]
        summ[course] = dict(tee=(sum(x["tee"][0] for x in fr), sum(x["tee"][1] for x in fr)),
                            notee=(sum(x["notee"][0] for x in fr), sum(x["notee"][1] for x in fr)),
                            blocked_notee=(sum(x["blocked_notee"][0] for x in fr), sum(x["blocked_notee"][1] for x in fr)),
                            unblocked=(sum(x["unblocked"][0] for x in fr), sum(x["unblocked"][1] for x in fr)),
                            tee_sunk=sum(int(x["tee_row"][0]) for x in fr), per_seed=[x["tee"][0] for x in fr])
    table(["Layout", "Three models, with tee", "Without tee", "Blocked, excl. tee", "Unblocked", "Tee sunk (of 3)", "Per-seed finishes (with tee; n per model in the first table)"],
          [[c, fmt(*s["tee"]), fmt(*s["notee"]), fmt(*s["blocked_notee"]), fmt(*s["unblocked"]), f"{s['tee_sunk']}/3",
            ", ".join(map(str, s["per_seed"]))] for c, s in summ.items()])
    da, pp = res["gate_reflected", "direct_aim", ""], res["gate_reflected", "physics_path_length", ""]
    check("2e", "Flipped: with tee, original layout", (183, 183), summ["gate"]["tee"], 0, "gate_reflection.csv")
    check("2e", "Flipped: with tee, reflected layout", (42, 183), summ["gate_reflected"]["tee"], 0, "gate_reflection.csv")
    check("2e", "Flipped: without tee, original", (180, 180), summ["gate"]["notee"], 0, "gate_reflection.csv")
    check("2e", "Flipped: without tee, reflected", (42, 180), summ["gate_reflected"]["notee"], 0, "gate_reflection.csv")
    check("2e", "Flipped: tee sunk on reflected", 0, summ["gate_reflected"]["tee_sunk"], 0, "gate_reflection.csv")
    check("2e", "Flipped: per-seed finishes (with tee, of 61 per model)", (29, 9, 4), tuple(summ["gate_reflected"]["per_seed"]), 0, "gate_reflection.csv")
    check("2e", "Flipped: blocked starts excl. tee", (1, 87), summ["gate_reflected"]["blocked_notee"], 0, "gate_reflection.csv")
    check("2e", "Flipped: unblocked starts", (41, 93), summ["gate_reflected"]["unblocked"], 0, "gate_reflection.csv")
    check("2e", "Flipped: direct aim on unblocked", (31, 31), da["unblocked"], 0, "gate_reflection.csv")
    check("2e", "Flipped: direct aim, 60 starts", (32, 60), da["notee"], 0, "gate_reflection.csv")
    check("2e", "Flipped: physics path, 60 starts", (60, 60), pp["notee"], 0, "gate_reflection.csv")
    return summ


# ================================================================ 10. paper claims
def paper_text() -> str:
    t = (HERE / "report" / "report.tex").read_text()
    t = re.sub(r"(?m)(?<!\\)%.*$", "", t)
    t = t.replace("\\%", "%").replace("~", " ").replace("\\,", "")
    t = re.sub(r"\\(textbf|emph|texttt)\{", "{", t)
    t = t.replace("{", "").replace("}", "")
    t = re.sub(r"\\\\", " ", t)
    return re.sub(r"\s+", " ", t)


def half_up(x: float) -> int:
    """Round half away from zero, as a reader rounds a printed percentage (Python's round() rounds half to even)."""
    return int(np.floor(x + 0.5))


def claim(label: str, pattern: str, computed, tol=0.0, group: int = 1) -> None:
    """Find `pattern` in report.tex (braces/%/commas normalized); compare captured numbers with computed values."""
    m = re.search(pattern, PAPER_TEXT)
    if not m:
        PAPER.append(dict(label=label, paper="NOT FOUND in report.tex", computed=computed, status="FLAG: text not found (paper changed?)"))
        return
    got = [float(x.replace(",", "").rstrip(".")) for x in m.groups() if x is not None]   # a sentence-final period is not a digit
    comp = list(computed) if isinstance(computed, (list, tuple)) else [computed]
    tols = list(tol) if isinstance(tol, (list, tuple)) else [tol] * len(comp)
    ok = len(got) == len(comp) == len(tols) and all(abs(a - b) <= t + 1e-9 for a, b, t in zip(got, comp, tols))
    num = lambda x, d: f"{int(x)}" if float(x).is_integer() else f"{x:.{d}g}"
    PAPER.append(dict(label=label, paper=", ".join(num(x, 8) for x in got), computed=", ".join(num(x, 4) for x in comp),
                      status="match" if ok else "MISMATCH"))


def claim_value(label: str, pattern: str, computed) -> None:
    claim(label, pattern, computed)


def flag(label: str, why: str) -> None:
    PAPER.append(dict(label=label, paper="-", computed="-", status=f"CANNOT VERIFY: {why}"))


PAPER_TEXT = ""


def not_recomputable(label: str, why: str, script_value=None, summary_value=None) -> None:
    """A paper number that no file in results/ lets this script recompute. When the generating script's own summary
    file states it, the two are compared, but the row still counts as not recomputed here."""
    if script_value is not None and summary_value is not None:
        dp = lambda v: len(repr(float(v)).split(".")[1].rstrip("0")) if v != int(v) else 0
        # both numbers are printed roundings of the same value: allow half a unit in the last digit of each
        same = abs(script_value - summary_value) <= 0.5 * 10 ** -dp(script_value) + 0.5 * 10 ** -dp(summary_value) + 1e-12
        why += f"; paper {script_value:g} {'equals' if same else 'DIFFERS FROM'} the script summary ({summary_value:g})"
    PAPER.append(dict(label=label, paper="-" if script_value is None else f"{script_value:g}", computed="-",
                      status=f"CANNOT RECOMPUTE: {why}"))


def _summary_number(path: str, pattern: str, group: int = 1) -> float | None:
    m = re.search(pattern, (RESULTS / path).read_text())
    return float(m.group(group)) if m else None


def _paper_number(pattern: str, group: int = 1) -> float | None:
    m = re.search(pattern, PAPER_TEXT)
    return float(m.group(group).replace(",", "").rstrip(".")) if m else None


def section_paper(swap, blk, pocket4, strokes, dense, pswap, ghost, hold, flip, ep) -> None:
    """Section 10: find each number in report.tex (current wording, Dec 2026) and compare it with a value computed
    from results/ (or the simulator, or the model code). Rows that no results file supports are listed as
    CANNOT RECOMPUTE with the reason."""
    global PAPER_TEXT
    PAPER_TEXT = paper_text()
    LEARN, STRAIGHT, AIM, REF = "latent L2, H=1", "true physics, straight cost", "aim", "true physics, geodesic cost"
    B = lambda key, src, c: blk[key, src][c]["blocked"][0]
    # ---- selected-shot rerun (selected_shots*.csv)
    sse = read("selected_shots_episodes.csv")
    sel = read("selected_shots.csv")
    def sel_blocked(c, p):
        g = [r for r in sse if r["course"] == c and r["planner"] == p and r["start_blocked"] == "1"]
        return sum(int(r["sunk"]) for r in g), len(g)
    def shots(c, p):
        return [r for r in sel if r["course"] == c and r["planner"] == p]
    def med_miss(c, p):
        return 100 * float(np.median([f(r["miss"]) for r in shots(c, p)]))
    def shorten(rows):
        return 100 * mean(f(r["path_after"]) < f(r["path_before"]) for r in rows)
    pocket_learned_blocked = [pocket4[k][2] for k in pocket4]   # four search-seed runs on the same 60 pairs (section 3)
    pocket_learned_all = [pocket4[k][0] for k in pocket4]

    # ---- abstract and Table 2 (action swap)
    claim("Abstract: Gate median miss, correct vs other shot", r"to a median of ([\d.]+)% of the course width, against ([\d.]+)%",
          [swap["gate"]["correct"], swap["gate"]["other"]], 0.051)
    for c in ("gate", "slalom", "pocket"):
        v = swap[c]
        claim(f"Table 2 {c} row (stay, other, correct, floor, no-wall sim, learned)",
              rf"{c.capitalize()} & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+)",
              [v["stay"], v["other"], v["correct"], v["floor"], v["blind"], v["same"]], 0.051)
    claim("Table 2 caption: wall-changed shot counts", r"Right: the ([\d,]+) Gate, ([\d,]+) Slalom and ([\d,]+) Pocket shots",
          [swap["gate"]["n"], swap["slalom"]["n"], swap["pocket"]["n"]])
    claim("Test positions per course (shots / 2)", r"From each of ([\d,]+) test positions per course", swap["gate"]["all_n"] // 2)
    claim("Gate wall-changed miss vs overall, and no-wall forecast", r"\(Gate ([\d.]+)% vs ([\d.]+)%\), far below the ([\d.]+)%",
          [swap["gate"]["same"], swap["gate"]["correct"], swap["gate"]["blind"]], 0.051)

    # ---- Table 3 (blocked starts only, all three columns)
    phys_straight = {c: sorted({B(STRAIGHT, "episodes", c), sel_blocked(c, "physics_straight")[0]}) for c in ("gate", "slalom", "pocket")}
    learned = {c: sorted({B(LEARN, "episodes", c), sel_blocked(c, "learned")[0]}) for c in ("gate", "slalom")}
    learned["pocket"] = [min(pocket_learned_blocked), max(pocket_learned_blocked)]
    rng = lambda v: [v[0], v[-1]]
    claim("Table 3 denominators (blocked starts)", r"& & /(\d+) & /(\d+) & /(\d+)",
          [blk[AIM, "episodes"][c]["blocked"][1] for c in ("gate", "slalom", "pocket")])
    claim("Table 3 direct aim", r"Direct aim \(no search\) & --- & (\d+) & (\d+) & (\d+)",
          [B(AIM, "episodes", c) for c in ("gate", "slalom", "pocket")])
    claim("Table 3 true physics + straight line (two search-seed rules)", r"True physics & straight line & (\d+)--(\d+) & (\d+)--(\d+) & (\d+)--(\d+)",
          sum((rng(phys_straight[c]) for c in ("gate", "slalom", "pocket")), []))
    claim("Table 3 learned + straight line (selected-shot rerun)", r"Learned & straight line & (\d+) & (\d+) & (\d+)",
          [sel_blocked(c, "learned_straight")[0] for c in ("gate", "slalom", "pocket")])
    claim("Table 3 true physics + learned score (factorial.csv)", r"True physics & learned & (\d+) & (\d+) & (\d+)",
          [B("physics, latent L2", "factorial", c) for c in ("gate", "slalom", "pocket")])
    claim("Table 3 learned + learned (Gate; Slalom range; Pocket range over four runs)", r"Learned & learned & (\d+) & (\d+)--(\d+) & (\d+)--(\d+)",
          [learned["gate"][0]] + rng(learned["slalom"]) + learned["pocket"])
    claim("Table 3 map-based ceiling", r"True physics & map path & (\d+) & (\d+) & (\d+)",
          [B(REF, "episodes", c) for c in ("gate", "slalom", "pocket")])
    claim("Abstract: 37 blocked Gate starts, physics + straight 18-21, learned + straight 16, physics + learned 34",
          r"finishes all (\d+) Gate starts .{0,200}?exact physics finishes (\d+)--(\d+) of them and the learned forecast (\d+); with the learned score, exact physics finishes (\d+),",
          [learned["gate"][0]] + rng(phys_straight["gate"]) + [sel_blocked("gate", "learned_straight")[0], B("physics, latent L2", "factorial", "gate")])
    claim("Section 4.2: 2x2 reading (16 to 37, 18-21 to 34; 37 vs 34; Slalom 43-44 vs 38)",
          r"\((\d+) to (\d+), (\d+)--(\d+) to (\d+)\).{0,200}?\((\d+) vs (\d+); Slalom (\d+)--(\d+) vs (\d+)\)",
          [sel_blocked("gate", "learned_straight")[0], learned["gate"][0]] + rng(phys_straight["gate"]) +
          [B("physics, latent L2", "factorial", "gate"), learned["gate"][0], B("physics, latent L2", "factorial", "gate")] +
          rng(learned["slalom"]) + [B("physics, latent L2", "factorial", "slalom")])
    claim("Gate mean strokes, learned vs map-based ceiling", r"averages ([\d.]+) strokes against ([\d.]+) for the map-based ceiling",
          [strokes["_rows"]["gate", LEARN]["capped"], strokes["_rows"]["gate", REF]["capped"]], 0.005)
    claim("Slalom/Pocket extra strokes (about 0.7 and 0.8)", r"takes about ([\d.]+) and ([\d.]+) more strokes",
          [strokes["_rows"]["slalom", LEARN]["extra"], strokes["_rows"]["pocket", LEARN]["extra"]], 0.05)

    # ---- Table 4 and selected-shot text (selected_shots.csv)
    for c in ("gate", "slalom", "pocket"):
        k, n = sel_blocked(c, "learned")
        claim(f"Table 4 {c}: finished blocked, selected median miss, shorten share",
              rf"{c.capitalize()} & (\d+)/(\d+) & ([\d.]+) & [\d.]+ & (\d+)%",
              [k, n, med_miss(c, "learned"), shorten(shots(c, "learned"))], 0.51)
    claim("Table 4 caption: selected shots per course", r"Gate: (\d+) selected shots; Slalom (\d+); Pocket (\d+)",
          [len(shots(c, "learned")) for c in ("gate", "slalom", "pocket")])
    first_blk = [r for r in shots("gate", "learned") if r["shot"] == "1" and r["start_blocked"] == "1"]
    claim("Gate: 95% shorten path, 97% of blocked first shots", r"and (\d+)% of them bring the ball closer .{0,80}?\((\d+)% of first shots from blocked starts\)",
          [shorten(shots("gate", "learned")), shorten(first_blk)], 0.51)
    claim("Gate learned + straight-line: selected miss 3.0%, 45% shorten", r"forecast even better \(([\d.]+)%\) yet only (\d+)% shorten",
          [med_miss("gate", "learned_straight"), shorten(shots("gate", "learned_straight"))], [0.051, 0.5])
    claim("Abstract: Gate selected 4.8% (and 95% shorten)", r"as accurately as random shots from the same spots \(([\d.]+)% vs [\d.]+%\), and (\d+)% of them",
          [med_miss("gate", "learned"), shorten(shots("gate", "learned"))], 0.051)
    claim("Pocket selected median miss 12.7%, shorten 58%", r"\(([\d.]+)% vs [\d.]+%; CI [\d.]+--[\d.]+\),.{0,80}? and only (\d+)% shorten",
          [med_miss("pocket", "learned"), shorten(shots("pocket", "learned"))], [0.051, 0.5])
    unfinished = {(r["seed"], r["episode"]) for r in sse if r["course"] == "pocket" and r["planner"] == "learned" and r["sunk"] == "0"}
    pu = [r for r in shots("pocket", "learned") if (r["seed"], r["episode"]) in unfinished]
    claim("Pocket unfinished episodes: forecast progress vs actual progress",
          r"In unfinished episodes, (\d+)% of selected shots were forecast to make progress and (\d+)% did",
          [100 * mean(f(r["forecast_path"]) < f(r["path_before"]) for r in pu), shorten(pu)], 0.51)
    for c in ("gate", "slalom", "pocket"):
        not_recomputable(f"Table 4 {c}: matched random-shot median", "the matched-random control pools 64 random misses per position, but `selected_shots.csv` stores only per-position "
                         "medians (`random_miss_median`), so the pooled median and the ratio CIs need `selected_shots.py`",
                         _paper_number(rf"{c.capitalize()} & \d+/\d+ & [\d.]+ & ([\d.]+) &"),
                         _summary_number("selected_shots_summary.md", rf"\| {c} \| learned \| \d+ \| [\d.]+% \[[^]]+\] \| [\d.]+% \| ([\d.]+)%"))
    for c, pat in (("Gate", r"Gate ([\d.]+) \[([\d.]+), ([\d.]+)\]"), ("Slalom", r"Slalom ([\d.]+) \[([\d.]+), ([\d.]+)\]"), ("Pocket", r"Pocket ([\d.]+) \[([\d.]+), ([\d.]+)\]")):
        m = re.search(pat, PAPER_TEXT)
        sm = re.search(rf"\| {c.lower()} \| learned \|[^\n]*\| ([\d.]+) \[([\d.]+), ([\d.]+)\] \|", (RESULTS / "selected_shots_summary.md").read_text())
        same = bool(m and sm and m.groups() == sm.groups())
        PAPER.append(dict(label=f"Table 4 caption: {c} ratio of medians [95% CI]", paper=", ".join(m.groups()) if m else "NOT FOUND",
                          computed="-", status="CANNOT RECOMPUTE: bootstrap over pooled random misses needs `selected_shots.py`; paper "
                          + ("equals" if same else "DIFFERS FROM") + " `selected_shots_summary.md`"))

    # ---- New claims: wall share of Gate landings, per-model selected-shot ratios, weakest Pocket model
    g = swap["gate"]
    claim("Section 4.1: wall moves the resting point for 22% of Gate shots (891 of 4,096)",
          r"the wall moves that point for (\d+)% of random Gate shots \(([\d,]+) of ([\d,]+)\)",
          [half_up(100 * g["n"] / g["all_n"]), g["n"], g["all_n"]])
    summary = (RESULTS / "selected_shots_summary.md").read_text()
    for c in ("Gate", "Slalom", "Pocket"):
        m = re.search(rf"Per model:.{{0,120}}?{c} (\d+\.\d+), (\d+\.\d+), (\d+\.\d+)", PAPER_TEXT)
        sm = re.search(rf"\| {c.lower()} \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| [\d.]+ \|", summary)
        same = bool(m and sm and m.groups() == sm.groups())
        PAPER.append(dict(label=f"Table 4 caption: {c} per-model ratios", paper=", ".join(m.groups()) if m else "NOT FOUND",
                          computed="-", status="CANNOT RECOMPUTE: per-model ratios pool random misses that only `selected_shots.py` keeps; paper "
                          + ("equals" if same else "DIFFERS FROM") + " `selected_shots_summary.md`"))
    m = re.search(r"unevenly across models \(([\d.]+), ([\d.]+), ([\d.]+)\)", PAPER_TEXT)
    sm = re.search(r"\| pocket \| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| [\d.]+ \|", summary)
    PAPER.append(dict(label="Section 4.3: Pocket per-model ratios", paper=", ".join(m.groups()) if m else "NOT FOUND", computed="-",
                      status="CANNOT RECOMPUTE: see Table 4 per-model ratios; paper "
                      + ("equals" if (m and sm and m.groups() == sm.groups()) else "DIFFERS FROM") + " `selected_shots_summary.md`"))
    pocket_eps = [r for r in sse if r["course"] == "pocket" and r["planner"] == "learned"]
    per_seed = {s_: [int(r["sunk"]) for r in pocket_eps if int(r["seed"]) == s_] for s_ in SEEDS}
    ratios = [float(x) for x in sm.groups()] if sm else [0, 0, 0]
    weakest = int(np.argmin(ratios))
    claim("Section 4.3: smallest-gap Pocket model finishes fewest (8 of 20)",
          r"The model with the smallest gap finishes fewest \((\d+) of (\d+)\)",
          [sum(per_seed[SEEDS[weakest]]), len(per_seed[SEEDS[weakest]])])
    check("10", "Smallest-gap Pocket model is the one with fewest finishes", True,
          sum(per_seed[SEEDS[weakest]]) == min(sum(v) for v in per_seed.values()), 0, "selected_shots_episodes.csv")

    # ---- Pocket swap and holdout
    claim("Pocket swap: learned vs physics, all and blocked",
          r"With the learned predictor the planner finishes (\d+) of (\d+); with true physics and the same score it finishes (\d+) of (\d+) \(blocked starts (\d+) vs (\d+) of (\d+)\)",
          [pswap["predictor"]["all"][0], pswap["predictor"]["all"][1], pswap["physics"]["all"][0], pswap["physics"]["all"][1],
           pswap["predictor"]["blocked"][0], pswap["physics"]["blocked"][0], pswap["physics"]["blocked"][1]])
    claim("Pocket learned range over four search-seed runs (all starts)", r"Across four search-seed runs on the same starts the learned planner finishes between (\d+) and (\d+)",
          [min(pocket_learned_all), max(pocket_learned_all)])
    claim("Abstract: Pocket 12.7% vs 7.2% (selected value), 24-32 of 60, 60 of 60",
          r"the planner finishes (\d+)--(\d+) of (\d+) holes, and (\d+) of (\d+) when true physics replaces only the forecast; the search picks badly forecast shots \(([\d.]+)% vs [\d.]+%\)",
          [min(pocket_learned_all), max(pocket_learned_all), 60, pswap["physics"]["all"][0], pswap["physics"]["all"][1], med_miss("pocket", "learned")], [0, 0, 0, 0, 0, 0.051])
    land = [mean(hold["land"][a, s] for s in SEEDS) for a in ("full", "withheld", "nearby")]
    claim("Pocket patches landing 7.38 -> 12.04 -> 9.95 (Section 4.3)", r"median miss rises from ([\d.]+)% to ([\d.]+)% when the patches are withheld and falls to ([\d.]+)%", land, 0.005)
    claim("Pocket patches finish rates 59, 49, 59", r"Finishing does not respond in a consistent way \((\d+)%, (\d+)%, (\d+)%",
          [mean(100 * hold["fin"][a, s][0] / hold["fin"][a, s][1] for s in SEEDS) for a in ("full", "withheld", "nearby")], 0.5)
    claim("Appendix D: landing and C-B per seed", r"Median landing miss is ([\d.]+)%, ([\d.]+)% and ([\d.]+)% for A, B and C; the C\$-\$B change is \$-([\d.]+)\$, \$-([\d.]+)\$ and \$-([\d.]+)\$",
          land + [-v for v in hold["cb"]], 0.005)
    claim("Appendix D: finishes per seed (A, B, C)", r"Finishes per seed are (\d+), (\d+), (\d+) \(A\), (\d+), (\d+), (\d+) \(B\) and (\d+), (\d+), (\d+) \(C\) of (\d+)",
          [hold["fin"][a, s][0] for a in ("full", "withheld", "nearby") for s in SEEDS] + [hold["fin"]["full", 0][1]])
    claim("Appendix D: diagnostic 22 of 36 vs 35 of 36", r"finishes (\d+) of (\d+) with the learned predictor and (\d+) of \d+ with true physics",
          [pswap["_diag"][0], pswap["_diag"][2], pswap["_diag"][1]])
    claim("Appendix D: direct aim 1 of 120, map-based 120 of 120", r"Direct aim finishes (\d+) of (\d+) from the patches and the map-based planner (\d+) of",
          [hold["_refs"]["direct_aim", "core"], hold["_refs"]["_n", "core"], hold["_refs"]["physics_geodesic", "core"]])

    # ---- Flipped Gate (gate_reflection.csv, gate_flip_first_shots.csv, gate_flip_mechanism.csv)
    gr = read("gate_reflection.csv")
    def gsum(course, planner, cond=lambda r: True):
        g = [r for r in gr if r["course"] == course and r["planner"] == planner and cond(r)]
        return sum(int(r["sunk"]) for r in g), len(g)
    claim("Flipped: 183/183 vs 42/183, per model 29, 9, 4 of 61, blocked 1/90 vs 90/90",
          r"finish (\d+) of (\d+) cases on the original layout and (\d+) of (\d+) on the flipped one \((\d+), (\d+) and (\d+) of (\d+) per model\), and (\d+) of (\d+) blocked cases against (\d+) of (\d+)",
          list(flip["gate"]["tee"]) + list(flip["gate_reflected"]["tee"]) + flip["gate_reflected"]["per_seed"] + [61]
          + list(gsum("gate_reflected", "frozen_gate", lambda r: r["blocked"] == "1")) + list(gsum("gate", "frozen_gate", lambda r: r["blocked"] == "1")))
    claim("Flipped: direct aim 32 of 61, map-based 61 of 61", r"Direct aim \((\d+) of (\d+)\) and the map-based physics planner \((\d+) of (\d+)\)",
          list(gsum("gate_reflected", "direct_aim")) + list(gsum("gate_reflected", "physics_path_length")))
    claim("Flipped: unblocked 41 of 93, direct aim 31 of 31", r"on unblocked flipped starts the models finish (\d+) of (\d+), while direct aim finishes (\d+) of (\d+)",
          list(gsum("gate_reflected", "frozen_gate", lambda r: r["blocked"] == "0")) + list(gsum("gate_reflected", "direct_aim", lambda r: r["blocked"] == "0")))
    fs = [r for r in read("gate_flip_first_shots.csv") if r["blocked"] == "1"]
    up = sum(r["flipped_heading"] == "upper_old_opening" for r in fs)
    beyond = sum(r["flipped_forecast_beyond_divider"] == "1" for r in fs)
    beyond2 = sum(r["flipped_forecast_beyond_divider"] == "1" for r in fs if r["seed"] == "2")
    got_there = sum(r["flipped_stop_beyond_divider"] == "1" for r in fs)
    gap = float(np.median([f(r["angle_gap_to_original_shot_deg"]) for r in fs]))
    claim("Abstract: 1 of 90 blocked, 82 of 90 first shots up", r"the frozen models finish (\d+) of (\d+) blocked starts, and (\d+) of (\d+) first shots head for the old opening",
          list(gsum("gate_reflected", "frozen_gate", lambda r: r["blocked"] == "1")) + [up, len(fs)])
    claim("Flipped first shots: 82 of 90 up; 65 of 90 forecast beyond divider (30 from seed 2); ball gets there twice",
          r"Of (\d+) first shots from blocked starts, (\d+) head up .{0,40}?Of the (\d+), (\d+) are forecast to end beyond the divider \((\d+) of them from seed 2\), which the ball reaches only twice",
          [len(fs), up, len(fs), beyond, beyond2])
    PAPER[-1]["label"] += f" (ball beyond divider: {got_there})"
    if got_there != 2:
        PAPER[-1]["status"] = "MISMATCH"
    claim("Figure 2 caption: median angle gap 20.8 deg over 90 blocked starts", r"over (\d+) blocked starts a model's flipped first shot differs .{0,60}?median of ([\d.]+)",
          [len(fs), gap], 0.051)
    tee0 = next(r for r in read("gate_flip_first_shots.csv") if r["seed"] == "0" and r["case_id"] == "0")
    claim("Figure 2 caption: Python first tee shot of the demo model (bank, about 162 deg)", r"bank off the left border \((\d+)\$",
          f(tee0["original_angle_deg"]), 0.5)
    mech = [r for r in read("gate_flip_mechanism.csv") if r["part"] == "random_shot" and r["layout"] == "flipped"]
    sens = [r for r in mech if r["layout_sensitive"] == "1"]
    closer = sum(np.hypot(f(r["forecast_x"]) - f(r["other_layout_stop_x"]), f(r["forecast_y"]) - f(r["other_layout_stop_y"]))
                 < np.hypot(f(r["forecast_x"]) - f(r["stop_x"]), f(r["forecast_y"]) - f(r["stop_y"])) for r in sens)
    per_model = len(mech) // len(SEEDS)
    claim("Flipped random shots: 4,096 per model, 86% closer to old layout, 438 layout-sensitive per model",
          r"On ([\d,]+) random shots per model, (\d+)% of the forecasts whose outcome depends on the layout \((\d+) shots per model\)",
          [per_model, 100 * closer / len(sens), len(sens) // len(SEEDS)], 0.5)
    for lbl, pat, summ in (("Embedding shift, seed 0 (0.09 of spread)", r"by only ([\d.]+) of the typical distance", r"\| seed 0 \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|"),
                           ("Old probe reads flipped seed-0 pictures to 4.7%", r"flipped picture to ([\d.]+)%", r"\| seed 0 \| [\d.]+ \| [\d.]+ \| [\d.]+ \| [\d.]+ \| ([\d.]+)% \|"),
                           ("Embedding shift, seeds 1 and 2 (0.26)", r"\(([\d.]+) and [\d.]+ of the spread\)", r"\| seed 1 \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|"),
                           ("Embedding shift, seeds 1 and 2 (0.51)", r"\([\d.]+ and ([\d.]+) of the spread\)", r"\| seed 2 \| [\d.]+ \| [\d.]+ \| ([\d.]+) \|")):
        pv, sv = _paper_number(pat), _summary_number("gate_flip_summary.md", summ)
        not_recomputable(lbl, "needs encoder outputs, which no CSV stores; source is `gate_flip_mechanism.py` -> `results/gate_flip_summary.md`",
                         pv, sv)

    # ---- Table 5 and E4 text (multi_layout.csv; single-layout counts from gate_reflection.csv)
    ml = [r for r in read("multi_layout.csv") if r["row_type"] == "model"]
    def mrow(model, course):
        return sorted((r for r in ml if r["model"] == model and r["course"] == course), key=lambda r: int(r["training_seed"]))
    def tot(model, course, k="blocked_sunk", n="blocked_cases"):
        rs = mrow(model, course)
        return sum(int(r[k]) for r in rs), sum(int(r[n]) for r in rs)
    def span(model, course, col, scale=100, d=0):
        v = [half_up(scale * f(r[col])) if d == 0 else round(scale * f(r[col]), d) for r in mrow(model, course)]
        return [min(v), max(v)]
    claim("Table 5 original-only row", r"Original only & (\d+)/(\d+) & (\d+)/(\d+) & (\d+)--(\d+)% & (\d+)--(\d+)%",
          list(gsum("gate", "frozen_gate", lambda r: r["blocked"] == "1")) + list(gsum("gate_reflected", "frozen_gate", lambda r: r["blocked"] == "1"))
          + span("single_layout_gate", "gate_reflected", "median_miss_sensitive") + span("single_layout_gate", "gate_reflected", "share_closer_to_other_layout"))
    claim("Table 5 pooled row", r"Both, pooled\$\^\\dagger\$ & (\d+)/(\d+) & (\d+)/(\d+) & (\d+)--(\d+)% & (\d+)--(\d+)%",
          list(tot("two_layout_pooled", "gate")) + list(tot("two_layout_pooled", "gate_reflected"))
          + span("two_layout_pooled", "gate_reflected", "median_miss_sensitive") + span("two_layout_pooled", "gate_reflected", "share_closer_to_other_layout"))
    # Table 5's layout-sensitive columns are measured on Flipped; the E4 text gives the range over both boards
    pl_miss = sorted(half_up(100 * f(r["median_miss_sensitive"])) for c in ("gate", "gate_reflected") for r in mrow("two_layout_per_layout", c))
    pl_other = sorted(half_up(100 * f(r["share_closer_to_other_layout"])) for c in ("gate", "gate_reflected") for r in mrow("two_layout_per_layout", c))
    claim("Table 5 per-layout row (layout-sensitive miss and 'other' on Flipped)", r"Both, per layout\$\^\\ddagger\$ & (\d+)/(\d+) & (\d+)/(\d+) & (\d+)--(\d+)% & (\d+)--(\d+)%",
          list(tot("two_layout_per_layout", "gate")) + list(tot("two_layout_per_layout", "gate_reflected"))
          + span("two_layout_per_layout", "gate_reflected", "median_miss_sensitive") + span("two_layout_per_layout", "gate_reflected", "share_closer_to_other_layout"))
    claim("Table 5 caption: 434 layout-sensitive shots of 4,096 (the 4,096 is 2,048 starts x 2 shots in `multi_layout.shot_set`)",
          r"\((\d+) of a separate draw of ([\d,]+)\)", [int(ml[0]["sensitive_shots"]), 2 * 2048])
    claim("E4: pooled probe 30-34%, 3 of 90 and 11 of 90", r"only to (\d+)--(\d+)% of the width, and the models finished (\d+) of (\d+) blocked cases on Original and (\d+) of (\d+) on Flipped",
          span("two_layout_pooled", "gate", "probe_fit_median_error") + list(tot("two_layout_pooled", "gate")) + list(tot("two_layout_pooled", "gate_reflected")))
    pls = [(int(a["blocked_sunk"]), int(b["blocked_sunk"])) for a, b in zip(mrow("two_layout_per_layout", "gate"), mrow("two_layout_per_layout", "gate_reflected"))]
    claim("E4: per-layout 89 of 90 and 81 of 90; per model 30/30, 30/30, 29/21",
          r"finishes (\d+) of (\d+) blocked cases on Original and (\d+) of (\d+) on Flipped \(per model (\d+) and (\d+), (\d+) and (\d+), (\d+) and (\d+)\); seed 2 reaches only (\d+) of (\d+)",
          list(tot("two_layout_per_layout", "gate")) + list(tot("two_layout_per_layout", "gate_reflected")) + [x for p in pls for x in p] + [pls[2][1], 30])
    claim("E4: layout-sensitive miss 7-12% and 9-16% closer to the other stop (both boards)", r"miss by (\d+)--(\d+)% on both boards, and only (\d+)--(\d+)% of them",
          [pl_miss[0], pl_miss[-1], pl_other[0], pl_other[-1]])
    single_strokes = []
    for s in SEEDS:
        g = [r for r in gr if r["course"] == "gate" and r["planner"] == "frozen_gate" and r["training_seed"] == str(s) and r["sunk"] == "1"]
        single_strokes.append(mean(int(r["shots"]) for r in g))
    claim("E4: Original miss 7.1-8.7% vs 4.0-4.6%; strokes 2.4-3.1 vs 2.0-2.1",
          r"\(([\d.]+)--([\d.]+)% vs ([\d.]+)--([\d.]+)% all-shot miss\) and take more strokes \(([\d.]+)--([\d.]+) vs ([\d.]+)--([\d.]+)\)",
          span("two_layout_per_layout", "gate", "median_miss_all", 100, 1) + span("single_layout_gate", "gate", "median_miss_all", 100, 1)
          + span("two_layout_per_layout", "gate", "mean_shots_sunk", 1, 1) + [round(min(single_strokes), 1), round(max(single_strokes), 1)], 0.051)
    from multi_layout import PER_LAYOUT
    claim("E4: random shots per layout (`multi_layout.PER_LAYOUT`)", r"trained three models on ([\d,]+) random shots from each layout", PER_LAYOUT)
    claim("Abstract: 81 of 90 on the flipped layout; one model 21 of 30", r"reaches (\d+) of (\d+) on the flipped layout, .{0,40}?one model finishes only (\d+) of (\d+)",
          list(tot("two_layout_per_layout", "gate_reflected")) + [pls[2][1], 30])

    # ---- Figures 1-2 (results/gate_browser_trace.json)
    import json
    tr = json.loads((RESULTS / "gate_browser_trace.json").read_text())
    og, fg = tr["original_gate"], tr["flipped_gate"]
    rs = og["reference_scores"]
    s1 = og["episode"]["shots"][0]
    straight = [c for c in og["tee_grid"]["cells"] if c["angle_deg"] == 0]
    full = next(c for c in straight if c["power"] == 1)
    claim("Figure 1 caption: reference scores (tee, wall at cup height, opening, beside cup)",
          r"the tee ([\d.]+), against the wall at cup height ([\d.]+), in the opening ([\d.]+), beside the cup ([\d.]+)",
          [rs["tee"]["score"], rs["against_wall_cup_height"]["score"], rs["in_gap"]["score"], rs["beside_cup"]["score"]], 0.051)
    claim("Figure 1 caption: straight full-power forecast score 47.5, chosen forecast 19.95, miss 1.3%",
          r"forecast to stop back beside the tee, score ([\d.]+)\. The gold ring is the forecast for the chosen shot, score ([\d.]+)\. .{0,80}?stops ([\d.]+)% of the course width",
          [full["predicted_score"], s1["predicted_score"], 100 * s1["miss"]], 0.0051 + 0.045)
    claim("Section 2: straight-shot forecast range over ten powers (47.5-55.3) and reference scores 50.1, 53.7",
          r"\(score ([\d.]+); the real ball rebounds.{0,80}?stays between ([\d.]+) and ([\d.]+)\. .{0,80}?would score ([\d.]+), almost as badly as the tee's ([\d.]+)",
          [full["predicted_score"], min(c["predicted_score"] for c in straight), max(c["predicted_score"] for c in straight),
           rs["against_wall_cup_height"]["score"], rs["tee"]["score"]], 0.051)
    found = "forecasts the ball back beside the tee" in PAPER_TEXT
    PAPER.append(dict(label="Section 2: full-power straight forecast lies beside the tee (within 2% of width)"))
    PAPER[-1].update(paper="beside the tee" if found else "NOT FOUND in report.tex", computed=f"forecast ({full['forecast'][0]:.3f}, {full['forecast'][1]:.3f}), tee (0.15, 0.5)",
                     status="match" if found and np.hypot(full["forecast"][0] - 0.15, full["forecast"][1] - 0.5) < 0.02 else "MISMATCH")
    claim("Section 2: chosen shot score about 20, miss 1.3%, Spearman 0.978, 720 tee shots",
          r"about (\d+), for a full-power shot .{0,140}?stops ([\d.]+)% of the course width from the forecast .{0,200}?Over a grid of (\d+) tee shots .{0,140}?\(Spearman ([\d.]+)\)",
          [round(s1["predicted_score"]), 100 * s1["miss"], len(og["tee_grid"]["cells"]), og["tee_grid"]["spearman_predicted_vs_true"]], 0.051)
    f1, f2 = fg["episode"]["shots"][0], fg["episode"]["shots"][1]
    claim("Figure 2 caption: 63.9 vs 63.4 deg; shot-2 miss 42.6%", r"\(([\d.]+)\$\^\\circ\$ vs ([\d.]+)\$\^\\circ\$, full power\).{0,140}?([\d.]+)% away",
          [f1["angle_deg_up_is_positive"], s1["angle_deg_up_is_positive"], 100 * f2["miss"]], 0.051)
    found = "this model sinks on its third shot" in PAPER_TEXT
    PAPER.append(dict(label="Demo model sinks on its third shot (trace)", paper="third" if found else "NOT FOUND in report.tex",
                      computed=str(og["episode"]["strokes"]), status="match" if found and og["episode"]["sunk"] and og["episode"]["strokes"] == 3 else "MISMATCH"))

    # ---- ghost wall, appendices
    claim("Ghost/solid/zero-restitution ratios", r"The ratio is ([\d.]+) with a solid wall and ([\d.]+) with a ghost wall .{0,60}?zero restitution: ([\d.]+)\)",
          [mean(ghost["real wall"]), mean(ghost["ghost wall"]), mean(ghost["dead wall (zero restitution)"])], 0.005)
    claim("Appendix C per-seed ratios", r"The per-seed ratios are ([\d.]+), ([\d.]+), ([\d.]+) \(solid\), ([\d.]+), ([\d.]+), ([\d.]+) \(ghost\) and ([\d.]+), ([\d.]+), ([\d.]+)",
          ghost["real wall"] + ghost["ghost wall"] + ghost["dead wall (zero restitution)"], 0.0051)
    claim("Appendix B: top-bounce limit, unfolded bound, longest roll", r"=(0\.\d+)\$ from the top.{0,120}?-0\.04=(\d\.\d+)\$.{0,120}?\)=(0\.\d+)\$",
          [dense["top"], dense["unfolded"], dense["closed"]], 0.0005)
    claim("Appendix B: dense search 720,000 shots, closest stop 0.343", r"Of ([\d,]+) tee shots .{0,80}?the closest stops ([\d.]+) away",
          [N_ANGLES * N_POWERS, dense["closest"]], 0.0005)
    claim("Appendix B: grid 65,536 pairs, 32 two-shot finishes", r"all ([\d,]+) ordered pairs give (\d+) two-shot finishes on Gate",
          [len(__import__("stroke_efficiency").shot_grid()) ** 2, strokes["sim_counts"]["gate"][1]])
    seed1 = next(r for r in read("tee_routes.csv") if r["course"] == "gate" and r["selector"] == "learned" and r["seed"] == "1" and r["depth"] == "2")
    d1 = float(np.hypot(f(seed1["stop_x2"]) - COURSES["gate"].hole[0], f(seed1["stop_y2"]) - COURSES["gate"].hole[1]))
    claim("Appendix B: open-loop seed 1 stop 0.125 from cup; seed 0 first forecast miss 9.9%", r"seed 1 stopped ([\d.]+) from the cup, and seed 0's first forecast missed by ([\d.]+)%",
          [d1, strokes["miss"]["gate", "learned", "0", "2", 1]], [0.0005, 0.05])
    claim("Appendix B: closed-loop tee strokes, learned 3, 2, 2; map-based 3, 3, 2",
          r"the learned planner takes (\d+), (\d+) and (\d+) strokes \(seeds 0, 1, 2\) and the map-based planner (\d+), (\d+) and (\d+)",
          strokes["tee"]["gate", LEARN] + strokes["tee"]["gate", REF])
    claim("Appendix A: two-shot horizon finishes Gate 25 of 60", r"two-shot horizon does worse \(Gate (\d+) of (\d+)\)",
          list(count(ep, "episodes", "gate", "latent L2, H=2")["all"]))
    claim("Appendix E: Pocket data sweep 43/58/43 and fresh panel 41/46/39", r"give (\d+)%, (\d+)% and (\d+)% finishes \((\d+)%, (\d+)%, (\d+)% on a fresh panel\)",
          strokes["_sweep"]["main"] + strokes["_sweep"]["recheck"], 0.5)
    claim("Appendix E: wall-sensitive miss 8.47% -> 7.34%", r"wall-sensitive median miss falls from ([\d.]+)% to ([\d.]+)%", strokes["_sweep"]["wall"], 0.005)
    ps = {(r["planner"], r["course"]): r for r in read("planner_summary.csv")}
    phys_graph = count(ep, "factorial", "pocket", "physics, shot graph")["all"]
    phys_img = count(ep, "factorial", "pocket", "physics, latent L2")["all"]
    claim("Appendix E: graph 57% vs learned 48% (sd 20, 6); physics graph 92% vs image 100%",
          r"finishes (\d+)% of Pocket trials against (\d+)% for the plain learned planner \(seed SDs (\d+) and (\d+) points\), and (\d+)% vs (\d+)%",
          [100 * f(ps["shot graph replay, H=1", "pocket"]["success_mean"]), 100 * f(ps[LEARN, "pocket"]["success_mean"]),
           100 * f(ps["shot graph replay, H=1", "pocket"]["success_sd"]), 100 * f(ps[LEARN, "pocket"]["success_sd"]),
           100 * phys_graph[0] / phys_graph[1], 100 * phys_img[0] / phys_img[1]], 0.5)
    # model sizes, from the model code (instantiated, not trained)
    from model import Encoder, Predictor
    n_enc = sum(p.numel() for p in Encoder(32).parameters())
    n_pred = sum(p.numel() for p in Predictor(32).parameters())
    claim("Appendix A: encoder and predictor parameters", r"Encoder and predictor have ([\d,]+) and ([\d,]+) parameters", [n_enc, n_pred])
    claim("Section 3: starts per model in the planning benchmark (tee + 19)", r"the tee plus (\d+) random starts per model \((\d+) model--start pairs per course",
          [EPISODES - 1, len(SEEDS) * EPISODES])
    claim("Section 3: blocked pairs, Gate 37 and Slalom 45", r"(\d+) of 60 are blocked on Gate, (\d+) on Slalom",
          [blk[AIM, "episodes"]["gate"]["blocked"][1], blk[AIM, "episodes"]["slalom"]["blocked"][1]])
    # numbers stated in the paper that are training or design constants, not results
    flag("Training and design constants (60,000 shots, 4,000 updates, batch 256, lambda 0.09, 1,024 directions, 17 knots, CEM 300/30/6)",
         "configuration constants set in `model.py`, `plan.py` and `multi_layout.py`, not results, so there is nothing in `results/` to recompute them from")

    out("## 10. Paper's current numbers (`report/report.tex`)", "",
        "Each row is found in `report/report.tex` by a regular expression (after stripping TeX markup, `%`, braces and thousands "
        "separators) and compared with the value computed above from `results/`, the simulator, or the model code. `NOT FOUND` means "
        "the sentence has been reworded since this script was written; the pattern then needs updating. Tolerance is half a unit in "
        "the last printed digit. `CANNOT RECOMPUTE` rows give the reason; where the generating script's own summary file states the "
        "value, the paper's number is compared with it, but such rows are not counted as recomputed matches.", "")
    table(["Paper claim", "Paper says", "Computed here", "Status"], [[p["label"], p["paper"], p["computed"], p["status"]] for p in PAPER])


# ================================================================ main
def main() -> None:
    swap = section_action_swap()
    ep = load_episodes()
    blk = section_blocked(ep)
    pocket4 = section_pocket_four(ep)
    strokes = section_strokes(ep)
    dense = section_dense()
    pswap = section_pocket_swap()
    ghost = section_ghost()
    hold = section_holdout()
    flip = section_flipped()

    # extras the paper section needs
    LEARN, REF = "latent L2, H=1", "true physics, geodesic cost"
    strokes["_rows"] = {}
    for c in MAIN:
        for p in ("aim", LEARN, REF):
            d = ep["episodes", c, p]
            costs = [v[1] if v[0] else MAX_SHOTS + 1 for v in d.values()]
            paired = [d[k][1] - ep["episodes", c, REF][k][1] for k in d if d[k][0] and ep["episodes", c, REF][k][0]]
            strokes["_rows"][c, p] = dict(capped=mean(costs), extra=mean(paired),
                                          by={k: sum(1 for v in d.values() if v[0] and v[1] <= k) for k in (1, 2, 3, 5, 10)})
    tr = read("tee_routes.csv")
    strokes["_sunk"] = {s: next(r["sunk"] for r in tr if r["course"] == "gate" and r["selector"] == "learned"
                                and r["seed"] == str(s) and r["depth"] == "2") for s in SEEDS}
    he = read("pocket_holdout_episodes.csv")
    pswap["_diag"] = (sum(int(r["sunk"]) for r in he if r["physics_latent"] == "1"),
                      sum(int(r["sunk"]) for r in read("pocket_holdout_physics_latent.csv")),
                      sum(1 for r in he if r["physics_latent"] == "1"))
    refs = read("pocket_holdout_references.csv")
    hold["_refs"] = collections.Counter({(r["planner"], r["panel"]): 0 for r in refs})
    for r in refs:
        hold["_refs"][r["planner"], r["panel"]] += int(r["sunk"])
        hold["_refs"]["_n", r["panel"]] += 1 if r["planner"] == "direct_aim" else 0
    gr = [r for r in read("gate_reflection.csv") if r["course"] == "gate_reflected" and r["case_id"] != "0"]
    flip["_ref"] = (sum(int(r["sunk"]) for r in gr if r["planner"] == "direct_aim"),
                    sum(int(r["sunk"]) for r in gr if r["planner"] == "physics_path_length"))
    # pocket data sweep
    pd_ep = read("pocket_data_episodes.csv")
    pd_re = read("pocket_data_recheck.csv")
    pd_mod = read("pocket_data_models.csv")
    sizes = sorted({int(r["size"]) for r in pd_ep})
    main_rate = [mean(100 * mean(int(r["sunk"]) for r in pd_ep if int(r["size"]) == z and int(r["seed"]) == s and r["tee"] == "0")
                      for s in SEEDS) for z in sizes]
    re_rate = [mean(100 * mean(int(r["sunk"]) for r in pd_re if int(r["size"]) == z and int(r["seed"]) == s and r["tee"] == "0")
                    for s in SEEDS) for z in sizes]
    wall = [mean(100 * f(r["median_error_wall"]) for r in pd_mod if int(r["size"]) == z) for z in sizes]
    strokes["_sweep"] = dict(main=main_rate, recheck=re_rate, wall=[wall[0], wall[-1]])

    section_paper(swap, blk, pocket4, strokes, dense, pswap, ghost, hold, flip, ep)

    out("## 11. Pocket data-size sweep (appendix numbers)", "",
        "Sources: `pocket_data_episodes.csv` (uniform starts, `tee == 0`), `pocket_data_recheck.csv` (fresh panel), "
        "`pocket_data_models.csv` (`median_error_wall`). Mean over seeds.", "")
    table(["Distinct shots", "Success, main panel (%)", "Success, fresh panel (%)", "Wall-sensitive median error (%)"],
          [[f"{z:,}", f"{a:.1f}", f"{b:.1f}", f"{c:.2f}"] for z, a, b, c in zip(sizes, main_rate, re_rate, wall)])

    # ---------------------------------------------------------------- unreproducible items
    unrep = [
        ("Selected-shot audit: pooled matched-random medians and the ratio-of-medians CIs (Table 4)",
         "`results/selected_shots.csv` stores per-position random-shot medians only; the pooled values come from `selected_shots.py` "
         "and are compared with `results/selected_shots_summary.md` in section 10. Everything else in that audit (finishes, selected-shot "
         "misses, path shortening, forecast progress) is recomputed from the CSVs in section 10."),
        ("Flipped Gate embedding shift per model and the old probe's reading of flipped pictures",
         "needs encoder outputs, which no CSV stores; compared with `results/gate_flip_summary.md` in section 10."),
        ("`coverage_audit.py` '3,247 of 154,318 (2.1%)'", "not cited in the current paper; not rerun."),
        ("Weight/export fidelity (9.5e-6 weight diff)", "Node/Python export check (`demo/world_model_check.mjs`), not a results number."),
    ]
    out("## 12. Not reproducible from `results/` (listed, not computed)", "")
    for a, b in unrep:
        out(f"- {a}: {b}")
    out("")

    # ---------------------------------------------------------------- all checks
    bad = [c for c in CHECKS if not c["ok"]]
    pbad = [p for p in PAPER if p["status"] != "match" and not p["status"].startswith("CANNOT")]
    pna = [p for p in PAPER if p["status"].startswith("CANNOT")]
    pok = [p for p in PAPER if p["status"] == "match"]
    head = ["# Headline numbers", "",
            "Generated by `audit_numbers.py`; every figure below is computed by that script from `results/*.csv` or the "
            "simulator (`golf.py`). Re-run: `PYTHONDONTWRITEBYTECODE=1 .venv/bin/python audit_numbers.py`. The only typed numbers "
            "in the script are the *expected* values quoted from `docs/reviews/01_fable_initial_review.md` section 2, used for "
            "the mismatch list below.", "",
            "## 0. Mismatches against the review's section 2", "",
            f"Checks run: **{len(CHECKS)}**. Matched: **{len(CHECKS) - len(bad)}**. Mismatched: **{len(bad)}**.", ""]
    if bad:
        head += ["| Group | Quantity | Review expects | Computed | Source |", "|---|---|---|---|---|"]
        head += [f"| {c['group']} | {c['label']} | {show(c['expected'])} | {show(c['got'])} | {c['source']} |" for c in bad]
        head += [""]
    else:
        head += ["No mismatches: every value in section 2 that is derivable from `results/` or the simulator is reproduced "
                 "(items that cannot be derived are listed in section 12).", ""]
    head = head[:2] + [f"**Paper claims (`report/report.tex`, section 10): {len(PAPER)} checked. Recomputed and matching: {len(pok)}. "
                       f"Mismatched or not found: {len(pbad)}. Cannot be recomputed from `results/` (reason given in each row): {len(pna)}.**", ""] + head[2:]
    if pbad:
        head += ["## Paper claims that do not match", "", "| Paper claim | Paper says | Computed | Status |", "|---|---|---|---|"]
        head += [f"| {p['label']} | {p['paper']} | {p['computed']} | {p['status']} |" for p in pbad] + [""]
    if pna:
        head += ["## Paper claims this script cannot recompute", "", "| Paper claim | Paper says | Status |", "|---|---|---|"]
        head += [f"| {p['label']} | {p['paper']} | {p['status']} |" for p in pna] + [""]
    MD[:0] = head
    out("## 13. All comparisons against the review's section 2", "")
    table(["Group", "Quantity", "Review expects", "Computed", "Match", "Source"],
          [[c["group"], c["label"], show(c["expected"]), show(c["got"]), "yes" if c["ok"] else "**NO**", c["source"]] for c in CHECKS])
    (RESULTS / "headline_numbers.md").write_text("\n".join(MD) + "\n")
    print(f"checks {len(CHECKS)}, mismatches {len(bad)}; paper claims {len(PAPER)}, matching {len(pok)}, not matching {len(pbad)}, cannot recompute {len(pna)}")
    for c in bad:
        print("MISMATCH", c["group"], c["label"], show(c["expected"]), show(c["got"]))
    for p in pbad:
        print("PAPER", p["label"], "|", p["paper"], "|", p["computed"], "|", p["status"])


if __name__ == "__main__":
    main()
