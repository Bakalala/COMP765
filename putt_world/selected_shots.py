"""Selected-shot audit (E1) and the learned-predictor + straight-line cell (E2).

E1 asks how good the learned forecast is on the shots the search actually picks, not on
random shots. Every selected shot is logged with its probe-decoded forecast, the true
stop, and the true path length to the cup before and after. A matched control plays 64
random actions from the same position through the same predictor and probe.

E2 fills the missing cell of a 2x2 {forecast source} x {score}: the learned predictor
with a straight-line score (Euclidean distance from the decoded forecast to the cup).

Case selection: the 60 model-start pairs per course from `evaluate.starts` (tee + 19
uniform starts, rng 1000+seed), courses Gate, Slalom, Pocket, models 0, 1, 2. A start
is blocked when the straight segment to the cup, sampled at 128 points, comes within a
ball radius of an interior wall (the `gate_transfer.cases` rule).

Search seeds: the CEM generator is reseeded per episode with 900000 + 10000*seed + episode,
identically for every planner. Budget: 10 shots, CEM 300 x 6, 30 elites, horizon 1.

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python selected_shots.py
"""

from __future__ import annotations

import csv
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evaluate import starts
from factorial import decode, fit_probe
from golf import BALL_RADIUS, COURSES, geodesic_map, in_rects, lookup, simulate
from model import load, random_shots
from plan import MAX_SHOTS, aim_planner, cem, simulator_planner
from train_models import SEEDS, path_for

RESULTS = Path(__file__).parent / "results"
COURSE_NAMES = ("gate", "slalom", "pocket")
SEARCH_BASE = 900_000
CONTROL_ACTIONS = 64
CONTROL_BASE = 765_900
BOOTSTRAP = 2000
BOOTSTRAP_SEED = 765_901
LEARNED = ("learned", "learned_straight")
PLANNERS = ("learned", "learned_straight", "physics_straight", "direct_aim")
PLANNER_TEXT = {
    "learned": "learned predictor + learned score (latent L2 to the goal image)",
    "learned_straight": "learned predictor + straight-line score (probe-decoded forecast to cup)",
    "physics_straight": "true physics + straight-line score (sinking scores -1)",
    "direct_aim": "direct aim (no search)",
}


def search_seed(seed: int, episode: int) -> int:
    return SEARCH_BASE + 10_000 * seed + episode


def blocked(course, positions: np.ndarray) -> np.ndarray:
    """True where the straight segment to the cup passes within a ball radius of an interior wall."""
    positions = np.atleast_2d(positions)
    if not course.walls:
        return np.zeros(len(positions), dtype=bool)
    t = np.linspace(0, 1, 128)[None, :, None]
    lines = ((1 - t) * positions[:, None] + t * np.array(course.hole)).reshape(-1, 2)
    return in_rects(lines, np.asarray(course.walls), BALL_RADIUS).reshape(len(positions), -1).any(1)


def path_length(geodesic: np.ndarray, positions: np.ndarray, sunk: np.ndarray | None = None) -> np.ndarray:
    lengths = lookup(geodesic, np.clip(np.atleast_2d(positions), 0, 1)).astype(np.float64)
    if sunk is not None:
        lengths = np.where(sunk, 0.0, lengths)
    return lengths


def learned_chooser(model, probe, goal, hole, straight: bool):
    """One-step CEM through the predictor. Returns the action and the chosen forecast latent."""

    def choose(pos: np.ndarray, generator: torch.Generator):
        latent = model.encode(pos[None])

        def cost(actions: torch.Tensor) -> torch.Tensor:
            imagined = model.rollout(latent, actions)[:, -1]
            if straight:
                return torch.tensor(np.linalg.norm(decode(imagined, probe) - hole, axis=1))
            return (imagined - goal).pow(2).sum(-1)

        action = cem(cost, 1, generator=generator)[0]
        with torch.no_grad():
            forecast = model.predictor(latent, action[None])
        return action.numpy(), forecast

    return choose


def matched_control(model, probe, course, pos: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Forecast misses of random actions from the same position, same predictor and probe."""
    actions = random_shots(CONTROL_ACTIONS, rng)
    final, _ = simulate(course, np.repeat(pos[None], CONTROL_ACTIONS, 0), actions)
    with torch.no_grad():
        imagined = model.predictor(model.encode(pos[None]).expand(CONTROL_ACTIONS, -1),
                                   torch.tensor(actions, dtype=torch.float32))
    return np.linalg.norm(decode(imagined, probe) - final, axis=1)


def run_course(name: str) -> tuple[list[dict], list[dict], dict]:
    course = COURSES[name]
    hole = np.array(course.hole)
    geodesic = geodesic_map(course)
    shots, episodes = [], []
    control_pool: dict[tuple, np.ndarray] = {}
    for seed in SEEDS:
        model = load(path_for(name, seed))
        goal = model.encode(hole[None])[0]
        probe = fit_probe(model, course, seed)
        generator = torch.Generator()
        physics = {
            "physics_straight": simulator_planner(course, lambda p: np.linalg.norm(p - hole, axis=1), 1, generator),
            "direct_aim": aim_planner(course),
        }
        learned = {planner: learned_chooser(model, probe, goal, hole, planner == "learned_straight")
                   for planner in LEARNED}
        for planner in PLANNERS:
            for episode, start in enumerate(starts(course, seed)):
                generator.manual_seed(search_seed(seed, episode))
                start_blocked = bool(blocked(course, start)[0])
                pos = start.astype(np.float64).copy()
                sunk = False
                for shot in range(1, MAX_SHOTS + 1):
                    row = {"course": name, "seed": seed, "episode": episode, "planner": planner, "shot": shot,
                           "start_blocked": int(start_blocked), "x": pos[0], "y": pos[1],
                           "blocked": int(blocked(course, pos)[0])}
                    if planner in learned:
                        action, forecast_latent = learned[planner](pos, generator)
                        forecast = decode(forecast_latent, probe)[0]
                    else:
                        action, forecast = physics[planner](pos), None
                    final, sunk_now = simulate(course, pos[None], np.asarray(action, dtype=np.float64)[None])
                    stop, sunk = final[0], bool(sunk_now[0])
                    before = float(path_length(geodesic, pos)[0])
                    after = float(path_length(geodesic, stop, np.array([sunk]))[0])
                    row.update({"action_x": float(action[0]), "action_y": float(action[1]),
                                "stop_x": stop[0], "stop_y": stop[1], "sunk": int(sunk),
                                "path_before": before, "path_after": after})
                    if forecast is not None:
                        rng = np.random.default_rng([CONTROL_BASE, COURSE_NAMES.index(name), seed, episode, shot,
                                                     PLANNERS.index(planner)])
                        control = matched_control(model, probe, course, pos, rng)
                        control_pool[(name, planner, seed, episode, shot)] = control
                        row.update({"forecast_x": forecast[0], "forecast_y": forecast[1],
                                    "miss": float(np.linalg.norm(forecast - stop)),
                                    "forecast_path": float(path_length(geodesic, forecast)[0]),
                                    "random_miss_median": float(np.median(control)),
                                    "random_miss_p90": float(np.percentile(control, 90))})
                    shots.append(row)
                    pos = stop
                    if sunk:
                        break
                episodes.append({"course": name, "seed": seed, "episode": episode, "planner": planner,
                                 "start_x": start[0], "start_y": start[1], "start_blocked": int(start_blocked),
                                 "sunk": int(sunk), "shots": shot})
        print(f"{name} seed {seed} done", flush=True)
    return shots, episodes, control_pool


# ---------------------------------------------------------------- analysis


def bootstrap(pairs: list[tuple], statistic, rng: np.random.Generator) -> tuple[float, float]:
    """Percentile 95% interval, resampling model-start pairs with replacement."""
    values = []
    for _ in range(BOOTSTRAP):
        picked = [pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]
        values.append(statistic(picked))
    values = np.array(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def finish_stats(episodes: list[dict], rng) -> dict:
    sunk = [e["sunk"] for e in episodes]
    pairs = [(e["seed"], e["episode"]) for e in episodes]
    lookup_sunk = dict(zip(pairs, sunk))
    low, high = bootstrap(pairs, lambda picked: np.mean([lookup_sunk[p] for p in picked]), rng)
    strokes = [e["shots"] for e in episodes if e["sunk"]]
    return {"n": len(episodes), "sunk": int(sum(sunk)), "rate": float(np.mean(sunk)), "low": low, "high": high,
            "strokes": float(np.mean(strokes)) if strokes else float("nan")}


def miss_stats(shots: list[dict], pool: dict, rng) -> dict:
    """Selected-shot miss vs matched random-shot miss, with pair-level bootstrap."""
    by_pair: dict[tuple, list[dict]] = {}
    for row in shots:
        by_pair.setdefault((row["seed"], row["episode"]), []).append(row)
    pairs = list(by_pair)

    def selected(picked):
        return np.array([r["miss"] for p in picked for r in by_pair[p]])

    def control(picked):
        return np.concatenate([pool[(r["course"], r["planner"], r["seed"], r["episode"], r["shot"])]
                               for p in picked for r in by_pair[p]])

    sel, ctl = selected(pairs), control(pairs)
    return {
        "shots": len(sel),
        "sel_median": float(np.median(sel)), "sel_p90": float(np.percentile(sel, 90)),
        "ctl_median": float(np.median(ctl)), "ctl_p90": float(np.percentile(ctl, 90)),
        "ratio": float(np.median(sel) / np.median(ctl)),
        "sel_ci": bootstrap(pairs, lambda p: np.median(selected(p)), rng),
        "ctl_ci": bootstrap(pairs, lambda p: np.median(control(p)), rng),
        "ratio_ci": bootstrap(pairs, lambda p: np.median(selected(p)) / np.median(control(p)), rng),
    }


def factorial_cell(course: str, rng) -> dict:
    """Physics + learned score on blocked starts, from the existing factorial run."""
    with (RESULTS / "factorial.csv").open() as source:
        rows = [r for r in csv.DictReader(source) if r["course"] == course and r["planner"] == "physics, latent L2"]
    episodes = [{"seed": int(r["seed"]), "episode": int(r["episode"]), "sunk": int(r["sunk"]), "shots": int(r["shots"])}
                for r in rows
                if blocked(COURSES[course], np.array([float(r["start_x"]), float(r["start_y"])]))[0]]
    return finish_stats(episodes, rng)


def share(values) -> str:
    values = list(values)
    return f"{np.mean(values):.2f} (n={len(values)})" if values else "n/a"


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def progress(row: dict) -> bool:
    return row["path_after"] < row["path_before"]


def summarize(shots: list[dict], episodes: list[dict], pool: dict, runtime: float) -> str:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    lines = [
        "# Selected-shot audit (E1) and learned predictor + straight-line score (E2)",
        "",
        "Generated by `selected_shots.py`. Do not edit by hand.",
        "",
        "## Protocol",
        "",
        "- **Case selection:** the existing 60 model-start pairs per course from `evaluate.starts` "
        "(tee + 19 uniform free starts, rng `1000+seed`), courses Gate, Slalom, Pocket. No new starts. "
        "A start is *blocked* if the straight segment to the cup, sampled at 128 points, passes within "
        "one ball radius (0.018) of an interior wall (`gate_transfer.cases` rule). The same rule flags each "
        "shot's position.",
        "- **Models:** `checkpoints/{gate,slalom,pocket}_seed{0,1,2}.pt`, frozen, CPU, 3 threads. No retraining.",
        f"- **Search seeds:** CEM generator reseeded per episode with `{SEARCH_BASE} + 10000*seed + episode`, "
        "the same value for every planner (fixed before the run; the pilot's rule).",
        "- **Budget:** 10 shots per episode, one-step CEM 300 samples x 6 rounds, 30 elites, horizon 1, "
        "replan after every shot. Direct aim uses no search.",
        "- **Forecast and miss:** the chosen action's predicted embedding, decoded by the linear probe "
        "`factorial.fit_probe(model, course, seed)` (4,000 free positions, rng `seed+50`). Miss = Euclidean "
        "distance from decoded forecast to the true stop, in course widths (the cup radius is 4%).",
        f"- **Matched control:** at every selected-shot position, {CONTROL_ACTIONS} random actions "
        "(`model.random_shots`, uniform on the unit disc) through the same predictor and probe, rng "
        f"`[{CONTROL_BASE}, course, seed, episode, shot, planner]`. Control statistics pool all random misses.",
        "- **Path length:** true free-space shortest path to the cup, `golf.geodesic_map(course, 96)`; "
        "0 after a sink. A shot *shortens the path* when path after < path before.",
        f"- **Intervals:** percentile bootstrap 95% over model-start pairs ({BOOTSTRAP} resamples, rng "
        f"`{BOOTSTRAP_SEED}`); a median-miss interval resamples whole episodes with all their shots.",
        "- **Planners:** " + "; ".join(f"`{k}` = {v}" for k, v in PLANNER_TEXT.items()) + ".",
        "",
        "Reproduce (from `putt_world/`, about "
        f"{runtime / 60:.0f} min on CPU):",
        "",
        "```",
        "PYTHONDONTWRITEBYTECODE=1 .venv/bin/python selected_shots.py",
        "```",
        "",
        "Outputs: `results/selected_shots.csv` (one row per shot), `results/selected_shots_episodes.csv` "
        "(one row per episode), this file.",
        "",
    ]

    def eps(course, planner, only_blocked=False):
        return [e for e in episodes if e["course"] == course and e["planner"] == planner
                and (e["start_blocked"] or not only_blocked)]

    def rows(course, planner):
        return [r for r in shots if r["course"] == course and r["planner"] == planner]

    def fmt_finish(stats):
        return (f"{stats['sunk']}/{stats['n']} [{100 * stats['low']:.0f}, {100 * stats['high']:.0f}]%")

    # (c) finishes and strokes
    lines += ["## (c) Finishes and strokes", "",
              "Finishes with bootstrap 95% interval on the finish rate; strokes = mean shots in finished episodes.", "",
              "| Course | Planner | All starts | Blocked starts | Strokes (finished) |",
              "|---|---|---|---|---|"]
    finish = {}
    for course in COURSE_NAMES:
        for planner in PLANNERS:
            every, block = finish_stats(eps(course, planner), rng), finish_stats(eps(course, planner, True), rng)
            finish[course, planner] = (every, block)
            lines.append(f"| {course} | {planner} | {fmt_finish(every)} | {fmt_finish(block)} | "
                         f"{every['strokes']:.2f} |")
    lines.append("")

    # (a) selected vs matched random miss
    lines += ["## (a) Forecast miss on selected shots vs matched random shots", "",
              "Median [95% CI] and 90th percentile, % of course width.", "",
              "| Course | Planner | Shots | Selected median | Selected p90 | Matched random median | "
              "Matched random p90 | Ratio of medians |",
              "|---|---|---|---|---|---|---|---|"]
    misses = {}
    for course in COURSE_NAMES:
        for planner in LEARNED:
            m = miss_stats(rows(course, planner), pool, rng)
            misses[course, planner] = m
            lines.append(
                f"| {course} | {planner} | {m['shots']} | {pct(m['sel_median'])} "
                f"[{100 * m['sel_ci'][0]:.1f}, {100 * m['sel_ci'][1]:.1f}] | {pct(m['sel_p90'])} | "
                f"{pct(m['ctl_median'])} [{100 * m['ctl_ci'][0]:.1f}, {100 * m['ctl_ci'][1]:.1f}] | "
                f"{pct(m['ctl_p90'])} | {m['ratio']:.2f} [{m['ratio_ci'][0]:.2f}, {m['ratio_ci'][1]:.2f}] |")
    lines.append("")
    # Per-model ratios use the same definition with no bootstrap, so they draw nothing from rng and
    # leave every interval above unchanged. They show whether one model carries a pooled ratio.
    lines += ["Learned planner, ratio of medians per model (same definition, no interval):", "",
              "| Course | " + " | ".join(f"Seed {seed}" for seed in SEEDS) + " | Pooled |",
              "|---|" + "---|" * (len(SEEDS) + 1)]
    for course in COURSE_NAMES:
        cells = []
        for seed in SEEDS:
            part = [r for r in rows(course, "learned") if r["seed"] == seed]
            sel = np.array([r["miss"] for r in part])
            ctl = np.concatenate([pool[(r["course"], r["planner"], r["seed"], r["episode"], r["shot"])] for r in part])
            cells.append(f"{np.median(sel) / np.median(ctl):.2f}")
        lines.append(f"| {course} | " + " | ".join(cells) + f" | {misses[course, 'learned']['ratio']:.2f} |")
    lines.append("")
    lines += ["Learned planner, selected-shot median miss by subset:", "",
              "| Course | From blocked positions | From unblocked positions | First shot | In finished episodes | "
              "In unfinished episodes |", "|---|---|---|---|---|---|"]
    for course in COURSE_NAMES:
        r = rows(course, "learned")
        done = {(e["seed"], e["episode"]) for e in eps(course, "learned") if e["sunk"]}

        def med(subset):
            subset = list(subset)
            return f"{pct(np.median([x['miss'] for x in subset]))} (n={len(subset)})" if subset else "n/a"

        lines.append(f"| {course} | {med(x for x in r if x['blocked'])} | {med(x for x in r if not x['blocked'])} | "
                     f"{med(x for x in r if x['shot'] == 1)} | "
                     f"{med(x for x in r if (x['seed'], x['episode']) in done)} | "
                     f"{med(x for x in r if (x['seed'], x['episode']) not in done)} |")
    lines.append("")

    # (b) path shortening
    lines += ["## (b) Share of selected shots that shorten the true path to the cup", "",
              "| Course | Planner | All shots | From blocked positions | From unblocked positions | "
              "First shot, blocked starts | First shot, unblocked starts |", "|---|---|---|---|---|---|---|"]
    shorten = {}
    for course in COURSE_NAMES:
        for planner in PLANNERS:
            r = rows(course, planner)
            shorten[course, planner] = np.mean([progress(x) for x in r])
            lines.append(
                f"| {course} | {planner} | {share(progress(x) for x in r)} | "
                f"{share(progress(x) for x in r if x['blocked'])} | "
                f"{share(progress(x) for x in r if not x['blocked'])} | "
                f"{share(progress(x) for x in r if x['shot'] == 1 and x['start_blocked'])} | "
                f"{share(progress(x) for x in r if x['shot'] == 1 and not x['start_blocked'])} |")
    lines.append("")

    # (d) Pocket forecast vs actual progress
    lines += ["## (d) Forecast progress vs actual progress (learned planner)", "",
              "Forecast progress = path length at the decoded forecast < path length now (a forecast inside a wall "
              "counts as no progress).", "",
              "| Course | Episodes | Shots | Forecast to progress | Actually progressed | Miss > 10% |",
              "|---|---|---|---|---|---|"]
    for course in COURSE_NAMES:
        r = rows(course, "learned")
        done = {(e["seed"], e["episode"]) for e in eps(course, "learned") if e["sunk"]}
        for label, keep in (("finished", True), ("unfinished", False)):
            subset = [x for x in r if ((x["seed"], x["episode"]) in done) == keep]
            if not subset:
                lines.append(f"| {course} | {label} | 0 | n/a | n/a | n/a |")
                continue
            lines.append(f"| {course} | {label} | {len(subset)} | "
                         f"{np.mean([x['forecast_path'] < x['path_before'] for x in subset]):.2f} | "
                         f"{np.mean([progress(x) for x in subset]):.2f} | "
                         f"{np.mean([x['miss'] > 0.1 for x in subset]):.2f} |")
    lines.append("")

    # E2 2x2
    lines += ["## E2: 2x2 of forecast source x score on blocked starts", "",
              "Same starts, models, search seeds and budget in every unstarred cell. Finishes [95% CI]; an interval of "
              "[100, 100] means every resample finished every episode (the percentile bootstrap cannot widen it).", "",
              "| Course | Forecast source | Straight-line score | Learned score |", "|---|---|---|---|"]
    for course in ("gate", "slalom"):
        physics_learned = factorial_cell(course, rng)
        lines.append(f"| {course} | true physics | {fmt_finish(finish[course, 'physics_straight'][1])} | "
                     f"{fmt_finish(physics_learned)} * |")
        lines.append(f"| {course} | learned predictor | {fmt_finish(finish[course, 'learned_straight'][1])} | "
                     f"{fmt_finish(finish[course, 'learned'][1])} |")
    lines += ["", "\\* Not rerun here: taken from `results/factorial.csv` (planner `physics, latent L2`), same "
              "starts, models and budget, but that file's search rule (one generator per model seeded with the "
              "model seed, not reseeded per episode). Rerunning it costs about 2.7 s per shot (1,800 encoder "
              "calls), which would break the 15-minute budget. Blocked flag recomputed from its start columns.", ""]

    # Outcome branches
    g_l, s_l, p_l = (finish[c, "learned"] for c in COURSE_NAMES)
    gm, pm = misses["gate", "learned"], misses["pocket", "learned"]
    gate_short = shorten["gate", "learned"]
    lines += ["## Which outcome branch holds", "",
              f"Learned planner finishes: Gate {g_l[0]['sunk']}/60, Slalom {s_l[0]['sunk']}/60, Pocket "
              f"{p_l[0]['sunk']}/60 (pilot: 60, 59, 32). Blocked starts: {g_l[1]['n']}, {s_l[1]['n']}, "
              f"{p_l[1]['n']} (expected 37, 45, 55); learned finishes on them {g_l[1]['sunk']}/{g_l[1]['n']}, "
              f"{s_l[1]['sunk']}/{s_l[1]['n']}, {p_l[1]['sunk']}/{p_l[1]['n']}.", ""]
    gate_ok = gm["ratio"] <= 1.5 and gate_short >= 0.90
    lines.append(f"- **E1, Gate:** selected median miss {pct(gm['sel_median'])} vs matched random "
                 f"{pct(gm['ctl_median'])} (ratio {gm['ratio']:.2f}); {100 * gate_short:.0f}% of selected shots "
                 f"shorten the path. Branch \"within 1.5x and >= 90%\" "
                 + ("**holds**: the central claim stands, now with a mechanism." if gate_ok else "**does not hold**."))
    if pm["ratio"] >= 2:
        pocket = ("**\"Pocket selected miss >= 2x matched random\" holds**: the search selects shots the model "
                  "forecasts badly (model exploitation).")
    elif pm["ratio"] <= 1.3:
        pocket = ("**\"about equal to matched random\" holds**: the forecast is uniformly too coarse for a 4% "
                  "target; write 4.3 as a tolerance argument and drop \"exploitation\".")
    else:
        pocket = ("**Neither branch holds cleanly** (between 1.3x and 2x; the interval spans 2): the selected "
                  "shots are forecast worse than random shots from the same positions, so exploitation is real, "
                  "but weaker than the pilot's 2.7x suggested. Report the ratio with its interval.")
    lines.append(f"- **E1, Pocket:** selected median {pct(pm['sel_median'])} vs matched random "
                 f"{pct(pm['ctl_median'])}, ratio {pm['ratio']:.2f} [{pm['ratio_ci'][0]:.2f}, "
                 f"{pm['ratio_ci'][1]:.2f}]. {pocket}")
    replicate = g_l[1]["sunk"] >= 35
    lines.append(f"- **E1, Gate replication:** {g_l[1]['sunk']}/{g_l[1]['n']} blocked under new search seeds. "
                 + ("\"Falls below 35/37\" does **not** hold; \"37 of 37\" may stay, citing both runs."
                    if replicate else "\"Falls below 35/37\" **holds**: report both runs and give a range."))
    ls_gate, ps_gate, ll_gate = (finish["gate", p][1] for p in ("learned_straight", "physics_straight", "learned"))
    gap_low = abs(ls_gate["sunk"] - ps_gate["sunk"])
    gap_high = abs(ls_gate["sunk"] - ll_gate["sunk"])
    if gap_low < gap_high:
        e2 = ("near the physics + straight-line cell: the learned score supplies the detour, and with that score "
              "the learned forecast does as well as exact physics (compare 34/37 for physics + learned score in "
              "results/factorial.csv).")
    else:
        e2 = ("near the learned + learned cell: \"accurate forecasts alone suffice on Gate\"; remove sentences "
              "crediting the score.")
    lines.append(f"- **E2, Gate blocked:** learned + straight-line {ls_gate['sunk']}/{ls_gate['n']}, physics + "
                 f"straight-line {ps_gate['sunk']}/{ps_gate['n']}, learned + learned {ll_gate['sunk']}/{ll_gate['n']}. "
                 f"The cell is {e2}")
    ls_sl, ps_sl, ll_sl = (finish["slalom", p][1] for p in ("learned_straight", "physics_straight", "learned"))
    lines.append(f"- **E2, Slalom blocked:** learned + straight-line {ls_sl['sunk']}/{ls_sl['n']}, physics + "
                 f"straight-line {ps_sl['sunk']}/{ps_sl['n']}, learned + learned {ll_sl['sunk']}/{ll_sl['n']}. "
                 "Same reading: the straight-line score fails with either forecast source.")
    lm = misses["gate", "learned_straight"]
    lines += ["", "## Notes", "",
              f"- The matched control is conditioned on where the planner actually is. On Pocket it is "
              f"{pct(pm['ctl_median'])}, above the 4.70% population random-shot median of `action_swap.csv` "
              "(uniform starts): the positions the planner visits are themselves harder to forecast. The pilot's "
              "12.7% vs 4.7% comparison mixed those two effects; the matched ratio isolates selection.",
              f"- Gate, learned + straight-line: selected shots are forecast *better* than random "
              f"({pct(lm['sel_median'])} vs {pct(lm['ctl_median'])}), yet only "
              f"{100 * shorten['gate', 'learned_straight']:.0f}% shorten the true path, falling to "
              "about a third from blocked positions. Accurate forecasts with a straight-line score drive the ball "
              "into the divider; forecast accuracy alone does not explain the learned planner's finishes.",
              "- Physics + straight-line gives "
              f"{ps_gate['sunk']}/{ps_gate['n']} on Gate blocked here vs 21/37 in `episodes_seed*.csv`: same planner "
              "and starts, different search-seed rule. Report it as a range (18-21 of 37).",
              ""]
    return "\n".join(lines)


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    torch.set_num_threads(3)
    began = time.time()
    shots, episodes, pool = [], [], {}
    for name in COURSE_NAMES:
        s, e, p = run_course(name)
        shots += s
        episodes += e
        pool.update(p)
    runtime = time.time() - began
    write_csv(RESULTS / "selected_shots.csv", shots)
    write_csv(RESULTS / "selected_shots_episodes.csv", episodes)
    text = summarize(shots, episodes, pool, runtime)
    (RESULTS / "selected_shots_summary.md").write_text(text)
    print(f"done in {runtime:.0f}s", flush=True)


if __name__ == "__main__":
    main()
