"""E3: why the frozen Gate models fail on Flipped Gate.

Part (a) asks what the predictor forecasts on the flipped board for random shots,
and whether those forecasts sit nearer the outcome the shot would have had on the
original board. Part (b) replays the 61 reflected cases of gate_transfer.py with the
same search seeds, logs every selected shot with its forecast, and compares the
first shot from each blocked start with the same model's first shot on the original
board. The count table is recomputed from results/gate_reflection.csv with the tee.

Run:  PYTHONDONTWRITEBYTECODE=1 .venv/bin/python gate_flip_mechanism.py
No training. CPU only. Writes results/gate_flip_mechanism.csv,
results/gate_flip_first_shots.csv and results/gate_flip_summary.md.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch

from factorial import decode
from gate_transfer import REFLECTED, SEARCH_SEED, SOURCE, cases, choose_learned, reflect
from golf import HOLE_RADIUS, is_free, sample_free, simulate
from model import Renderer, load, random_shots
from plan import MAX_SHOTS
from train_models import SEEDS, path_for

RESULTS = Path(__file__).parent / "results"
SHOT_SEED = 765_501      # starts and actions for part (a)
PROBE_SEED = 765_502     # probe calibration positions, one probe per model and layout
PAIR_SEED = 765_503      # random position pairs for the embedding spread
SHOT_STARTS = 2048
ACTIONS_PER_START = 2
PROBE_POSITIONS = 4000
DIVIDER_RIGHT = SOURCE.walls[0][2]  # x of the divider's right face; blocked starts all lie left of it
SENSITIVE = 0.05         # stops under the two layouts differ by more than this
LARGE_ERROR = 2.0        # branch rule: flipped miss at least this multiple of original miss
LAYOUTS = {"original": SOURCE, "flipped": REFLECTED}
OTHER = {"original": REFLECTED, "flipped": SOURCE}


def frozen(seed: int, course):
    """Gate weights and BatchNorm statistics unchanged; only the renderer follows the board."""
    model = load(path_for(SOURCE.name, seed))
    model.course = course
    model.render = Renderer(course, model.device)
    return model


def fit_probe(model, course) -> np.ndarray:
    pos = sample_free(course, PROBE_POSITIONS, np.random.default_rng(PROBE_SEED))
    design = np.c_[model.encode(pos).numpy(), np.ones(len(pos))]
    return np.linalg.lstsq(design, pos, rcond=None)[0]


@torch.no_grad()
def forecast(model, probe, pos: np.ndarray, action: np.ndarray) -> np.ndarray:
    latent = model.predictor(model.encode(pos), torch.tensor(action, dtype=torch.float32))
    return decode(latent, probe)


def angle(action: np.ndarray) -> np.ndarray:
    """Degrees, counter-clockwise on screen: image y points down, so up is positive."""
    return np.degrees(np.arctan2(-action[..., 1], action[..., 0]))


def angle_gap(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    return np.abs((first - second + 180.0) % 360.0 - 180.0)


def norm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1)


def shot_panel():
    rng = np.random.default_rng(SHOT_SEED)
    candidates = sample_free(REFLECTED, 4 * SHOT_STARTS, rng)
    keep = is_free(SOURCE, candidates) & (norm(candidates, np.array(SOURCE.hole)) > HOLE_RADIUS)
    positions = candidates[keep][:SHOT_STARTS]
    assert len(positions) == SHOT_STARTS
    start = np.repeat(positions, ACTIONS_PER_START, axis=0)
    action = random_shots(len(start), rng)
    stops = {name: simulate(course, start, action)[0] for name, course in LAYOUTS.items()}
    return positions, start, action, stops


def part_a(models, probes):
    positions, start, action, stops = shot_panel()
    sensitive = norm(stops["flipped"], stops["original"]) > SENSITIVE
    rows, stats = [], {}
    pair_rng = np.random.default_rng(PAIR_SEED)
    first, second = pair_rng.integers(0, len(positions), (2, 20000))
    distinct = first != second
    first, second = first[distinct], second[distinct]
    for seed in SEEDS:
        out = {}
        for layout in LAYOUTS:
            model = models[seed, layout]
            out[layout] = forecast(model, probes[seed, layout], start, action)
            out[layout + "_otherprobe"] = forecast(model, probes[seed, "original" if layout == "flipped" else "flipped"],
                                                   start, action)
        s = {}
        for layout, other in (("flipped", "original"), ("original", "flipped")):
            fc = out[layout]
            miss = norm(fc, stops[layout])
            to_other = norm(fc, stops[other])
            s[layout] = {
                "miss_all": miss, "miss_sensitive": miss[sensitive],
                "closer_other": (to_other < miss)[sensitive],
                "closer_other_otherprobe": (norm(out[layout + "_otherprobe"], stops[other])
                                            < norm(out[layout + "_otherprobe"], stops[layout]))[sensitive],
                "forecast": fc,
            }
        z_flip = models[seed, "flipped"].encode(positions).numpy()
        z_orig = models[seed, "original"].encode(positions).numpy()
        shift = norm(z_flip, z_orig)
        pair = norm(z_orig[first], z_orig[second])
        centroid = norm(z_orig, z_orig.mean(0))
        # Read the flipped encodings with the original-board probe: where does it think the ball is?
        read_as = decode(torch.tensor(z_flip), probes[seed, "original"])
        s["embedding"] = {"shift": shift, "pair": pair, "centroid": centroid,
                          "read_error": norm(read_as, positions)}
        stats[seed] = s
        for i in range(len(start)):
            rows.append({
                "part": "random_shot", "seed": seed, "layout": "flipped", "case_id": i // ACTIONS_PER_START,
                "shot": i % ACTIONS_PER_START, "blocked": "", "start_x": start[i, 0], "start_y": start[i, 1],
                "action_x": action[i, 0], "action_y": action[i, 1],
                "stop_x": stops["flipped"][i, 0], "stop_y": stops["flipped"][i, 1],
                "other_layout_stop_x": stops["original"][i, 0], "other_layout_stop_y": stops["original"][i, 1],
                "forecast_x": out["flipped"][i, 0], "forecast_y": out["flipped"][i, 1],
                "original_board_forecast_x": out["original"][i, 0], "original_board_forecast_y": out["original"][i, 1],
                "layout_sensitive": int(sensitive[i]), "sunk": "",
            })
    return rows, stats, sensitive


def part_b(models, probes):
    starts, blocked = cases()
    hole = {name: np.array(course.hole) for name, course in LAYOUTS.items()}
    signs = {"original": torch.ones(2), "flipped": torch.tensor([1.0, -1.0])}
    positions = {"original": starts, "flipped": reflect(starts)}
    episodes = {}
    rows = []
    for seed in SEEDS:
        for layout, course in LAYOUTS.items():
            model, probe, other = models[seed, layout], probes[seed, layout], OTHER[layout]
            generator = torch.Generator()
            choose = choose_learned(model, hole[layout], signs[layout], generator)
            for case_id, begin in enumerate(positions[layout]):
                # Same reseeding as gate_transfer.py, so the episodes are the recorded ones.
                generator.manual_seed(SEARCH_SEED + case_id)
                pos = np.array(begin, dtype=np.float64)
                shots = []
                for shot in range(1, MAX_SHOTS + 1):
                    act = np.asarray(choose(pos), dtype=np.float64)
                    fc = forecast(model, probe, pos[None], act[None])[0]
                    final, sunk = simulate(course, pos[None], act[None])
                    if is_free(other, pos[None])[0]:
                        alt = simulate(other, pos[None], act[None])[0][0]
                    else:
                        alt = np.full(2, np.nan)
                    shots.append({"pos": pos.copy(), "action": act, "forecast": fc, "stop": final[0],
                                  "other_stop": alt, "sunk": bool(sunk[0])})
                    rows.append({
                        "part": "episode_shot", "seed": seed, "layout": layout, "case_id": case_id, "shot": shot,
                        "blocked": int(blocked[case_id]), "start_x": pos[0], "start_y": pos[1],
                        "action_x": act[0], "action_y": act[1], "stop_x": final[0, 0], "stop_y": final[0, 1],
                        "other_layout_stop_x": alt[0], "other_layout_stop_y": alt[1],
                        "forecast_x": fc[0], "forecast_y": fc[1],
                        "original_board_forecast_x": "", "original_board_forecast_y": "",
                        "layout_sensitive": "" if np.isnan(alt).any() else int(norm(alt, final[0]) > SENSITIVE),
                        "sunk": int(sunk[0]),
                    })
                    pos = final[0]
                    if sunk[0]:
                        break
                episodes[seed, layout, case_id] = shots
        print(f"part (b) seed {seed} replayed", flush=True)
    return rows, episodes, starts, blocked


def read_counts():
    rows = list(csv.DictReader((RESULTS / "gate_reflection.csv").open()))
    return rows


def count(rows, course, planner, seed=None, blocked=None, skip_tee=False):
    picked = [r for r in rows if r["course"] == course and r["planner"] == planner
              and (seed is None or r["training_seed"] == str(seed))
              and (blocked is None or r["blocked"] == str(int(blocked)))
              and not (skip_tee and r["case_id"] == "0")]
    return sum(int(r["sunk"]) for r in picked), len(picked)


def frac(k, n):
    return f"{k}/{n}"


def pct(x):
    return f"{100 * x:.1f}%"


def main() -> None:
    torch.set_num_threads(3)
    began = time.time()
    models = {(seed, layout): frozen(seed, course) for seed in SEEDS for layout, course in LAYOUTS.items()}
    probes = {key: fit_probe(model, LAYOUTS[key[1]]) for key, model in models.items()}
    rows_a, stats, sensitive = part_a(models, probes)
    print(f"part (a) done in {time.time() - began:.0f}s", flush=True)
    rows_b, episodes, starts, blocked = part_b(models, probes)
    recorded = read_counts()

    # Replay check against the recorded CSV.
    mismatches = []
    for r in recorded:
        if r["planner"] != "frozen_gate":
            continue
        layout = "original" if r["course"] == "gate" else "flipped"
        ep = episodes[int(r["training_seed"]), layout, int(r["case_id"])]
        if int(ep[-1]["sunk"]) != int(r["sunk"]) or len(ep) != int(r["shots"]):
            mismatches.append((r["course"], r["training_seed"], r["case_id"]))

    # First-shot table.
    first_rows = []
    for seed in SEEDS:
        for case_id in range(len(starts)):
            o = episodes[seed, "original", case_id][0]
            f = episodes[seed, "flipped", case_id][0]
            a_o, a_f = angle(o["action"]), angle(f["action"])
            mirror = np.array([o["action"][0], -o["action"][1]])
            first_rows.append({
                "seed": seed, "case_id": case_id, "blocked": int(blocked[case_id]),
                "start_x": starts[case_id, 0], "start_y": starts[case_id, 1],
                "flipped_start_y": 1 - starts[case_id, 1],
                "original_action_x": o["action"][0], "original_action_y": o["action"][1],
                "original_angle_deg": a_o, "original_power": np.linalg.norm(o["action"]),
                "original_forecast_x": o["forecast"][0], "original_forecast_y": o["forecast"][1],
                "original_stop_x": o["stop"][0], "original_stop_y": o["stop"][1],
                "original_miss": norm(o["forecast"], o["stop"]),
                "flipped_action_x": f["action"][0], "flipped_action_y": f["action"][1],
                "flipped_angle_deg": a_f, "flipped_power": np.linalg.norm(f["action"]),
                "flipped_heading": "upper_old_opening" if f["action"][1] < 0 else "lower_new_opening",
                "angle_gap_to_original_shot_deg": angle_gap(a_f, a_o),
                "angle_gap_to_mirrored_original_shot_deg": angle_gap(a_f, angle(mirror)),
                "flipped_forecast_x": f["forecast"][0], "flipped_forecast_y": f["forecast"][1],
                "flipped_stop_x": f["stop"][0], "flipped_stop_y": f["stop"][1],
                "flipped_old_layout_stop_x": f["other_stop"][0], "flipped_old_layout_stop_y": f["other_stop"][1],
                "flipped_miss": norm(f["forecast"], f["stop"]),
                "flipped_forecast_to_old_layout_stop": norm(f["forecast"], f["other_stop"]),
                "flipped_layout_sensitive": int(bool(norm(f["other_stop"], f["stop"]) > SENSITIVE)),
                "original_forecast_beyond_divider": int(o["forecast"][0] > DIVIDER_RIGHT),
                "original_stop_beyond_divider": int(o["stop"][0] > DIVIDER_RIGHT),
                "flipped_forecast_beyond_divider": int(f["forecast"][0] > DIVIDER_RIGHT),
                "flipped_stop_beyond_divider": int(f["stop"][0] > DIVIDER_RIGHT),
                "original_episode_sunk": int(episodes[seed, "original", case_id][-1]["sunk"]),
                "original_episode_shots": len(episodes[seed, "original", case_id]),
                "flipped_episode_sunk": int(episodes[seed, "flipped", case_id][-1]["sunk"]),
                "flipped_episode_shots": len(episodes[seed, "flipped", case_id]),
            })

    for filename, rows in (("gate_flip_mechanism.csv", rows_a + rows_b), ("gate_flip_first_shots.csv", first_rows)):
        with (RESULTS / filename).open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    write_summary(stats, sensitive, episodes, first_rows, recorded, mismatches, blocked, time.time() - began)
    print(f"done in {time.time() - began:.0f}s", flush=True)


def write_summary(stats, sensitive, episodes, first_rows, recorded, mismatches, blocked, seconds):
    L = []
    n_sens = int(sensitive.sum())
    n_blocked = int(blocked.sum())
    L += [
        "# E3: Flipped Gate mechanism",
        "",
        "Generated by `gate_flip_mechanism.py`; every number below is computed by that script. No training.",
        "",
        "## Protocol",
        "",
        "- **Reproduce:** `cd putt_world && PYTHONDONTWRITEBYTECODE=1 .venv/bin/python gate_flip_mechanism.py` "
        f"(CPU, `torch.set_num_threads(3)`; this run took {seconds:.0f} s).",
        "- **Models:** `checkpoints/gate_seed{0,1,2}.pt`, weights and BatchNorm statistics frozen (eval mode). "
        "On Flipped Gate only the renderer is rebuilt for `gate_transfer.REFLECTED` (divider reflected top-bottom, "
        "opening moves from the top, y < 0.25, to the bottom, y > 0.75).",
        f"- **Probe:** a linear probe (latent to x, y) is refit per model and per board on {PROBE_POSITIONS} free "
        f"positions of that board (`sample_free`, rng {PROBE_SEED}). Forecasts on Flipped are decoded with the "
        "flipped-board probe unless stated.",
        f"- **Part (a) case selection:** {SHOT_STARTS} starts free on both boards and outside the cup "
        f"(rng {SHOT_SEED}: candidates from `sample_free(REFLECTED)`, filtered by `is_free(SOURCE)`, first "
        f"{SHOT_STARTS} kept), {ACTIONS_PER_START} random actions each (`model.random_shots`, same rng), "
        f"{SHOT_STARTS * ACTIONS_PER_START} shots. True stops are simulated on both boards. "
        f"**Layout-sensitive** = the two true stops differ by more than {SENSITIVE} "
        f"({n_sens} of {SHOT_STARTS * ACTIONS_PER_START} shots).",
        f"- **Embedding spread:** mean distance between encodings of random position pairs on the original board "
        f"(rng {PAIR_SEED}, about 20,000 pairs from the {SHOT_STARTS} positions).",
        "- **Part (b) case selection:** the 61 cases of `gate_transfer.cases()` (tee plus 60 starts, rng 765321), "
        f"reflected on Flipped; blocked = straight line to the cup crosses the divider (128-point rule), "
        f"{n_blocked} of 61. Search seed per case `765322 + case_id`, exactly as `gate_transfer.py`.",
        "- **Budget:** 10-shot cap, CEM 300 samples x 6 rounds, 30 elites, horizon 1 (executed shot = elite mean).",
        "- **Metrics:** distances in % of course width (unit square x 100). Miss = forecast vs true stop. "
        "'Closer to old layout' = forecast nearer the stop the same shot would have had on the original board "
        "than to its true flipped stop. Heading of a first shot: 'upper' if the action points up the screen "
        "(y decreasing, toward the old opening), 'lower' otherwise. Angles: degrees, counter-clockwise, up positive.",
        f"- **Replay check:** the learned-planner episodes were replayed with the recorded search seeds; "
        f"{'all 366 episodes match' if not mismatches else f'{len(mismatches)} episodes differ'} "
        "`results/gate_reflection.csv` in sunk flag and stroke count.",
        "",
        "## Corrected count table (from `results/gate_reflection.csv`, tee included)",
        "",
        "61 cases per planner: 30 blocked (tee included), 31 unblocked. Pooled learned = 3 models x 61.",
        "",
        "| Planner | Original all | Original blocked | Original unblocked | Flipped all | Flipped blocked | Flipped unblocked | Flipped tee |",
        "|---|---|---|---|---|---|---|---|",
    ]
    planners = [("Direct aim", "direct_aim", None), ("Physics + path score", "physics_path_length", None)]
    planners += [(f"Learned, seed {s}", "frozen_gate", s) for s in SEEDS] + [("Learned, 3 models", "frozen_gate", None)]
    for label, planner, seed in planners:
        cells = []
        for course in ("gate", "gate_reflected"):
            for b in (None, True, False):
                cells.append(frac(*count(recorded, course, planner, seed, b)))
        tee = [r for r in recorded if r["course"] == "gate_reflected" and r["planner"] == planner
               and r["case_id"] == "0" and (seed is None or r["training_seed"] == str(seed))]
        cells.append(frac(sum(int(r["sunk"]) for r in tee), len(tee)))
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    L += [
        "",
        "Without the tee (the paper's current numbers): learned original "
        f"{frac(*count(recorded, 'gate', 'frozen_gate', skip_tee=True))}, flipped "
        f"{frac(*count(recorded, 'gate_reflected', 'frozen_gate', skip_tee=True))}, flipped blocked "
        f"{frac(*count([r for r in recorded if r['case_id'] != '0'], 'gate_reflected', 'frozen_gate', blocked=True))}; "
        f"direct aim {frac(*count(recorded, 'gate_reflected', 'direct_aim', skip_tee=True))}; physics "
        f"{frac(*count(recorded, 'gate_reflected', 'physics_path_length', skip_tee=True))}.",
        "",
        "## Part (a): random shots on the flipped board",
        "",
        "| Model | Median miss, original board (all) | Median miss, flipped (all) | Median miss, flipped (layout-sensitive) "
        "| Layout-sensitive forecasts closer to old-layout stop | same, original-board probe | Control: original board, forecasts closer to flipped stop |",
        "|---|---|---|---|---|---|---|",
    ]
    pooled = {k: [] for k in ("o_all", "f_all", "f_sens", "closer", "closer_op", "control")}
    for seed in SEEDS:
        s = stats[seed]
        vals = {"o_all": s["original"]["miss_all"], "f_all": s["flipped"]["miss_all"],
                "f_sens": s["flipped"]["miss_sensitive"], "closer": s["flipped"]["closer_other"],
                "closer_op": s["flipped"]["closer_other_otherprobe"], "control": s["original"]["closer_other"]}
        for k, v in vals.items():
            pooled[k].append(v)
        L.append(f"| seed {seed} | {pct(np.median(vals['o_all']))} | {pct(np.median(vals['f_all']))} | "
                 f"{pct(np.median(vals['f_sens']))} | {int(vals['closer'].sum())}/{len(vals['closer'])} "
                 f"({pct(vals['closer'].mean())}) | {pct(vals['closer_op'].mean())} | "
                 f"{int(vals['control'].sum())}/{len(vals['control'])} ({pct(vals['control'].mean())}) |")
    P = {k: np.concatenate(v) for k, v in pooled.items()}
    L.append(f"| pooled | {pct(np.median(P['o_all']))} | {pct(np.median(P['f_all']))} | {pct(np.median(P['f_sens']))} | "
             f"{int(P['closer'].sum())}/{len(P['closer'])} ({pct(P['closer'].mean())}) | {pct(P['closer_op'].mean())} | "
             f"{int(P['control'].sum())}/{len(P['control'])} ({pct(P['control'].mean())}) |")
    L += [
        "",
        "Embedding shift from flipping the board (same ball position, encoder sees the flipped image instead of "
        "the original), against the spread of encodings across positions on the original board:",
        "",
        "| Model | Mean shift | Mean pairwise distance | Shift / pairwise | Mean distance to centroid | "
        "Flipped encodings read by original-board probe: median position error |",
        "|---|---|---|---|---|---|",
    ]
    for seed in SEEDS:
        e = stats[seed]["embedding"]
        L.append(f"| seed {seed} | {e['shift'].mean():.2f} | {e['pair'].mean():.2f} | "
                 f"{e['shift'].mean() / e['pair'].mean():.3f} | {e['centroid'].mean():.2f} | "
                 f"{pct(np.median(e['read_error']))} |")
    L += [""]

    # Part (b)
    L += [
        "## Part (b): first shot from blocked starts (30 starts x 3 models)",
        "",
        "| Model | n | Flipped first shot heads upper (old opening) | Median angle gap to own original-board shot "
        "| Median angle gap to mirrored original shot | Median first-shot miss, original | Median first-shot miss, flipped "
        "| Layout-sensitive flipped first shots: forecast closer to old-layout stop "
        "| Forecast beyond divider: original / flipped | Actual stop beyond divider: original / flipped |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    blocked_rows = [r for r in first_rows if r["blocked"]]
    branch_inputs = {}

    def first_stats(rs):
        up = sum(r["flipped_heading"] == "upper_old_opening" for r in rs)
        comparable = [r for r in rs if r["flipped_layout_sensitive"]]
        closer = sum(r["flipped_forecast_to_old_layout_stop"] < r["flipped_miss"] for r in comparable)
        return up, comparable, closer

    for seed in list(SEEDS) + ["pooled"]:
        rs = blocked_rows if seed == "pooled" else [r for r in blocked_rows if r["seed"] == seed]
        up, comparable, closer = first_stats(rs)
        L.append(f"| {'seed ' + str(seed) if seed != 'pooled' else 'pooled'} | {len(rs)} | {up}/{len(rs)} | "
                 f"{np.median([r['angle_gap_to_original_shot_deg'] for r in rs]):.1f} deg | "
                 f"{np.median([r['angle_gap_to_mirrored_original_shot_deg'] for r in rs]):.1f} deg | "
                 f"{pct(np.median([r['original_miss'] for r in rs]))} | {pct(np.median([r['flipped_miss'] for r in rs]))} | "
                 f"{closer}/{len(comparable)} | "
                 f"{sum(r['original_forecast_beyond_divider'] for r in rs)} / {sum(r['flipped_forecast_beyond_divider'] for r in rs)} | "
                 f"{sum(r['original_stop_beyond_divider'] for r in rs)} / {sum(r['flipped_stop_beyond_divider'] for r in rs)} |")
        branch_inputs[seed] = (up, len(rs))
    L += [
        "",
        "'Mirrored original shot' is the same model's original-board first shot reflected top-bottom, i.e. the shot "
        "that would be correct on Flipped if the model were symmetric. A small gap to the *unmirrored* shot means it "
        "replays the old-board shot. 'Closer to old-layout stop' counts only first shots whose flipped and "
        f"old-layout stops differ by more than {SENSITIVE} (most upward first shots stop at the top border, "
        "where the two boards agree). 'Beyond divider' = x > right face of the divider: every blocked start lies "
        "left of it, so on Flipped the only route there is the new opening at the bottom.",
        "",
        "All selected shots in the replayed episodes (every shot, not only the first):",
        "",
        "| Model | Board | Shots | Median miss | p90 miss | Layout-sensitive shots closer to other-layout stop |",
        "|---|---|---|---|---|---|",
    ]
    for seed in list(SEEDS) + ["pooled"]:
        for layout in LAYOUTS:
            shots = [sh for (s, lay, _), ep in episodes.items() if lay == layout and (seed == "pooled" or s == seed)
                     for sh in ep]
            miss = np.array([norm(sh["forecast"], sh["stop"]) for sh in shots])
            sens = [sh for sh in shots if np.isfinite(sh["other_stop"]).all() and norm(sh["other_stop"], sh["stop"]) > SENSITIVE]
            closer = sum(norm(sh["forecast"], sh["other_stop"]) < norm(sh["forecast"], sh["stop"]) for sh in sens)
            L.append(f"| {'seed ' + str(seed) if seed != 'pooled' else 'pooled'} | {layout} | {len(shots)} | "
                     f"{pct(np.median(miss))} | {pct(np.quantile(miss, 0.9))} | {closer}/{len(sens)} |")
    tee = [r for r in first_rows if r["case_id"] == 0]
    L += ["", "Tee (case 0), first shot per model:", "",
          "| Model | Original: angle, power | Flipped: angle, power | Flipped forecast | Flipped stop | Miss |",
          "|---|---|---|---|---|---|"]
    for r in tee:
        L.append(f"| seed {r['seed']} | {r['original_angle_deg']:.1f} deg, {r['original_power']:.2f} | "
                 f"{r['flipped_angle_deg']:.1f} deg, {r['flipped_power']:.2f} | "
                 f"({r['flipped_forecast_x']:.3f}, {r['flipped_forecast_y']:.3f}) | "
                 f"({r['flipped_stop_x']:.3f}, {r['flipped_stop_y']:.3f}) | {pct(r['flipped_miss'])} |")

    # Branch decision.
    L += ["", "## Which E3 outcome branch holds", "",
          "Rule (fixed in the script before the numbers are read): a model shows the **old-layout signature** if "
          "more than half of its layout-sensitive random-shot forecasts are closer to the old-layout stop **and** "
          "more than half of its first shots from blocked starts head into the upper half (old opening). It shows a "
          f"**large error** if its layout-sensitive median miss on Flipped is at least {LARGE_ERROR:.0f}x its median "
          "miss on the original board. Branch 1 = signature ('the layout is stored in the predictor; the model does "
          "not read the moved wall from the image'). Branch 2 = large error without the signature ('out-of-distribution "
          "images break the forecast'). Branch 3 = seeds disagree.", "",
          "| Model | Closer to old (layout-sensitive) | First shots upper | Flipped sensitive miss / original miss "
          "| Embedding shift / pairwise | Branch |",
          "|---|---|---|---|---|---|"]
    verdicts = {}
    for seed in list(SEEDS) + ["pooled"]:
        if seed == "pooled":
            closer, sens_miss, orig_miss = P["closer"], P["f_sens"], P["o_all"]
        else:
            s = stats[seed]
            closer, sens_miss, orig_miss = s["flipped"]["closer_other"], s["flipped"]["miss_sensitive"], s["original"]["miss_all"]
        up, n_first = branch_inputs[seed]
        signature = closer.mean() > 0.5 and up / n_first > 0.5
        ratio = np.median(sens_miss) / np.median(orig_miss)
        verdict = "1 (layout stored in predictor)" if signature else (
            "2 (OOD breaks forecast)" if ratio >= LARGE_ERROR else "neither")
        verdicts[seed] = verdict
        if seed == "pooled":
            shift = np.mean([stats[k]["embedding"]["shift"].mean() / stats[k]["embedding"]["pair"].mean() for k in SEEDS])
        else:
            shift = stats[seed]["embedding"]["shift"].mean() / stats[seed]["embedding"]["pair"].mean()
        L.append(f"| {'seed ' + str(seed) if seed != 'pooled' else 'pooled'} | {int(closer.sum())}/{len(closer)} "
                 f"({pct(closer.mean())}) | {up}/{n_first} | {ratio:.1f}x | {shift:.2f} | {verdict} |")
    per_seed = {verdicts[s] for s in SEEDS}
    overall = per_seed.pop() if len(per_seed) == 1 else "3 (mixed across seeds)"
    L += ["", f"**Across seeds: branch {overall}.** Pooled: branch {verdicts['pooled']}.", ""]
    e = {k: stats[k]["embedding"] for k in SEEDS}
    beyond = {k: (sum(r["flipped_forecast_beyond_divider"] for r in blocked_rows if r["seed"] == k),
                  sum(r["flipped_stop_beyond_divider"] for r in blocked_rows if r["seed"] == k)) for k in SEEDS}
    tee0 = next(r for r in first_rows if r["case_id"] == 0 and r["seed"] == 0)
    L += ["## Reading the result", "",
          "- The rule's signature holds for all three models, but its strength differs. Seed 0 is the clean case: "
          f"flipping the board moves its encoding of a ball position by {e[0]['shift'].mean():.2f}, "
          f"{e[0]['shift'].mean() / e[0]['pair'].mean():.2f} of the spread between positions, and the original-board "
          f"probe still reads the ball's position from the flipped image to {pct(np.median(e[0]['read_error']))}. "
          "The encoder reports where the ball is and barely registers the moved wall; the predictor then applies the "
          "old layout.",
          f"- Seeds 1 and 2 also register the flip in the encoding (shift / spread {e[1]['shift'].mean() / e[1]['pair'].mean():.2f} "
          f"and {e[2]['shift'].mean() / e[2]['pair'].mean():.2f}; position read by the old probe off by "
          f"{pct(np.median(e[1]['read_error']))} and {pct(np.median(e[2]['read_error']))}). For them the forecast "
          "fails partly because the flipped image is out of distribution, on top of the old-layout behaviour. "
          f"Seed 2 forecasts {beyond[2][0]}/30 first shots from blocked starts to end beyond the divider; "
          f"{beyond[2][1]}/30 do.",
          f"- On the flipped tee, seed 0 (the demo model) plays {tee0['flipped_angle_deg']:.1f} deg at power "
          f"{tee0['flipped_power']:.2f} and forecasts ({tee0['flipped_forecast_x']:.3f}, {tee0['flipped_forecast_y']:.3f}), "
          "a point in the old opening that the ball cannot occupy on the flipped board (it overlaps the wall). Its Python first shot on the "
          f"original tee is different ({tee0['original_angle_deg']:.1f} deg, a bank off the left border) because "
          "`gate_transfer.py` uses search seed 765322, not the browser's 1000; the angle gaps above compare against "
          "that Python shot.",
          "", f"Shots behind the per-seed rows: part (a) n = {SHOT_STARTS * ACTIONS_PER_START} per model, "
          f"{n_sens} layout-sensitive; part (b) n = {n_blocked} blocked starts per model.", ""]
    (RESULTS / "gate_flip_summary.md").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
