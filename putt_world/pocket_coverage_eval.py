"""Freeze and score the same-layout Pocket coverage evaluation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace

import numpy as np
import torch

from evaluate import RESULTS
from factorial import decode, physics_planner
from golf import (
    BALL_RADIUS, HOLE_RADIUS, IMAGE_SIZE, geodesic_map, is_free, lookup, sample_free, simulate,
)
from model import RENDER_RADIUS, WorldModel, random_shots
from plan import MAX_SHOTS, aim_planner, latent_planner, run_episode, simulator_planner
from pocket_coverage_data import ARMS, CORE_RECTS, COURSE, GUARD, LIPS, SEEDS, core_distance, make_arms
from pocket_data import save_rows
from train_pocket_coverage import checked_state, checkpoint

PREFIX = "pocket_holdout"
HOLE = np.asarray(COURSE.hole)
EPISODES_PER_PANEL = 60
CORE_SHOTS_PER_LIP = 1500
CONTROL_SHOTS_PER_LIP = 600
CALIBRATION_SIZE = 4000
MATCH_TOLERANCE = 0.015
CASE_SEED = 765_301
SHOT_SEED = 765_302
CALIBRATION_SEED = 765_303
SEARCH_SEED = 765_320
DIAGNOSTIC_CASES_PER_LIP = 2
FROZEN_FILES = ("cases", "shots", "calibration", "references")


def load_rows(suffix):
    with (RESULTS / f"{PREFIX}_{suffix}.csv").open(newline="") as source:
        return list(csv.DictReader(source))


def write_rows(suffix, rows):
    save_rows(f"{PREFIX}_{suffix}.csv", rows)


def points(rows, prefix=""):
    return np.asarray([[float(row[prefix + "x"]), float(row[prefix + "y"])] for row in rows])


def position_row(position, prefix=""):
    return {prefix + "x": position[0], prefix + "y": position[1]}


def outside_cup(positions):
    return np.linalg.norm(positions - HOLE, axis=1) >= HOLE_RADIUS


def visible(positions):
    return (core_distance(positions) > GUARD).all(axis=1)


def blocked(positions):
    """Exact intersection of segments to the hole with inflated wall rectangles."""
    walls = np.asarray(COURSE.walls)
    low, high = walls[:, :2] - BALL_RADIUS, walls[:, 2:] + BALL_RADIUS
    origin = positions[:, None, :]
    direction = HOLE - origin
    parallel = direction == 0
    denom = np.where(parallel, 1.0, direction)
    t_low, t_high = (low - origin) / denom, (high - origin) / denom
    near = np.where(parallel, -np.inf, np.minimum(t_low, t_high)).max(axis=2)
    far = np.where(parallel, np.inf, np.maximum(t_low, t_high)).min(axis=2)
    valid = (~parallel | ((origin > low) & (origin < high))).all(axis=2)
    return (valid & (np.maximum(0.0, near) < np.minimum(1.0, far))).any(axis=1)


def sample_core(index, count, rng):
    rect = np.asarray(CORE_RECTS)[index]
    positions = rng.uniform(rect[:2], rect[2:], (count, 2))
    if not (is_free(COURSE, positions) & outside_cup(positions) & blocked(positions)).all():
        raise ValueError(f"Invalid {LIPS[index]} core start")
    return positions


def match_visible(core_starts, lip, rng):
    candidates = sample_free(COURSE, max(20_000, 40 * len(core_starts)), rng)
    mask = visible(candidates) & outside_cup(candidates) & blocked(candidates)
    mask &= (candidates[:, 1] < HOLE[1]) == (lip == "top")
    candidates = candidates[mask]
    distance = np.linalg.norm(candidates - HOLE, axis=1)
    selected = []
    for target in np.linalg.norm(core_starts - HOLE, axis=1):
        eligible = np.flatnonzero(np.abs(distance - target) <= MATCH_TOLERANCE)
        if not len(eligible):
            raise ValueError(f"No retained blocked match for {lip} at distance {target:.4f}")
        index = rng.choice(eligible)
        selected.append(candidates[index])
        distance[index] = np.inf
    return np.asarray(selected)


def make_cases():
    rng = np.random.default_rng(CASE_SEED)
    rows = []
    for i, lip in enumerate(LIPS):
        core = sample_core(i, EPISODES_PER_PANEL, rng)
        controls = match_visible(core, lip, rng)
        for panel, starts in (("core", core), ("retained_blocked", controls)):
            for j, pos in enumerate(starts):
                rows.append({"case_id": f"{panel}_{lip}_{j:03}", "panel": panel, "lip": lip,
                             "match_id": f"{lip}_{j:03}", **position_row(pos), "blocked": 1,
                             "search_seed": SEARCH_SEED + i * EPISODES_PER_PANEL + j,
                             "physics_latent": int(panel == "core" and j < DIAGNOSTIC_CASES_PER_LIP)})
    uniform = sample_free(COURSE, 2 * EPISODES_PER_PANEL, rng)
    uniform = uniform[outside_cup(uniform)][:EPISODES_PER_PANEL]
    if len(uniform) != EPISODES_PER_PANEL:
        raise ValueError("Uniform planning panel is too small")
    for j, (pos, is_blocked) in enumerate(zip(uniform, blocked(uniform))):
        rows.append({"case_id": f"uniform_{j:03}", "panel": "uniform", "lip": "", "match_id": "",
                     **position_row(pos), "blocked": int(is_blocked),
                     "search_seed": SEARCH_SEED + len(LIPS) * EPISODES_PER_PANEL + j,
                     "physics_latent": 0})
    return rows


def make_shots():
    rng = np.random.default_rng(SHOT_SEED)
    rows = []
    for i, lip in enumerate(LIPS):
        core = sample_core(i, CORE_SHOTS_PER_LIP, rng)
        controls = match_visible(core[:CONTROL_SHOTS_PER_LIP], lip, rng)
        for panel, start in (("core", core), ("retained_blocked", controls)):
            action = random_shots(len(start), rng)
            final, sunk = simulate(COURSE, start, action)
            wall_free, _ = simulate(replace(COURSE, walls=()), start, action)
            wall = np.linalg.norm(final - wall_free, axis=1) > 1e-6
            inside = (core_distance(final) == 0).any(axis=1)
            for j, (pos, a, end) in enumerate(zip(start, action, final)):
                rows.append({"shot_id": f"{panel}_{lip}_{j:04}", "panel": panel, "lip": lip,
                             **position_row(pos), **position_row(a, "action_"),
                             **position_row(end, "final_"), "sunk": int(sunk[j]),
                             "wall_changed": int(wall[j]), "final_in_core": int(inside[j])})
    return rows


def make_calibration():
    rng = np.random.default_rng(CALIBRATION_SEED)
    positions = sample_free(COURSE, 2 * CALIBRATION_SIZE, rng)
    positions = positions[visible(positions) & outside_cup(positions)][:CALIBRATION_SIZE]
    if len(positions) != CALIBRATION_SIZE:
        raise ValueError("Probe calibration panel is too small")
    return [{"point_id": i, **position_row(pos)} for i, pos in enumerate(positions)]


def validate_panels(cases, shots, calibration):
    if GUARD <= 2 * (RENDER_RADIUS + 0.5 / IMAGE_SIZE):
        raise ValueError("Guard is too small to separate rendered ball footprints")
    if not visible(np.asarray([COURSE.start, COURSE.hole])).all():
        raise ValueError("Guard intersects the tee or the goal")
    observation_positions = set()
    for rows, id_key in ((cases, "case_id"), (shots, "shot_id"), (calibration, "point_id")):
        ids = {row[id_key] for row in rows}
        if len(ids) != len(rows):
            raise ValueError(f"Duplicate {id_key}")
        pos = points(rows)
        if not (is_free(COURSE, pos) & outside_cup(pos)).all():
            raise ValueError(f"Invalid {id_key} positions")
        positions = {tuple(point) for point in pos}
        if len(positions) != len(pos) or positions & observation_positions:
            raise ValueError(f"Shared or repeated {id_key} positions")
        observation_positions.update(positions)
    case_matches = {row["match_id"]: row for row in cases if row["panel"] == "core"}
    for rows, core_count, retained_count in ((cases, EPISODES_PER_PANEL, EPISODES_PER_PANEL),
                                             (shots, CORE_SHOTS_PER_LIP, CONTROL_SHOTS_PER_LIP)):
        for i, lip in enumerate(LIPS):
            core = points([row for row in rows if row["panel"] == "core" and row["lip"] == lip])
            retained = points([row for row in rows if row["panel"] == "retained_blocked" and row["lip"] == lip])
            distance_delta = np.abs(np.linalg.norm(core[:retained_count] - HOLE, axis=1) -
                                    np.linalg.norm(retained - HOLE, axis=1))
            if (len(core) != core_count or len(retained) != retained_count or
                    not (core_distance(core)[:, i] == 0).all() or not visible(retained).all() or
                    not blocked(core).all() or not blocked(retained).all() or
                    not (distance_delta <= MATCH_TOLERANCE).all()):
                raise ValueError(f"Invalid {lip} core or retained comparison panel")
    for row in cases:
        if row["panel"] == "retained_blocked":
            match = case_matches[row["match_id"]]
            if row["search_seed"] != match["search_seed"]:
                raise ValueError("A retained case and its matched core case have different search seeds")
    if not np.array_equal(blocked(points(cases)), [bool(int(row["blocked"])) for row in cases]):
        raise ValueError("Stored blocked labels differ from the course geometry")
    if len([row for row in cases if row["panel"] == "uniform"]) != EPISODES_PER_PANEL:
        raise ValueError("Wrong number of uniform planning cases")
    selected = [row for row in cases if int(row["physics_latent"])]
    if len(selected) != len(LIPS) * DIAGNOSTIC_CASES_PER_LIP or any(row["panel"] != "core" for row in selected):
        raise ValueError("Unexpected physics/latent diagnostic subset")
    if len(calibration) != CALIBRATION_SIZE or not visible(points(calibration)).all():
        raise ValueError("Probe calibration includes withheld positions or has the wrong size")
    starts, actions, finals = (points(shots, prefix) for prefix in ("", "action_", "final_"))
    if not (np.linalg.norm(actions, axis=1) <= 1).all() or not is_free(COURSE, finals).all():
        raise ValueError("Invalid prediction actions or endpoints")
    final, sunk = simulate(COURSE, starts, actions)
    open_final, _ = simulate(replace(COURSE, walls=()), starts, actions)
    expected_flags = {
        "sunk": sunk,
        "wall_changed": np.linalg.norm(final - open_final, axis=1) > 1e-6,
        "final_in_core": (core_distance(final) == 0).any(axis=1),
    }
    if not np.allclose(finals, final, rtol=0, atol=1e-12):
        raise ValueError("Frozen prediction endpoints disagree with the simulator")
    for key, actual in expected_flags.items():
        if not np.array_equal(actual, [int(row[key]) for row in shots]):
            raise ValueError(f"Frozen prediction {key} flags disagree with the simulator")


def plan_cases(cases, planner, generator):
    rows = []
    for row, pos in zip(cases, points(cases)):
        generator.manual_seed(int(row["search_seed"]))
        outcome = run_episode(replace(COURSE, start=tuple(pos)), planner, max_shots=MAX_SHOTS)
        rows.append({**row, "sunk": int(outcome["sunk"]), "shots": outcome["shots"]})
    return rows


def run_references(cases):
    generator = torch.Generator()
    distance = geodesic_map(COURSE)
    planners = (
        ("direct_aim", aim_planner(COURSE)),
        ("physics_geodesic", simulator_planner(COURSE, lambda pos: lookup(distance, pos), 1, generator)),
    )
    rows = []
    for name, planner in planners:
        rows.extend({**row, "planner": name} for row in plan_cases(cases, planner, generator))
    return rows


def validate_oracle(rows):
    for lip in LIPS:
        selected = [row for row in rows if row["panel"] == "core" and row["lip"] == lip]
        counts = {name: sum(int(row["sunk"]) for row in selected if row["planner"] == name)
                  for name in ("direct_aim", "physics_geodesic")}
        oracle = counts["physics_geodesic"]
        if sum(row["planner"] == "physics_geodesic" for row in selected) != EPISODES_PER_PANEL:
            raise ValueError(f"Incomplete {lip} oracle results")
        print(f"{lip}: physics + geodesic {oracle}/{EPISODES_PER_PANEL}, "
              f"direct aim {counts['direct_aim']}/{EPISODES_PER_PANEL}", flush=True)
        if oracle < 0.9 * EPISODES_PER_PANEL:
            raise ValueError(f"Oracle success below 90% on the {lip} core panel")


def read_frozen():
    cases, shots, calibration, references = (load_rows(suffix) for suffix in FROZEN_FILES)
    validate_panels(cases, shots, calibration)
    for planner in ("direct_aim", "physics_geodesic"):
        observed = [{key: row[key] for key in cases[0]} for row in references if row["planner"] == planner]
        if observed != cases:
            raise ValueError(f"Frozen {planner} references do not match the planning cases")
    validate_oracle(references)
    return cases, shots, calibration


def preflight():
    exists = [(RESULTS / f"{PREFIX}_{suffix}.csv").is_file() for suffix in FROZEN_FILES]
    if all(exists):
        read_frozen()
        print("Verified existing frozen Pocket evaluation cases.", flush=True)
        return
    cases, shots, calibration = make_cases(), make_shots(), make_calibration()
    validate_panels(cases, shots, calibration)
    references = run_references(cases)
    validate_oracle(references)
    RESULTS.mkdir(exist_ok=True)
    outputs = list(zip(FROZEN_FILES, (cases, shots, calibration, references), exists))
    for suffix, rows, already_frozen in outputs:
        if already_frozen and load_rows(suffix) != [{key: str(value) for key, value in row.items()} for row in rows]:
            raise ValueError(f"Existing {suffix} manifest differs from the deterministic preflight")
    for suffix, rows, already_frozen in outputs:
        if not already_frozen:
            write_rows(suffix, rows)
    print(f"Froze {len(cases)} planning cases, {len(shots)} shots, and {len(calibration)} probe points.",
          flush=True)


def load_models(arms, frozen_positions):
    missing = [str(checkpoint(arm, seed)) for arm in arms for seed in SEEDS if not checkpoint(arm, seed).is_file()]
    if missing:
        raise SystemExit("Missing required checkpoints:\n" + "\n".join(missing))
    devices = set()
    for seed in SEEDS:
        datasets, _ = make_arms(seed)
        for arm in arms:
            path = checkpoint(arm, seed)
            data = datasets[arm]
            observed = {tuple(pos) for pos in np.concatenate([data["start"], data["final"]])}
            if observed & frozen_positions:
                raise ValueError(f"{path.name} has a training observation equal to a frozen case start or probe point")
            device = torch.load(path, map_location="cpu", weights_only=True).get("device")
            devices.add(device)
            if len(devices) > 1:
                raise ValueError("Coverage study checkpoints use mixed training devices")
            yield arm, seed, WorldModel(checked_state(arm, seed, data, device))


def predictions(model, shots, calibration, labels):
    start, action, final = (points(shots, prefix) for prefix in ("", "action_", "final_"))
    fit = points(calibration)
    design = np.c_[model.encode(fit).numpy(), np.ones(len(fit))]
    probe = np.linalg.lstsq(design, fit, rcond=None)[0]
    with torch.no_grad():
        predicted = decode(model.predictor(model.encode(start), torch.from_numpy(action).float()), probe)
    encoded = decode(model.encode(final), probe)
    error = np.linalg.norm(predicted - final, axis=1)
    encoded_error = np.linalg.norm(encoded - final, axis=1)
    stay_error = np.linalg.norm(start - final, axis=1)
    raw = [{**labels, **row, **position_row(p, "predicted_"), **position_row(e, "encoded_"),
            "error": err, "encoded_error": enc_err, "stay_error": stay}
           for row, p, e, err, enc_err, stay in zip(shots, predicted, encoded, error, encoded_error, stay_error)]
    stats = []
    panels, lips = (np.asarray([row[field] for row in shots]) for field in ("panel", "lip"))
    wall = np.asarray([bool(int(row["wall_changed"])) for row in shots])
    final_inside = np.asarray([bool(int(row["final_in_core"])) for row in shots])
    for panel in ("core", "retained_blocked"):
        for lip in ("pooled", *LIPS):
            base = (panels == panel) & ((lips == lip) if lip != "pooled" else True)
            for subset, eligible in (("all", base), ("wall_changed", base & wall),
                                     ("final_in_core", base & final_inside),
                                     ("final_outside_core", base & ~final_inside)):
                if eligible.any():
                    stats.append({**labels, "panel": panel, "lip": lip, "subset": subset,
                                  "n": int(eligible.sum()), "median_error": np.median(error[eligible]),
                                  "p90_error": np.quantile(error[eligible], 0.9),
                                  "median_encoded_error": np.median(encoded_error[eligible]),
                                  "median_stay_error": np.median(stay_error[eligible])})
    return raw, stats


def evaluate(diagnostic_only=False):
    cases, shots, calibration = read_frozen()
    frozen_positions = {tuple(pos) for pos in points(cases + shots + calibration).astype(np.float32)}
    episodes, raw, stats = [], [], []
    generator = torch.Generator()
    if diagnostic_only:
        cases = [row for row in cases if int(row["physics_latent"])]
    for arm, seed, model in load_models(ARMS, frozen_positions):
        labels = {"arm": arm, "seed": seed}
        if diagnostic_only:
            goal = model.encode(HOLE[None])[0]
            planner = physics_planner(COURSE, lambda pos: (model.encode(pos) - goal).square().sum(-1), generator)
        else:
            planner = latent_planner(model, HOLE, 1, generator)
            shot_rows, summary = predictions(model, shots, calibration, labels)
            raw.extend(shot_rows)
            stats.extend(summary)
        episodes.extend({**labels, **row} for row in plan_cases(cases, planner, generator))
        print(f"Scored {arm} seed {seed}", flush=True)
    if diagnostic_only:
        write_rows("physics_latent", episodes)
    else:
        write_rows("episodes", episodes)
        write_rows("prediction", raw)
        write_rows("prediction_summary", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--diagnostic", action="store_true", help="Run true physics with each model's latent goal cost")
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.preflight:
        preflight()
    else:
        evaluate(diagnostic_only=args.diagnostic)


if __name__ == "__main__":
    main()
