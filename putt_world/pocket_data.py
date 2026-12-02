"""Measure how the number of distinct training shots affects Pocket."""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from evaluate import RESULTS
from factorial import decode, fit_probe
from golf import BALL_RADIUS, COURSES, HOLE_RADIUS, geodesic_map, in_rects, lookup, sample_free, simulate
from model import WorldModel, pick_device, random_shots, save, train
from plan import MAX_SHOTS, aim_planner, latent_planner, run_episode, simulator_planner
from train_models import CHECKPOINTS, SEEDS

SIZES = (5_000, 20_000, 60_000)
COURSE = COURSES["pocket"]
HOLE = np.asarray(COURSE.hole)
STEPS = 4_000
TEST_STARTS = 60
TEST_SHOTS = 6_000
SEARCH_SEED = 765_104
RECHECK_SEARCH_SEED = 765_204


def checkpoint(size: int, seed: int) -> Path:
    return CHECKPOINTS / "pocket_data" / f"pocket_{size}_seed{seed}.pt"


def checked_state(size: int, seed: int) -> dict:
    path = checkpoint(size, seed)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = {"course": COURSE.name, "seed": seed, "transitions": size, "dataset_pool": SIZES[-1],
                "steps": STEPS, "batch": 256, "lr": 1e-3, "latent_dim": 32, "weight": 0.09, "power_scale": 1.0}
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"{path.name} has incompatible {key}: {state.get(key)!r} (expected {value!r})")
    return state


def train_grid(device: torch.device) -> None:
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("Metal (MPS) is unavailable in this process.")
    for seed in SEEDS:
        for size in SIZES:
            path = checkpoint(size, seed)
            if path.exists():
                state = checked_state(size, seed)
                if state.get("device") != str(device):
                    raise ValueError(f"{path.name} was trained on {state.get('device')}, expected {device}")
                print(f"Reusing {path.name}", flush=True)
                continue
            print(f"Training Pocket: {size:,} shots, seed {seed}, {device}", flush=True)
            start = time.monotonic()
            state = train(COURSE.name, seed=seed, transitions=size, dataset_pool=SIZES[-1],
                          steps=STEPS, log_every=1_000, device=device)
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".tmp")
            save(state, temporary)
            temporary.replace(path)
            print(f"Saved {path.name} in {time.monotonic() - start:.0f}s", flush=True)


def planning_cases(case_seed: int = 765_102) -> tuple[np.ndarray, np.ndarray]:
    # All model seeds and data sizes see the same cases. The fixed tee is
    # reported separately from the uniformly sampled starts.
    rng = np.random.default_rng(case_seed)
    positions = sample_free(COURSE, TEST_STARTS + 40, rng)
    positions = positions[np.linalg.norm(positions - HOLE, axis=1) >= HOLE_RADIUS][:TEST_STARTS]
    if len(positions) != TEST_STARTS:
        raise RuntimeError("Could not sample enough positions outside the hole.")
    positions = np.vstack([COURSE.start, positions])
    fractions = np.linspace(0.0, 1.0, 128)[None, :, None]
    lines = positions[:, None] * (1 - fractions) + HOLE * fractions
    blocked = in_rects(lines.reshape(-1, 2), np.asarray(COURSE.walls), BALL_RADIUS)
    return positions, blocked.reshape(len(positions), -1).any(axis=1)


def evaluation_cases():
    positions, blocked = planning_cases()
    rng = np.random.default_rng(765_103)
    starts = sample_free(COURSE, TEST_SHOTS, rng)
    actions = random_shots(TEST_SHOTS, rng)
    final, _ = simulate(COURSE, starts, actions)
    unobstructed, _ = simulate(replace(COURSE, walls=()), starts, actions)
    wall_changed = np.linalg.norm(final - unobstructed, axis=1) > 1e-6
    return positions, blocked, starts, actions, final, wall_changed


def save_rows(filename: str, rows: list[dict]) -> None:
    target = RESULTS / filename
    temporary = target.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(target)


def model_episodes(model: WorldModel, size: int, seed: int, positions: np.ndarray, blocked: np.ndarray,
                   search_seed: int) -> list[dict]:
    generator = torch.Generator()
    choose = latent_planner(model, HOLE, 1, generator)
    rows = []
    for index, (position, is_blocked) in enumerate(zip(positions, blocked)):
        generator.manual_seed(search_seed + index)
        outcome = run_episode(replace(COURSE, start=tuple(position)), choose, MAX_SHOTS)
        rows.append({
            "size": size, "seed": seed, "start_id": index,
            "start_x": position[0], "start_y": position[1], "tee": int(index == 0),
            "blocked": int(is_blocked), "sunk": int(outcome["sunk"]), "shots": outcome["shots"],
        })
    return rows


def evaluate_grid(sizes: tuple[int, ...] = SIZES, seeds: tuple[int, ...] = SEEDS) -> None:
    positions, blocked, starts, actions, final, wall_changed = evaluation_cases()
    model_rows, episode_rows = [], []
    devices = set()
    for size in sizes:
        for seed in seeds:
            path = checkpoint(size, seed)
            if not path.exists():
                raise SystemExit(f"Missing trained model {path}")
            state = checked_state(size, seed)
            devices.add(state["device"])
            if len(devices) != 1:
                raise ValueError("Pocket sweep checkpoints were trained on different devices")
            model = WorldModel(state)
            episode_rows.extend(model_episodes(model, size, seed, positions, blocked, SEARCH_SEED))

            probe = fit_probe(model, COURSE, 765_105)
            with torch.no_grad():
                forecast = model.predictor(model.encode(starts), torch.as_tensor(actions, dtype=torch.float32))
            error = np.linalg.norm(decode(forecast, probe) - final, axis=1)
            encoded_error = np.linalg.norm(decode(model.encode(final), probe) - final, axis=1)
            stay_error = np.linalg.norm(starts - final, axis=1)
            row = {
                "size": size, "seed": seed, "test_shots": len(starts),
                "wall_changed_shots": int(wall_changed.sum()),
                "median_error_all": np.median(error),
                "median_error_wall": np.median(error[wall_changed]),
                "p90_error_wall": np.quantile(error[wall_changed], 0.9),
                "median_error_wall_stay": np.median(stay_error[wall_changed]),
                "median_error_wall_encoded": np.median(encoded_error[wall_changed]),
            }
            model_rows.append(row)
            print(f"Scored {size:,} shots, seed {seed}: wall median {row['median_error_wall']:.3f}", flush=True)

    RESULTS.mkdir(exist_ok=True)
    save_rows("pocket_data_models.csv", model_rows)
    save_rows("pocket_data_episodes.csv", episode_rows)


def evaluate_references() -> None:
    positions, blocked = planning_cases()
    generator = torch.Generator()
    geodesic = geodesic_map(COURSE)
    planners = {
        "direct aim": aim_planner(COURSE),
        "true physics, path-length cost": simulator_planner(
            COURSE, lambda points: lookup(geodesic, points), 1, generator),
    }
    rows = []
    for name, choose in planners.items():
        for index, (position, is_blocked) in enumerate(zip(positions, blocked)):
            generator.manual_seed(SEARCH_SEED + index)
            outcome = run_episode(replace(COURSE, start=tuple(position)), choose, MAX_SHOTS)
            rows.append({
                "planner": name, "start_id": index, "start_x": position[0], "start_y": position[1],
                "tee": int(index == 0), "blocked": int(is_blocked), "sunk": int(outcome["sunk"]),
                "shots": outcome["shots"],
            })
        sunk = sum(r["sunk"] for r in rows if r["planner"] == name and not r["tee"])
        print(f"{name}: {sunk}/{TEST_STARTS} uniform starts sunk", flush=True)
    RESULTS.mkdir(exist_ok=True)
    save_rows("pocket_data_reference.csv", rows)


def recheck() -> None:
    positions, blocked = planning_cases(case_seed=765_202)
    rows = []
    for size in SIZES:
        for seed in SEEDS:
            model = WorldModel(checked_state(size, seed))
            group = model_episodes(model, size, seed, positions, blocked, RECHECK_SEARCH_SEED)
            print(f"Recheck {size:,}, seed {seed}: {sum(r['sunk'] for r in group[1:])}/{TEST_STARTS} sunk", flush=True)
            rows.extend(group)
    RESULTS.mkdir(exist_ok=True)
    save_rows("pocket_data_recheck.csv", rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "mps"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate-only", action="store_true")
    mode.add_argument("--references-only", action="store_true")
    mode.add_argument("--recheck-only", action="store_true")
    options = parser.parse_args()
    torch.set_num_threads(3)
    if options.references_only:
        evaluate_references()
        return
    if options.recheck_only:
        recheck()
        return
    if not options.evaluate_only:
        train_grid(torch.device(options.device) if options.device else pick_device())
    evaluate_grid()
    evaluate_references()
    recheck()


if __name__ == "__main__":
    main()
