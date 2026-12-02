"""Compare strokes on paired starts and search a shared one- and two-shot grid."""

import csv

import numpy as np
import torch

from evaluate import RESULTS
from factorial import decode, fit_probe
from golf import COURSES, simulate
from model import load
from plan import MAX_SHOTS
from pocket_data import save_rows
from train_models import SEEDS, path_for

ANGLES = 32
POWERS = 8
CHUNK_SIZE = 4096
LEARNED = "latent L2, H=1"
REFERENCE = "true physics, geodesic cost"


def summarize_strokes():
    episodes = {}
    for seed in SEEDS:
        with (RESULTS / f"episodes_seed{seed}.csv").open() as source:
            for row in csv.DictReader(source):
                key = row["course"], row["planner"], seed, int(row["episode"])
                episodes[key] = int(row["shots"]), row["sunk"] == "1"

    rows = []
    for name in ("open", "gate", "slalom", "pocket"):
        for planner in ("aim", LEARNED, REFERENCE):
            records = [(shots, sunk, seed, episode)
                       for (course, method, seed, episode), (shots, sunk) in episodes.items()
                       if course == name and method == planner]
            refs = [(shots, episodes[name, REFERENCE, seed, episode][0])
                    for shots, sunk, seed, episode in records
                    if sunk and episodes[name, REFERENCE, seed, episode][1]]
            costs = [shots if sunk else MAX_SHOTS + 1 for shots, sunk, _, _ in records]
            rows.append({"course": name, "planner": planner, "trials": len(records),
                         **{f"sunk_by_{limit}": sum(sunk and shots <= limit for shots, sunk, _, _ in records)
                            for limit in (1, 2, 3, 5, MAX_SHOTS)},
                         "capped_mean_strokes": np.mean(costs), "paired_successes": len(refs),
                         "paired_mean_extra_strokes": np.mean([actual - ref for actual, ref in refs])})
    save_rows("stroke_efficiency.csv", rows)


def shot_grid():
    angles = np.linspace(0, 2 * np.pi, ANGLES, endpoint=False)
    powers = np.arange(1, POWERS + 1) / POWERS
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    return (directions[:, None] * powers[None, :, None]).reshape(-1, 2)


def describe(course, shots, first, second, valid, predictions=None):
    indices = [] if first is None else [first] if second is None else [first, second]
    pos = np.array(course.start)
    row = {"depth": len(indices) or 2, "sunk": int(valid)}
    for step in (1, 2):
        for name in ("action_x", "action_y", "stop_x", "stop_y", "forecast_x", "forecast_y"):
            row[f"{name}{step}"] = ""
    finished = False
    for step, index in enumerate(indices, start=1):
        action = shots[index]
        landing, sunk = simulate(course, pos[None], action[None])
        pos = landing[0]
        for name, value in zip(("action_x", "action_y", "stop_x", "stop_y"), (*action, *pos)):
            row[f"{name}{step}"] = value
        if predictions is not None:
            for name, value in zip(("forecast_x", "forecast_y"), predictions[step - 1]):
                row[f"{name}{step}"] = value
        if sunk[0]:
            finished = True
            break
    if finished != bool(valid):
        raise ValueError("Replay and grid search disagree on whether this route sinks")
    return row


@torch.inference_mode()
def best_forecast(course, model, actions, pair_first, pair_second):
    shot_tensor = torch.tensor(actions, dtype=torch.float32)
    start = model.encode(np.array([course.start]))
    goal = model.encode(np.array([course.hole]))
    one = model.predictor(start.expand(len(actions), -1), shot_tensor)
    one_best = ((one - goal).square().sum(dim=1)).argmin()
    best_score = float("inf")
    for start_index in range(0, len(pair_first), CHUNK_SIZE):
        stop_index = start_index + CHUNK_SIZE
        first = pair_first[start_index:stop_index]
        second = pair_second[start_index:stop_index]
        two = model.predictor(one[first], shot_tensor[second])
        scores = (two - goal).square().sum(dim=1)
        index = int(scores.argmin())
        if scores[index] < best_score:
            best_score = float(scores[index])
            pair_best = start_index + index
            two_best = two[index]
    probe = fit_probe(model, course, 765_411)
    return (int(one_best), decode(one[one_best, None], probe)), (
        pair_best, decode(torch.stack((one[pair_first[pair_best]], two_best)), probe))


def search_tees():
    actions = shot_grid()
    grid = np.arange(len(actions))
    first, second = np.repeat(grid, len(grid)), np.tile(grid, len(grid))
    rows = []
    for name in ("gate", "slalom", "pocket"):
        course = COURSES[name]
        stops, sunk_one = simulate(course, np.repeat([course.start], len(actions), axis=0), actions)
        _, sunk_two = simulate(course, stops[first], actions[second])
        sunk_two |= sunk_one[first]
        count = {"single_shot_solutions": int(sunk_one.sum()), "two_shot_solutions": int(sunk_two.sum())}
        if sunk_one.any():
            route = describe(course, actions, int(sunk_one.argmax()), None, True)
        elif sunk_two.any():
            index = int(sunk_two.argmax())
            route = describe(course, actions, first[index], second[index], True)
        else:
            route = describe(course, actions, None, None, False)
        rows.append({"course": name, "selector": "physics", "seed": "", **count, **route})
        for seed in SEEDS:
            model = load(path_for(name, seed))
            one, two = best_forecast(course, model, actions, first, second)
            routes = [describe(course, actions, one[0], None, sunk_one[one[0]], one[1]),
                      describe(course, actions, first[two[0]], second[two[0]], sunk_two[two[0]], two[1])]
            rows.extend({"course": name, "selector": "learned", "seed": seed, **count, **route} for route in routes)
        print(f"{name}: {count}", flush=True)
    save_rows("tee_routes.csv", rows)


if __name__ == "__main__":
    torch.set_num_threads(3)
    summarize_strokes()
    search_tees()
