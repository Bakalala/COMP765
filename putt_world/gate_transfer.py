"""Check an existing Gate checkpoint on a reflected divider, with no target training."""

import csv
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from golf import BALL_RADIUS, COURSES, HOLE_RADIUS, geodesic_map, in_rects, is_free, lookup, sample_free, simulate
from model import Renderer, load
from plan import aim_planner, cem, run_episode
from train_models import SEEDS, path_for

SOURCE = COURSES["gate"]
REFLECTED = replace(SOURCE, name="gate_reflected",
                    walls=tuple((x0, 1 - y1, x1, 1 - y0) for x0, y0, x1, y1 in SOURCE.walls))
START_SEED = 765_321
SEARCH_SEED = 765_322
STARTS = 60


def reflect(pos: np.ndarray) -> np.ndarray:
    return pos * np.array([1.0, -1.0]) + np.array([0.0, 1.0])


def cases() -> tuple[np.ndarray, np.ndarray]:
    candidates = sample_free(SOURCE, 2 * STARTS, np.random.default_rng(START_SEED))
    hole = np.array(SOURCE.hole)
    eligible = np.linalg.norm(candidates - hole, axis=1) > HOLE_RADIUS
    starts = np.vstack([SOURCE.start, candidates[eligible][:STARTS]])
    assert len(starts) == STARTS + 1 and is_free(REFLECTED, reflect(starts)).all()
    t = np.linspace(0, 1, 128)[None, :, None]
    lines = ((1 - t) * starts[:, None] + t * hole).reshape(-1, 2)
    blocked = in_rects(lines, np.asarray(SOURCE.walls), BALL_RADIUS).reshape(len(starts), -1).any(1)
    return starts, blocked


def choose_learned(model, hole, signs, generator):
    goal = model.encode(hole[None])[0]

    def choose(pos):
        z = model.encode(pos[None])

        def cost(actions):
            return (model.rollout(z, actions * signs)[:, -1] - goal).square().sum(-1)

        return (cem(cost, 1, generator=generator)[0] * signs).numpy()

    return choose


def choose_reference(course, signs, generator):
    distances = geodesic_map(course)

    def choose(pos):
        def cost(actions):
            shots = (actions[:, 0] * signs).numpy().astype(np.float64)
            final, sunk = simulate(course, np.repeat(pos[None], len(shots), axis=0), shots)
            return torch.from_numpy(np.where(sunk, -1.0, lookup(distances, final)))

        return (cem(cost, 1, generator=generator)[0] * signs).numpy()

    return choose


def main() -> None:
    torch.set_num_threads(3)
    starts, blocked = cases()
    rows = []
    for course, positions, signs in (
        (SOURCE, starts, torch.ones(2)),
        (REFLECTED, reflect(starts), torch.tensor([1.0, -1.0])),
    ):
        generator = torch.Generator()
        planners = [("direct_aim", "", aim_planner(course)),
                    ("physics_path_length", "", choose_reference(course, signs, generator))]
        # Rebuild the image renderer for the target before encoding observations and the goal.
        # The existing Gate weights and batch-normalization statistics stay frozen.
        for seed in SEEDS:
            model = load(path_for(SOURCE.name, seed))
            model.course = course
            model.render = Renderer(course, model.device)
            planners.append(("frozen_gate", seed, choose_learned(model, np.array(course.hole), signs, generator)))
        for planner, seed, choose in planners:
            for case_id, (start, obstructed) in enumerate(zip(positions, blocked)):
                generator.manual_seed(SEARCH_SEED + case_id)
                outcome = run_episode(replace(course, start=tuple(start)), choose)
                rows.append({"course": course.name, "planner": planner, "training_seed": seed, "case_id": case_id,
                             "start_x": start[0], "start_y": start[1], "blocked": int(obstructed),
                             "sunk": int(outcome["sunk"]), "shots": outcome["shots"]})
            count = sum(r["sunk"] for r in rows[-STARTS:])
            print(f"{course.name} {planner} {seed}: {count}/{STARTS} sunk from uniform starts", flush=True)
    path = Path(__file__).parent / "results" / "gate_reflection.csv"
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


if __name__ == "__main__":
    main()
