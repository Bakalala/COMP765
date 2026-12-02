"""Test whether a frozen world model predicts different shots from the same image."""

from dataclasses import replace

import numpy as np
import torch

from factorial import decode
from golf import COURSES, HOLE_RADIUS, sample_free, simulate
from model import load, random_shots
from pocket_data import save_rows
from train_models import SEEDS, path_for

STARTS = 2048
CALIBRATION = 4000
TEST_SEED = 765_401
CALIBRATION_SEED = 765_402


def starts_outside_hole(course, count, seed):
    candidates = sample_free(course, 2 * count, np.random.default_rng(seed))
    positions = candidates[np.linalg.norm(candidates - course.hole, axis=1) >= HOLE_RADIUS][:count]
    if len(positions) != count:
        raise ValueError(f"Not enough test starts on {course.name}")
    return positions


def measure(course, model, start, actions, final, calibration):
    calibration_latent = model.encode(calibration).numpy()
    design = np.c_[calibration_latent, np.ones(len(calibration))]
    probe = np.linalg.lstsq(design, calibration, rcond=None)[0]
    action_tensor = torch.from_numpy(actions).float()
    with torch.no_grad():
        predictions = decode(model.predictor(model.encode(start), action_tensor), probe)
    # The paired actions have the same start. Swap predictions within each
    # pair to change only which action is supplied for that shot.
    swapped = predictions.reshape(-1, 2, 2)[:, ::-1, :].reshape(-1, 2)
    decoded_true = decode(model.encode(final), probe)
    return {name: np.linalg.norm(landing - final, axis=1) for name, landing in (
        ("correct", predictions), ("swapped", swapped), ("stationary", start), ("encoded_true", decoded_true),
    )}


def main():
    torch.set_num_threads(3)
    rows = []
    for name in ("gate", "slalom", "pocket"):
        course = COURSES[name]
        start = np.repeat(starts_outside_hole(course, STARTS, TEST_SEED), 2, axis=0)
        actions = random_shots(len(start), np.random.default_rng(TEST_SEED + 2))
        final, _ = simulate(course, start, actions)
        open_final, _ = simulate(replace(course, walls=()), start, actions)
        wall = np.linalg.norm(final - open_final, axis=1) > 1e-6
        calibration = starts_outside_hole(course, CALIBRATION, CALIBRATION_SEED)
        for seed in SEEDS:
            model = load(path_for(name, seed))
            errors = measure(course, model, start, actions, final, calibration)
            errors["wall_ignored"] = np.linalg.norm(open_final - final, axis=1)
            for subset, selected in (("all", np.ones(len(start), dtype=bool)), ("wall_affected", wall)):
                rows.append({"course": name, "seed": seed, "subset": subset, "shots": int(selected.sum()),
                             **{f"median_{key}": float(np.median(value[selected])) for key, value in errors.items()}})
    save_rows("action_swap.csv", rows)


if __name__ == "__main__":
    main()
