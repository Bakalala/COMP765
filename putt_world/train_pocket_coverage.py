"""Train paired Pocket wall-interaction coverage models."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from model import train
from pocket_coverage_data import ARMS, COURSE, DATA_SIZE, SEEDS, make_arms
from train_models import CHECKPOINTS

COVERAGE_CHECKPOINTS = CHECKPOINTS / "pocket_coverage"
TRAINING_SETTINGS = {
    "steps": 4_000,
    "batch": 256,
    "latent_dim": 32,
    "weight": 0.09,
    "lr": 1e-3,
    "power_scale": 1.0,
    "transitions": DATA_SIZE,
    "dataset_pool": DATA_SIZE,
}
DATA_KEYS = ("start", "action", "final")


def checkpoint(arm: str, seed: int) -> Path:
    return COVERAGE_CHECKPOINTS / f"{arm}_seed{seed}.pt"


def dataset_fingerprint(data: dict[str, np.ndarray]) -> str:
    """Hash the exact ordered transition values consumed by training."""
    digest = hashlib.sha256()
    for key in DATA_KEYS:
        array = data.get(key)
        if not isinstance(array, np.ndarray) or array.shape != (DATA_SIZE, 2) or array.dtype != np.float32:
            raise ValueError(f"{key} must be a float32 array of shape ({DATA_SIZE}, 2)")
        if not np.isfinite(array).all():
            raise ValueError(f"{key} contains nonfinite values")
        digest.update(key.encode("ascii"))
        digest.update(array.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def checked_state(arm: str, seed: int, data: dict[str, np.ndarray], device: str | torch.device = "mps") -> dict:
    path = checkpoint(arm, seed)
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected = {
        **TRAINING_SETTINGS,
        "course": COURSE.name,
        "arm": arm,
        "seed": seed,
        "device": str(device),
        "data_fingerprint": dataset_fingerprint(data),
    }
    for key, value in expected.items():
        if state.get(key) != value:
            raise ValueError(f"{path.name} has incompatible {key}: {state.get(key)!r} (expected {value!r})")
    if not state.get("encoder") or not state.get("predictor"):
        raise ValueError(f"{path.name} is missing model weights")
    return state


def save_manifest(seed: int, device: torch.device, data_by_arm: dict, audit: list[dict]) -> None:
    path = COVERAGE_CHECKPOINTS / f"data_seed{seed}.json"
    record = {
        "course": COURSE.name,
        "seed": seed,
        "device": str(device),
        "training_settings": TRAINING_SETTINGS,
        "data_fingerprints": {arm: dataset_fingerprint(data_by_arm[arm]) for arm in ARMS},
        "audit": audit,
    }
    content = json.dumps(record, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text() != content:
            raise ValueError(f"{path.name} differs from the generated data or requested training settings")
        return
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp") as temporary:
        Path(temporary.name).write_text(content)
        path.hardlink_to(temporary.name)


def save_checkpoint(state: dict, path: Path) -> None:
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.stem}.", suffix=".tmp") as temporary:
        torch.save(state, temporary.name)
        path.hardlink_to(temporary.name)


def train_grid(device: torch.device, selected: tuple[str, ...]) -> None:
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("Metal (MPS) is unavailable in this process.")
    COVERAGE_CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    prepared = {}
    for seed in SEEDS:
        data_by_arm, audit = make_arms(seed)
        for arm in ARMS:
            if checkpoint(arm, seed).exists():
                checked_state(arm, seed, data_by_arm[arm], device)
        save_manifest(seed, device, data_by_arm, audit)
        prepared[seed] = data_by_arm

    for seed, data_by_arm in prepared.items():
        for arm in selected:
            path = checkpoint(arm, seed)
            if path.exists():
                checked_state(arm, seed, data_by_arm[arm], device)
                print(f"Reusing {path.name}", flush=True)
                continue
            print(f"Training Pocket coverage: {arm}, seed {seed}, {device}", flush=True)
            began = time.monotonic()
            data = data_by_arm[arm]
            state = train(COURSE.name, seed=seed, training_data=data, device=device,
                          log_every=1_000, **TRAINING_SETTINGS)
            state.update(arm=arm, data_fingerprint=dataset_fingerprint(data))
            save_checkpoint(state, path)
            print(f"Saved {path.name} in {time.monotonic() - began:.0f}s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("mps", "cpu"))
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    args = parser.parse_args()
    selected = tuple(arm for arm in ARMS if arm in args.arms)
    train_grid(torch.device(args.device), selected)


if __name__ == "__main__":
    main()
