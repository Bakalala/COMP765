"""E4: train one model on both Gate layouts (opening at top and at bottom) and test it on both.

    python multi_layout.py train SEED [VARIANT]   # writes checkpoints/multi_layout/{VARIANT}_seed{SEED}.pt
    python multi_layout.py evaluate               # every trained checkpoint; writes results/multi_layout.csv

VARIANT "pooled" (planned) applies SIGReg to the whole mixed batch, as `model.train` does.
VARIANT "per_layout" (post-hoc, after "pooled" collapsed to a layout-only latent) sums SIGReg
computed separately on each layout's latents. Nothing else differs.

The training loop copies `model.train` except that each transition is drawn on its own layout.
Evaluation copies `gate_transfer.py` (cases, planner, search seeds, budget) and the E3 forecast
protocol (random shots on both layouts, layout-sensitive subset, per-layout linear probe).
"""

from __future__ import annotations

import csv
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from gate_transfer import REFLECTED, SEARCH_SEED, SOURCE, cases, choose_learned, reflect
from golf import is_free, sample_free, simulate
from model import Encoder, Predictor, Renderer, WorldModel, load, make_dataset, pick_device, random_shots, save, sigreg
from plan import run_episode
from train_models import SEEDS, path_for

ROOT = Path(__file__).parent
CHECKPOINTS = ROOT / "checkpoints" / "multi_layout"
RESULTS = ROOT / "results" / "multi_layout.csv"
LAYOUTS = (SOURCE, REFLECTED)
PER_LAYOUT = 30_000
SHOT_SEED = 765_501
PROBE_SEED = 765_502
SENSITIVE = 0.05


VARIANTS = ("pooled", "per_layout")


def checkpoint(seed: int, variant: str = "pooled") -> Path:
    return CHECKPOINTS / f"{variant}_seed{seed}.pt"


def train(seed: int, variant: str = "pooled", *, latent_dim: int = 32, weight: float = 0.09, steps: int = 4000, batch: int = 256,
          lr: float = 1e-3, log_every: int = 1000) -> dict:
    device = pick_device()
    torch.manual_seed(seed)
    parts = [make_dataset(SOURCE, PER_LAYOUT, seed), make_dataset(REFLECTED, PER_LAYOUT, 1000 + seed)]
    start, action, final = (torch.tensor(np.concatenate([p[k] for p in parts]), device=device)
                            for k in ("start", "action", "final"))
    layout = torch.cat([torch.full((PER_LAYOUT,), i, device=device) for i in range(len(parts))])
    transitions = len(start)
    renders = [Renderer(course, device) for course in LAYOUTS]

    def render(pos: torch.Tensor, which: torch.Tensor) -> torch.Tensor:
        images = renders[0](pos)
        return torch.where((which == 1)[:, None, None, None], renders[1](pos), images)

    encoder = Encoder(latent_dim).to(device)
    predictor = Predictor(latent_dim).to(device)
    optimizer = torch.optim.AdamW([*encoder.parameters(), *predictor.parameters()], lr=lr, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    history = []
    for step in range(1, steps + 1):
        index = torch.randint(0, transitions, (batch,), device=device)
        which = layout[index]
        now, after = encoder(render(torch.cat([start[index], final[index]]), torch.cat([which, which]))).chunk(2)
        prediction = predictor(now, action[index])
        predict_loss = (prediction - after).pow(2).sum(-1).mean()
        if variant == "pooled":
            regularizer = sigreg(torch.cat([now, after]))
        else:
            regularizer = sum(sigreg(torch.cat([now[which == i], after[which == i]])) for i in range(len(parts)))
        loss = predict_loss + weight * regularizer
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        if log_every and step % log_every == 0:
            history.append((step, predict_loss.item(), regularizer.item()))
            print(f"{variant} seed {seed} step {step} predict {predict_loss.item():.4f} "
                  f"sigreg {regularizer.item():.3f}", flush=True)
    return {"course": "gate", "variant": variant, "layouts": [c.name for c in LAYOUTS], "per_layout": PER_LAYOUT,
            "data_seeds": [seed, 1000 + seed], "seed": seed, "latent_dim": latent_dim, "weight": weight,
            "power_scale": 1.0, "transitions": transitions, "dataset_pool": transitions, "steps": steps,
            "batch": batch, "lr": lr, "device": str(device),
            "encoder": {k: v.cpu() for k, v in encoder.state_dict().items()},
            "predictor": {k: v.cpu() for k, v in predictor.state_dict().items()}, "history": history}


def on_layout(model: WorldModel, course) -> WorldModel:
    model.course = course
    model.render = Renderer(course, model.device)
    return model


def shot_set() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rng = np.random.default_rng(SHOT_SEED)
    pool = sample_free(SOURCE, 8192, rng)
    starts = pool[is_free(REFLECTED, pool)][:2048]
    assert len(starts) == 2048
    starts = np.repeat(starts, 2, axis=0)
    actions = random_shots(len(starts), rng)
    stops = {c.name: simulate(c, starts, actions)[0] for c in LAYOUTS}
    return starts, actions, stops


@torch.no_grad()
def forecast_metrics(path: Path, shots) -> dict[str, dict[str, float]]:
    starts, actions, stops = shots
    sensitive = np.linalg.norm(stops[SOURCE.name] - stops[REFLECTED.name], axis=1) > SENSITIVE
    out = {}
    for course, other in ((SOURCE, REFLECTED), (REFLECTED, SOURCE)):
        model = on_layout(load(path), course)
        probe_pos = sample_free(course, 4000, np.random.default_rng(PROBE_SEED))
        probe = np.linalg.lstsq(np.c_[model.encode(probe_pos).numpy(), np.ones(len(probe_pos))], probe_pos,
                                rcond=None)[0]
        latent = model.encode(starts)
        predicted = torch.cat([model.predictor(z, a) for z, a in
                               zip(latent.split(2048), torch.tensor(actions, dtype=torch.float32).split(2048))])
        forecast = np.c_[predicted.numpy(), np.ones(len(predicted))] @ probe
        miss = np.linalg.norm(forecast - stops[course.name], axis=1)
        miss_other = np.linalg.norm(forecast - stops[other.name], axis=1)
        fit = np.linalg.norm(np.c_[model.encode(probe_pos).numpy(), np.ones(len(probe_pos))] @ probe - probe_pos, axis=1)
        out[course.name] = {"probe_fit_median_error": float(np.median(fit)), "median_miss_all": float(np.median(miss)),
                            "median_miss_sensitive": float(np.median(miss[sensitive])),
                            "share_closer_to_other_layout": float((miss_other[sensitive] < miss[sensitive]).mean()),
                            "sensitive_shots": int(sensitive.sum())}
    return out


def play(path: Path, seed, label: str) -> list[dict]:
    torch.set_num_threads(3)
    starts, blocked = cases()
    rows = []
    for course, positions, signs in ((SOURCE, starts, torch.ones(2)),
                                     (REFLECTED, reflect(starts), torch.tensor([1.0, -1.0]))):
        generator = torch.Generator()
        model = on_layout(load(path), course)
        choose = choose_learned(model, np.array(course.hole), signs, generator)
        for case_id, (start, obstructed) in enumerate(zip(positions, blocked)):
            generator.manual_seed(SEARCH_SEED + case_id)
            outcome = run_episode(replace(course, start=tuple(start)), choose)
            rows.append({"row_type": "episode", "model": label, "training_seed": seed, "course": course.name,
                         "case_id": case_id, "start_x": start[0], "start_y": start[1], "blocked": int(obstructed),
                         "sunk": int(outcome["sunk"]), "shots": outcome["shots"]})
        mine = rows[-len(positions):]
        print(f"{label} seed {seed} {course.name}: blocked {sum(r['sunk'] for r in mine if r['blocked'])}/"
              f"{int(blocked.sum())}, all {sum(r['sunk'] for r in mine)}/{len(mine)}", flush=True)
    return rows


def reference_finishes() -> dict[tuple[str, str], dict[str, int]]:
    out = {}
    with (ROOT / "results" / "gate_reflection.csv").open() as handle:
        for r in csv.DictReader(handle):
            if r["planner"] != "frozen_gate":
                continue
            entry = out.setdefault((r["training_seed"], r["course"]), {"all": 0, "blocked": 0, "n": 0, "nb": 0})
            entry["all"] += int(r["sunk"])
            entry["n"] += 1
            entry["blocked"] += int(r["sunk"]) * int(r["blocked"])
            entry["nb"] += int(r["blocked"])
    return out


def evaluate(runs: list[tuple[str, int]]) -> None:
    shots = shot_set()
    rows, summary = [], []
    for variant, seed in runs:
        began = time.time()
        label = f"two_layout_{variant}"
        episodes = play(checkpoint(seed, variant), seed, label)
        rows += episodes
        metrics = forecast_metrics(checkpoint(seed, variant), shots)
        for course in LAYOUTS:
            mine = [r for r in episodes if r["course"] == course.name]
            summary.append({"row_type": "model", "model": label, "training_seed": seed,
                            "course": course.name, "blocked_sunk": sum(r["sunk"] for r in mine if r["blocked"]),
                            "blocked_cases": sum(r["blocked"] for r in mine),
                            "all_sunk": sum(r["sunk"] for r in mine), "all_cases": len(mine),
                            "mean_shots_sunk": np.mean([r["shots"] for r in mine if r["sunk"]] or [np.nan]),
                            **metrics[course.name]})
        print(f"{label} seed {seed} evaluated in {time.time() - began:.0f}s", flush=True)
    finishes = reference_finishes()
    for seed in SEEDS:
        metrics = forecast_metrics(path_for(SOURCE.name, seed), shots)
        for course in LAYOUTS:
            f = finishes[(str(seed), course.name)]
            summary.append({"row_type": "model", "model": "single_layout_gate", "training_seed": seed,
                            "course": course.name, "blocked_sunk": f["blocked"], "blocked_cases": f["nb"],
                            "all_sunk": f["all"], "all_cases": f["n"], "mean_shots_sunk": np.nan,
                            **metrics[course.name]})
    for row in summary:
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k != "row_type"})
    fields = list(dict.fromkeys(k for r in summary + rows for k in r))
    RESULTS.parent.mkdir(exist_ok=True)
    temporary = RESULTS.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary + rows)
    temporary.replace(RESULTS)


def main() -> None:
    command = sys.argv[1]
    if command == "train":
        seed = int(sys.argv[2])
        variant = sys.argv[3] if len(sys.argv) > 3 else "pooled"
        assert variant in VARIANTS
        began = time.time()
        state = train(seed, variant)
        save(state, checkpoint(seed, variant))
        print(f"saved {checkpoint(seed, variant)} in {time.time() - began:.0f}s", flush=True)
    elif command == "evaluate":
        evaluate([(v, s) for v in VARIANTS for s in SEEDS if checkpoint(s, v).exists()])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
