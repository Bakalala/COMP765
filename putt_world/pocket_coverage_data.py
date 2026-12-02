"""Build the paired training sets for the Pocket coverage experiment."""

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np

from golf import COURSES, HOLE_RADIUS, IMAGE_SIZE, is_free, sample_free, simulate
from model import RENDER_RADIUS, random_shots
from train_models import SEEDS

COURSE = COURSES["pocket"]
ARMS = ("full", "withheld", "nearby")
DATA_SIZE = 20_000
POOL_SIZE = 200_000
CORE_RECTS = np.array([[.78, .17, .952, .25], [.78, .75, .952, .83]])
LIPS = ("top", "bottom")
GUARD = .076
RING_OUTER = .16
GOAL_RESERVE_RADIUS = 3 * HOLE_RADIUS
REPLACEMENTS_PER_LIP = 2_000
ANGLE_BINS = 8
POWER_BINS = 4
SELECTION_SEED = 765_310
DEVELOPMENT_POOL_SEED = 765_390
WALL_THRESHOLD = 1e-6
BALL_RENDER_SUPPORT = RENDER_RADIUS + .5 / IMAGE_SIZE


def core_distance(points: np.ndarray) -> np.ndarray:
    """Return Euclidean distances from each point to both closed core rectangles."""
    points = np.asarray(points, dtype=np.float64)[:, None, :]
    outside = np.maximum(CORE_RECTS[:, :2] - points, points - CORE_RECTS[:, 2:])
    return np.linalg.norm(np.maximum(outside, 0.), axis=-1)


def action_bins(action: np.ndarray) -> np.ndarray:
    """Bin uniform-disc actions by angle from +x and by squared normalized power."""
    angle = np.mod(np.arctan2(action[:, 1], action[:, 0]), 2 * np.pi)
    angle_bin = np.minimum((angle / (2 * np.pi) * ANGLE_BINS).astype(int), ANGLE_BINS - 1)
    power_bin = np.minimum((np.square(action).sum(axis=1) * POWER_BINS).astype(int), POWER_BINS - 1)
    return angle_bin * POWER_BINS + power_bin


def _goal_distance(points: np.ndarray) -> np.ndarray:
    return np.linalg.norm(points.astype(np.float64) - COURSE.hole, axis=1)


def _source_hash(ids: np.ndarray) -> str:
    return sha256(ids.astype("<i8").tobytes()).hexdigest()


def _build_pool(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    start = sample_free(COURSE, POOL_SIZE, rng)
    action = random_shots(POOL_SIZE, rng)
    final, sunk = simulate(COURSE, start, action)
    open_final, _ = simulate(replace(COURSE, walls=()), start, action)
    return {
        "start": start.astype(np.float32),
        "action": action.astype(np.float32),
        "final": final.astype(np.float32),
        "sunk": sunk,
        "wall_affected": np.linalg.norm(final - open_final, axis=1) > WALL_THRESHOLD,
        "exact_cup_start": _goal_distance(start) < HOLE_RADIUS,
    }


def _check_rendered_support(points: np.ndarray) -> None:
    # Envelope of the pixels with positive ball alpha for any center in a core.
    coordinates = (np.arange(IMAGE_SIZE) + .5) / IMAGE_SIZE
    xx, yy = np.meshgrid(coordinates, coordinates)
    pixels = np.column_stack([xx.ravel(), yy.ravel()])
    core_pixels = pixels[(core_distance(pixels) < BALL_RENDER_SUPPORT).any(axis=1)]
    for chunk in np.array_split(points, 32):
        dist_squared = np.square(chunk[:, None] - core_pixels).sum(axis=2)
        if (dist_squared < BALL_RENDER_SUPPORT ** 2).any():
            raise ValueError("A restricted arm can render a ball pixel inside the core footprint")


def _nearby_arm(seed: int, full: np.ndarray, withheld: np.ndarray, allowed: np.ndarray,
                ring: np.ndarray, lip: np.ndarray, bins: np.ndarray,
                protected: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    rng = np.random.default_rng(np.random.SeedSequence([SELECTION_SEED, seed]))
    nearby = withheld.copy()
    unused = allowed & ring & ~protected
    unused[full] = False
    unused[withheld] = False
    removable = ~ring[withheld] & ~protected[withheld]
    rows = []
    for lip_index, lip_name in enumerate(LIPS):
        old = removable & (lip[withheld] == lip_index)
        new = unused & (lip == lip_index)
        # Spread the quota over angle and equal-mass power bins. Assign the
        # remainder to complete sets of angles to preserve directional balance.
        per_bin, remainder = divmod(REPLACEMENTS_PER_LIP, ANGLE_BINS * POWER_BINS)
        for action_bin in range(ANGLE_BINS * POWER_BINS):
            angle_bin, power_bin = divmod(action_bin, POWER_BINS)
            quota = per_bin + int(power_bin < remainder // ANGLE_BINS)
            old_slots = np.flatnonzero(old & (bins[withheld] == action_bin))
            new_ids = np.flatnonzero(new & (bins == action_bin))
            if min(len(old_slots), len(new_ids)) < quota:
                raise ValueError(
                    f"Seed {seed} cannot fill {lip_name} angle {angle_bin} "
                    f"power {power_bin} quota {quota}: {len(old_slots)} removals "
                    f"and {len(new_ids)} additions available"
                )
            slots = rng.choice(old_slots, quota, replace=False)
            nearby[slots] = rng.choice(new_ids, quota, replace=False)
            rows.append(dict(record="quota", arm="nearby", lip=lip_name, angle_bin=angle_bin,
                             power_bin=power_bin, replacement_rows=quota,
                             removal_candidates=len(old_slots), addition_candidates=len(new_ids)))
    changed = np.flatnonzero(nearby != withheld)
    if not np.all(np.bincount(lip[nearby[changed]], minlength=len(LIPS)) == REPLACEMENTS_PER_LIP):
        raise ValueError(f"Seed {seed} did not replace exactly {REPLACEMENTS_PER_LIP} rows per lip")
    if not np.array_equal(bins[withheld], bins[nearby]) or not np.array_equal(lip[withheld], lip[nearby]):
        raise ValueError(f"Seed {seed} affected the paired angle, power, or lip strata")
    if (protected[withheld[changed]] | protected[nearby[changed]] | ~ring[nearby[changed]]).any():
        raise ValueError(f"Seed {seed} violated the nearby selection masks")
    return nearby, rows


def make_arms(seed: int) -> tuple[dict[str, dict[str, np.ndarray]], list[dict]]:
    """Return three float32 training datasets and CSV-ready audit rows.

    Source IDs are zero-based indices before selection. B replaces guarded rows
    with the earliest eligible unused pool rows. C randomly selects within bins
    with SeedSequence([SELECTION_SEED, seed]).
    """
    pool = _build_pool(seed)
    start, action, final = (pool[key] for key in ("start", "action", "final"))
    start_distance = core_distance(start)
    final_distance = core_distance(final)
    after_cup_filter = ~pool["exact_cup_start"] & (_goal_distance(start) >= HOLE_RADIUS)
    allowed = after_cup_filter & (start_distance > GUARD).all(axis=1) & (final_distance > GUARD).all(axis=1)
    lip = start_distance.argmin(axis=1)
    nearest = start_distance.min(axis=1)
    ring = (nearest > GUARD) & (nearest <= RING_OUTER)
    protected = pool["sunk"] | (_goal_distance(start) <= GOAL_RESERVE_RADIUS) | (
        _goal_distance(final) <= GOAL_RESERVE_RADIUS)
    bins = action_bins(action)
    full = np.flatnonzero(after_cup_filter)[:DATA_SIZE]
    if len(full) != DATA_SIZE:
        raise ValueError(f"Seed {seed} cannot fill the full arm")
    withheld = full.copy()
    masked = ~allowed[full]
    fill = np.flatnonzero(allowed & (np.arange(POOL_SIZE) > full[-1]))[:masked.sum()]
    if len(fill) != masked.sum():
        raise ValueError(f"Seed {seed} cannot fill the withheld arm")
    withheld[masked] = fill
    if not np.array_equal(masked, full != withheld):
        raise ValueError(f"Seed {seed} replaced a full-arm row outside the guard")
    nearby, rows = _nearby_arm(seed, full, withheld, allowed, ring, lip, bins, protected)

    output = {}
    for name, ids in zip(ARMS, (full, withheld, nearby)):
        subset = {key: pool[key][ids] for key in ("start", "action", "final")}
        subset["source_ids"] = ids.astype(np.int64)
        if len(np.unique(ids)) != DATA_SIZE or not after_cup_filter[ids].all():
            raise ValueError(f"Seed {seed} has duplicate or cup-start rows in {name}")
        if not all(is_free(COURSE, subset[key].astype(np.float64)).all() for key in ("start", "final")):
            raise ValueError(f"Seed {seed} has geometrically invalid rows in {name}")
        if name != "full":
            if not allowed[ids].all():
                raise ValueError(f"Seed {seed} has core-guard overlap in {name}")
            _check_rendered_support(np.concatenate((subset["start"], subset["final"])))
        output[name] = subset
        reference = withheld if name == "nearby" else full
        rows.append(dict(
            record="arm", arm=name, rows=DATA_SIZE, source_sha256=_source_hash(ids),
            replacement_rows=int((ids != reference).sum()),
            sunk_rows=int(pool["sunk"][ids].sum()), wall_affected_rows=int(pool["wall_affected"][ids].sum()),
            reserve_rows=int(protected[ids].sum()),
            min_start_core_distance=float(start_distance[ids].min()),
            min_final_core_distance=float(final_distance[ids].min()),
        ))
        for lip_index, lip_name in enumerate(LIPS):
            for idx in range(ANGLE_BINS * POWER_BINS):
                members = ids[(lip[ids] == lip_index) & (bins[ids] == idx)]
                angle_bin, power_bin = divmod(idx, POWER_BINS)
                rows.append(dict(
                    record="mix", arm=name, lip=lip_name, angle_bin=angle_bin, power_bin=power_bin,
                    rows=len(members), ring_rows=int(ring[members].sum()),
                    core_start_rows=int((start_distance[members] == 0).any(axis=1).sum()),
                    core_final_rows=int((final_distance[members] == 0).any(axis=1).sum()),
                    sunk_rows=int(pool["sunk"][members].sum()),
                    wall_affected_rows=int(pool["wall_affected"][members].sum()),
                ))
    rows.insert(0, dict(record="pool", rows=POOL_SIZE, cup_start_rows_removed=int((~after_cup_filter).sum()),
                        guard_admissible_rows=int(allowed.sum()), sunk_rows=int(pool["sunk"].sum()),
                        wall_affected_rows=int(pool["wall_affected"].sum())))
    return output, [dict(seed=seed, selection_seed=SELECTION_SEED, **row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--development", action="store_true", help="check quotas on the separate development pool")
    args = parser.parse_args()
    seeds = (DEVELOPMENT_POOL_SEED,) if args.development else SEEDS
    rows = []
    for seed in seeds:
        _, audit = make_arms(seed)
        rows.extend(audit)
        for row in audit:
            if row["record"] in ("pool", "arm"):
                print(row, flush=True)
    if args.output:
        fieldnames = list(dict.fromkeys(key for row in rows for key in row))
        with args.output.open("x", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
