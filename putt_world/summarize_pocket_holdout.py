"""Validate raw Pocket holdout results and build the report summary and figure."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Patch, Rectangle

from golf import HOLE_RADIUS, simulate
from plan import MAX_SHOTS
from pocket_coverage_data import ARMS, CORE_RECTS, COURSE, GUARD, SEEDS, core_distance
from pocket_coverage_eval import LIPS, PREFIX, RESULTS, points, validate_panels

FIGURE = Path(__file__).resolve().parent / "report" / "figures" / f"{PREFIX}.png"
REFERENCES = ("direct_aim", "physics_geodesic")
ARM_LABELS = {"full": "A · Full", "withheld": "B · Withheld", "nearby": "C · Nearby"}


def read_csv(directory, suffix):
    path = directory / f"{PREFIX}_{suffix}.csv"
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def paired_rows(rows, manifest, id_key, group_keys, expected_groups):
    """Check every expected group against the exact frozen case IDs and metadata."""
    frozen = {row[id_key]: row for row in manifest}
    if not frozen or len(frozen) != len(manifest):
        raise ValueError(f"Empty or duplicated frozen {id_key} rows")
    groups = defaultdict(dict)
    for row in rows:
        group = tuple(row[key] for key in group_keys)
        item = row[id_key]
        if group not in expected_groups or item not in frozen or item in groups[group]:
            raise ValueError(f"Unexpected or duplicate {id_key} {item} in {group}")
        if any(row.get(key) != value for key, value in frozen[item].items()):
            raise ValueError(f"Frozen metadata changed for {item} in {group}")
        groups[group][item] = row
    for group in expected_groups:
        missing = set(frozen) - groups[group].keys()
        if missing:
            raise ValueError(f"{group} is missing {len(missing)} frozen {id_key} rows")
    return {group: list(items.values()) for group, items in groups.items()}


def validate_episodes(groups):
    for rows in groups.values():
        for row in rows:
            sunk, shots = int(row["sunk"]), int(row["shots"])
            if sunk not in (0, 1) or not 1 <= shots <= MAX_SHOTS or (not sunk and shots != MAX_SHOTS):
                raise ValueError(f"Invalid episode outcome for {row['case_id']}")


def shot_metrics(groups):
    for rows in groups.values():
        for row in rows:
            for prefix, field in (("predicted_", "error"), ("encoded_", "encoded_error"), ("", "stay_error")):
                miss = math.hypot(float(row[prefix + "x"]) - float(row["final_x"]),
                                  float(row[prefix + "y"]) - float(row["final_y"]))
                if not math.isclose(miss, float(row[field]), rel_tol=1e-10, abs_tol=1e-12):
                    raise ValueError(f"Invalid {field} for {row['shot_id']}")
                row[field] = miss


def validate_shot_truth(shots):
    start, action, stored_final = (points(shots, prefix) for prefix in ("", "action_", "final_"))
    if not np.isfinite(action).all() or (np.linalg.norm(action, axis=1) > 1 + 1e-12).any():
        raise ValueError("Frozen shots contain invalid actions")
    final, sunk = simulate(COURSE, start, action)
    no_inner_walls, _ = simulate(replace(COURSE, walls=()), start, action)
    if not np.allclose(stored_final, final, rtol=0, atol=1e-12):
        raise ValueError("Frozen shot endpoints differ from the simulator")
    truth = {"sunk": sunk, "wall_changed": np.linalg.norm(final - no_inner_walls, axis=1) > 1e-6,
             "final_in_core": (core_distance(final) == 0).any(axis=1)}
    for label, expected in truth.items():
        if not np.array_equal([int(row[label]) for row in shots], expected):
            raise ValueError(f"Frozen shot {label} labels differ from simulator-derived values")


def collect(directory, arms):
    cases, shots, calibration = (read_csv(directory, name) for name in ("cases", "shots", "calibration"))
    validate_panels(cases, shots, calibration)
    validate_shot_truth(shots)
    model_groups = {(arm, str(seed)) for arm in arms for seed in SEEDS}
    episode_groups = paired_rows(read_csv(directory, "episodes"), cases, "case_id", ("arm", "seed"), model_groups)
    raw = paired_rows(read_csv(directory, "prediction"), shots, "shot_id", ("arm", "seed"), model_groups)
    refs = paired_rows(read_csv(directory, "references"), cases, "case_id", ("planner",),
                       {(name,) for name in REFERENCES})
    physics_latent = {}
    if (directory / f"{PREFIX}_physics_latent.csv").is_file():
        diagnostic = [row for row in cases if int(row["physics_latent"])]
        physics_latent = paired_rows(read_csv(directory, "physics_latent"), diagnostic, "case_id",
                                     ("arm", "seed"), model_groups)
    for groups in (episode_groups, refs, physics_latent):
        validate_episodes(groups)
    shot_metrics(raw)
    for lip in LIPS:
        oracle = subset(refs[("physics_geodesic",)], "core", lip)
        if sink_rate(oracle) < 0.9:
            raise ValueError(f"Privileged reference success below 90% on the {lip} core")
    return raw, episode_groups, refs, physics_latent


def subset(rows, panel, lip=None):
    return [row for row in rows if row["panel"] == panel and (lip is None or row["lip"] == lip)]


def sink_count(rows):
    return sum(int(row["sunk"]) for row in rows)


def sink_rate(rows):
    return sink_count(rows) / len(rows)


def arm_values(groups, arm, metric):
    return [metric(groups[(arm, str(seed))]) for seed in SEEDS]


def mean_sd(values):
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}"


def median_core(rows):
    return 100 * np.median([row["error"] for row in subset(rows, "core")])


def core_sink(rows):
    return 100 * sink_rate(subset(rows, "core"))


def training_mix(directory, arms):
    path = directory / "pocket_coverage_training_design.csv"
    with path.open(newline="") as source:
        design = list(csv.DictReader(source))
    lines = [
        "## Training mix", "",
        "The replacement count compares B with A and C with B. Core counts refer to example centers.", "",
        "| Seed | Arm | Replaced | Core starts | Core endpoints | Nearby starts | Sinks | Wall-affected (%) |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for seed in SEEDS:
        for arm in arms:
            selected = [row for row in design if row["seed"] == str(seed) and row["arm"] == arm]
            model, = [row for row in selected if row["record"] == "arm"]
            bins = [row for row in selected if row["record"] == "mix"]
            count = int(model["rows"])
            if sum(int(row["rows"]) for row in bins) != count:
                raise ValueError(f"Training strata for {arm} seed {seed} do not sum to {count}")
            core_starts, core_endpoints, ring = (sum(int(row[key]) for row in bins) for key in
                                                ("core_start_rows", "core_final_rows", "ring_rows"))
            walls = 100 * int(model["wall_affected_rows"]) / count
            lines.append(f"| {seed} | {ARM_LABELS[arm]} | {model['replacement_rows']} | {core_starts} | "
                         f"{core_endpoints} | {ring} | {model['sunk_rows']} | {walls:.2f} |")
    return [*lines, ""]


def build_summary(raw, episodes, refs, diagnostic, arms, directory):
    lines = [
        "# Pocket spatial holdout",
        "",
        "The training seed is the replication unit. Values are mean ± sample SD across seeds.",
        "Landing misses are percentages of course width.",
        "The cup radius is 4% of course width. Episode success uses the ten-shot limit.",
        "",
        *training_mix(directory, arms),
        "## Paired effects on the pooled core patches",
        "",
        "| Comparison | Metric | " + " | ".join(f"Seed {seed}" for seed in SEEDS) + " | Mean ± SD |",
        "|---|---|" + "---:|" * (len(SEEDS) + 1),
    ]
    comparisons = (("full", "withheld", "B − A"), ("withheld", "nearby", "C − B"))
    for before, after, label in comparisons:
        if before in arms and after in arms:
            for groups, metric, name in ((raw, median_core, "Median landing miss"),
                                         (episodes, core_sink, "Sink rate (percentage points)")):
                difference = np.subtract(arm_values(groups, after, metric), arm_values(groups, before, metric))
                values = " | ".join(f"{value:+.2f}" for value in difference)
                lines.append(f"| {label} | {name} | {values} | {mean_sd(difference)} |")
    lines.extend([
        "", "## Wall-sensitive and withheld endpoints", "",
        "Core shots only. Errors are medians of decoded landings and of decoded true endpoints.", "",
        "| Subset | Arm | Shots per seed | Median landing miss | Median encoded-endpoint miss |",
        "|---|---|---:|---:|---:|",
    ])
    for flag, label in (("wall_changed", "Walls affect endpoint"), ("final_in_core", "Endpoint inside a core")):
        for arm in arms:
            selected = [[row for row in subset(raw[(arm, str(seed))], "core") if int(row[flag])] for seed in SEEDS]
            fields = " | ".join(mean_sd([100 * np.median([row[key] for row in rows]) for rows in selected])
                                for key in ("error", "encoded_error"))
            lines.append(f"| {label} | {ARM_LABELS[arm]} | {len(selected[0])} | {fields} |")
    lines.extend([
        "", "## One-shot predictions", "",
        "Each entry first summarizes the frozen shots within one training seed.",
        "Encoded-endpoint miss uses the decoded image of the simulator endpoint.",
        "", "| Panel | Arm | Shots per seed | Median miss | 90th-percentile miss | Within 4% of true endpoint (%) | Median encoded-endpoint miss | Median stationary-ball miss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ])
    for panel in ("core", "retained_blocked"):
        for lip in (None, *LIPS):
            label = f"{panel}, {lip}" if lip else panel
            for arm in arms:
                selected = [subset(raw[(arm, str(seed))], panel, lip) for seed in SEEDS]
                values = []
                for rows in selected:
                    error = np.array([row["error"] for row in rows])
                    values.append((np.median(error), np.quantile(error, 0.9), np.mean(error <= HOLE_RADIUS),
                                   np.median([row["encoded_error"] for row in rows]),
                                   np.median([row["stay_error"] for row in rows])))
                fields = " | ".join(mean_sd(column) for column in 100 * np.asarray(values).T)
                lines.append(f"| {label} | {ARM_LABELS[arm]} | {len(selected[0])} | {fields} |")
    lines.extend([
        "", "## Planning", "",
        "| Panel | Planner | " + " | ".join(f"Seed {seed}" for seed in SEEDS) + " | Sink rate (%) |",
        "|---|---|" + "---:|" * (len(SEEDS) + 1),
    ])
    for panel in ("core", "retained_blocked", "uniform"):
        for lip in (None,) if panel == "uniform" else (None, *LIPS):
            label = f"{panel}, {lip}" if lip else panel
            for arm in arms:
                selected = [subset(episodes[(arm, str(seed))], panel, lip) for seed in SEEDS]
                counts = " | ".join(f"{sink_count(rows)}/{len(rows)}" for rows in selected)
                summary = mean_sd([100 * sink_rate(rows) for rows in selected])
                lines.append(f"| {label} | {ARM_LABELS[arm]} | {counts} | {summary} |")
            for name in REFERENCES:
                rows = subset(refs[(name,)], panel, lip)
                results = f"{sink_count(rows)}/{len(rows)} ({100 * sink_rate(rows):.2f}%)"
                lines.append(f"| {label} | {name} |" + " — |" * len(SEEDS) + f" {results} |")
    if diagnostic:
        lines.extend(["", "## True physics with latent goal cost", "",
                      "Each entry uses the same four frozen starts, with paired initial search seeds.", "",
                      "| Arm | Learned rollouts (seeds 0, 1, 2) | True physics (seeds 0, 1, 2) |",
                      "|---|---|---|"])
        for arm in arms:
            learned = [[row for row in episodes[(arm, str(seed))] if int(row["physics_latent"])] for seed in SEEDS]
            physics = [diagnostic[(arm, str(seed))] for seed in SEEDS]
            counts = [", ".join(f"{sink_count(rows)}/{len(rows)}" for rows in group) for group in (learned, physics)]
            lines.append(f"| {ARM_LABELS[arm]} | {counts[0]} | {counts[1]} |")
    return "\n".join(lines) + "\n"


def draw_figure(path, raw, episodes, arms):
    color = "#267783"
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})
    fig, (layout, landing, planning) = plt.subplots(1, 3, figsize=(7.0, 2.35), layout="constrained")
    grid = np.linspace(0, 1, 401)
    xx, yy = np.meshgrid(grid, grid)
    distances = core_distance(np.column_stack((xx.ravel(), yy.ravel()))).min(axis=1).reshape(xx.shape)
    layout.contourf(xx, yy, distances, levels=[0, GUARD], colors=["#cfe6e9"])
    for x0, y0, x1, y1 in CORE_RECTS:
        layout.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color=color, linewidth=0))
    for x0, y0, x1, y1 in COURSE.solid:
        layout.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, color="#4d5358", linewidth=0))
    layout.add_patch(Circle(COURSE.hole, HOLE_RADIUS, facecolor="white", edgecolor="#303030", linewidth=0.8))
    layout.set(xlim=(0, 1), ylim=(1, 0), aspect="equal", xticks=[], yticks=[], title="Where the patches are")
    layout.spines[["left", "bottom"]].set_visible(False)
    layout.legend(handles=[Patch(color=color, label="Withheld patch"), Patch(color="#cfe6e9", label="Also removed from B")],
                  loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2, frameon=False, fontsize=7)
    for ax, groups, metric, title, ylabel in (
        (landing, raw, median_core, "Forecast miss", "Median miss in patches (%)"),
        (planning, episodes, core_sink, "Holes finished", "Patch starts finished (%)"),
    ):
        for i, arm in enumerate(arms):
            values = arm_values(groups, arm, metric)
            offsets = np.linspace(-0.13, 0.13, len(values))
            ax.hlines(np.mean(values), i - 0.25, i + 0.25, color="#343739", linewidth=1.5, zorder=2)
            ax.scatter(i + offsets, values, s=24, color=color, edgecolors="white", linewidth=0.6,
                       zorder=3, clip_on=False)
        ax.set(xticks=range(len(arms)), xticklabels=[ARM_LABELS[arm].replace(" · ", "\n") for arm in arms],
               xlim=(-0.45, len(arms) - 0.55), title=title, ylabel=ylabel)
        ax.grid(axis="y", color="#e4e5e5", linewidth=0.6)
        ax.tick_params(length=2)
        ax.set_axisbelow(True)
    landing.set_ylim(bottom=0)
    planning.set_ylim(0, 105)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--figure", type=Path, default=FIGURE)
    args = parser.parse_args()
    raw, episodes, refs, diagnostic = collect(args.results, ARMS)
    summary = build_summary(raw, episodes, refs, diagnostic, ARMS, args.results)
    draw_figure(args.figure, raw, episodes, ARMS)
    path = args.results / f"{PREFIX}_summary.md"
    path.write_text(summary)
    print(f"Wrote {path} and {args.figure}")


if __name__ == "__main__":
    main()
