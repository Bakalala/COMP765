"""Turn saved results into summary tables and the report figures."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from golf import COURSES, MAIN_COURSES, geodesic_map, is_free, lookup
from model import load
from train_models import SEEDS, path_for

ROOT = Path(__file__).parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "report" / "figures"
PLANNERS = (
    "random", "aim", "true physics, straight cost", "true physics, geodesic cost",
    "latent L2, H=1", "latent L2, H=2", "latent L2, H=3", "latent L2 anytime, H=3",
    "neighbour graph, H=1", "shot graph replay, H=1", "shot graph model, H=1",
    "shot graph + L2 finish (post hoc)",
)
INK, MUTED, GRID = "#2b2b29", "#6f6e69", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"

plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300,
})


def read(pattern: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(RESULTS.glob(pattern)):
        with path.open(newline="") as source:
            rows.extend(csv.DictReader(source))
    return rows


def mean_sd(values: list[float]) -> str:
    return f"{np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}" if len(values) > 1 else f"{values[0]:.2f}"


def planner_table(episodes: list[dict]) -> tuple[list[dict], list[str]]:
    """Per-seed success first, then mean and SD over seeds, the replication unit."""
    by_seed: dict = defaultdict(list)
    for row in episodes:
        by_seed[row["course"], row["planner"], row["seed"]].append(row)
    rows = []
    for planner in PLANNERS:
        for course in MAIN_COURSES:
            seeds = [by_seed[course, planner, str(seed)] for seed in SEEDS if by_seed[course, planner, str(seed)]]
            success = [np.mean([int(r["sunk"]) for r in group]) for group in seeds]
            shots = [int(r["shots"]) for group in seeds for r in group if int(r["sunk"])]
            rows.append({"planner": planner, "course": course, "seeds": len(seeds),
                         "success_mean": float(np.mean(success)), "success_sd": float(np.std(success, ddof=1)),
                         "episodes": sum(len(group) for group in seeds),
                         "shots_when_sunk": float(np.mean(shots)) if shots else float("nan")})
    lines = ["## Planner success (mean ± SD over seeds; shots when sunk in brackets)", "",
             "| Planner | " + " | ".join(MAIN_COURSES) + " |", "|---|" + "---:|" * len(MAIN_COURSES)]
    for planner in PLANNERS:
        cells = []
        for course in MAIN_COURSES:
            row = next(r for r in rows if r["planner"] == planner and r["course"] == course)
            cells.append(f"{row['success_mean']:.2f} ± {row['success_sd']:.2f} ({row['shots_when_sunk']:.1f})")
        lines.append(f"| {planner} | " + " | ".join(cells) + " |")
    return rows, lines


def geometry_table(shapes: list[dict]) -> list[str]:
    lines = ["", "## Latent geometry", "",
             "| Course | Spearman vs path length | Spearman vs straight line | Near-hole Spearman | Wall gap | Probe RMSE |",
             "|---|---:|---:|---:|---:|---:|"]
    for course in MAIN_COURSES:
        group = [row for row in shapes if row["course"] == course]
        cell = lambda key: mean_sd([float(r[key]) for r in group if r[key] not in ("", "nan")]) if any(
            r[key] not in ("", "nan") for r in group) else "n/a"
        lines.append(f"| {course} | {cell('spearman_geodesic')} | {cell('spearman_straight')} | "
                     f"{cell('spearman_geodesic_near')} | {cell('wall_gap')} | {cell('probe_rmse')} |")
    return lines


def ablation_table(rows: list[dict]) -> list[str]:
    lines = ["", "## Ablations", "",
             "| Setting | Value | Course | Seeds | Wall gap | Spearman vs path length | Success | Probe RMSE |",
             "|---|---:|---|---:|---:|---:|---:|---:|"]
    groups: dict = defaultdict(list)
    for row in rows:
        groups[row["setting"], float(row["value"]), row["course"]].append(row)
    for (setting, value, course), group in sorted(groups.items()):
        cell = lambda key: mean_sd([float(r[key]) for r in group])
        lines.append(f"| {setting} | {value:g} | {course} | {len(group)} | {cell('wall_gap')} | "
                     f"{cell('spearman_geodesic')} | {cell('success')} | {cell('probe_rmse')} |")
    return lines


def ghost_table(rows: list[dict]) -> list[str]:
    lines = ["", "## Wall controls", "", "| Variant | Seeds | Wall gap |", "|---|---:|---:|"]
    for variant in ("real wall", "dead wall", "ghost wall"):
        group = [float(r["wall_gap"]) for r in rows if r["variant"] == variant]
        lines.append(f"| {variant} | {len(group)} | {mean_sd(group)} |")
    return lines


def factorial_table() -> list[str]:
    rows = read("factorial.csv")
    planners = sorted({row["planner"] for row in rows})
    lines = ["", "## Dynamics and cost swapped (H=1)", "", "| Dynamics, cost | " + " | ".join(MAIN_COURSES) + " |",
             "|---|" + "---:|" * len(MAIN_COURSES)]
    for planner in planners:
        cells = []
        for course in MAIN_COURSES:
            success = [np.mean([int(r["sunk"]) for r in rows if r["planner"] == planner
                                and r["course"] == course and r["seed"] == str(seed)]) for seed in SEEDS]
            cells.append(mean_sd(success))
        lines.append(f"| {planner} | " + " | ".join(cells) + " |")
    lines += ["", "## Prediction error and rank", "",
              "| Course | Error, wall shots | Error, other shots | Effective rank |", "|---|---:|---:|---:|"]
    errors = read("predictor_error.csv")
    for course in MAIN_COURSES:
        group = [r for r in errors if r["course"] == course]
        mean = lambda key: np.nanmean([float(r[key]) for r in group]) if any(
            r[key] not in ("", "nan") for r in group) else float("nan")
        lines.append(f"| {course} | {mean('error_wall_shots'):.3f} | {mean('error_other_shots'):.3f} | "
                     f"{mean('effective_rank'):.1f} |")
    lines += ["", "## Share of random shots changed by a wall", "", "| Course | Power | Share |", "|---|---:|---:|"]
    lines += [f"| {r['course']} | {float(r['power']):g} | {float(r['wall_changes_outcome']):.3f} |"
              for r in read("wall_involvement.csv")]
    matched = read("pocket_matched.csv")
    if matched:
        lines += ["", "## Pocket with matched rollout search seeds", "",
                  "| Dynamics | Sunk | Attempts | Per-seed mean ± SD | Course tee sunk |",
                  "|---|---:|---:|---:|---:|"]
        for dynamics in ("predictor", "physics"):
            group = [r for r in matched if r["dynamics"] == dynamics]
            rates = [np.mean([int(r["sunk"]) for r in group if r["seed"] == str(seed)]) for seed in SEEDS]
            tee = sum(int(r["sunk"]) for r in group if r["episode"] == "0")
            lines.append(f"| {dynamics} | {sum(int(r['sunk']) for r in group)} | {len(group)} | "
                         f"{mean_sd(rates)} | {tee}/{len(SEEDS)} |")
    return lines


def pocket_data_table() -> list[str]:
    episodes = read("pocket_data_episodes.csv")
    models = read("pocket_data_models.csv")
    if not (episodes or models):
        return []

    from pocket_data import SIZES, TEST_SHOTS, TEST_STARTS

    by_model = {(int(r["size"]), int(r["seed"])): r for r in models}
    expected = {(size, seed) for size in SIZES for seed in SEEDS}
    if len(models) != len(expected) or set(by_model) != expected:
        raise ValueError("Pocket sweep must contain exactly one result for each size and seed")
    cases = ("start_id", "start_x", "start_y", "tee", "blocked")

    def group_episodes(rows: list[dict]):
        groups = defaultdict(list)
        for row in rows:
            groups[int(row["size"]), int(row["seed"])].append(row)
        if set(groups) != expected:
            raise ValueError("Pocket sweep is missing planning episodes for a size and seed")
        starts = [tuple(r[k] for k in cases) for r in groups[min(expected)]]
        if len(starts) != TEST_STARTS + 1 or [int(row[0]) for row in starts] != list(range(len(starts))):
            raise ValueError("Pocket sweep is missing a tee or a held-out start")
        for group in groups.values():
            if [tuple(r[k] for k in cases) for r in group] != starts:
                raise ValueError("Pocket starts must match across models")
        return groups, starts

    by_episode, reference = group_episodes(episodes)
    blocked_count = sum(row[-1] == "1" and row[-2] == "0" for row in reference)
    wall_count = int(models[0]["wall_changed_shots"])
    if any(int(r["test_shots"]) != TEST_SHOTS or int(r["wall_changed_shots"]) != wall_count for r in models):
        raise ValueError("Pocket test shot counts disagree")
    lines = [
        "", "## Pocket training data sweep", "",
        f"Each model faced the same {TEST_STARTS} uniform starts ({blocked_count} with the direct line blocked)",
        f"plus the fixed tee. Prediction errors use {TEST_SHOTS:,} held-out random shots, including",
        f"{wall_count:,} whose endpoints changed when the interior walls were removed.",
        "Errors are percentages of course width. Each cell reports a mean ± sample SD over model seeds.",
        "",
        "| Distinct shots | Success (%) | Blocked success (%) | Tee sunk | Median error, all (%) | "
        "Median error, wall (%) | 90th pct. error, wall (%) | Encoded endpoint error, wall (%) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    series = defaultdict(list)
    for size in SIZES:
        groups = [by_episode[size, seed] for seed in SEEDS]
        success = [100 * np.mean([int(r["sunk"]) for r in group if r["tee"] == "0"]) for group in groups]
        blocked = [100 * np.mean([int(r["sunk"]) for r in group if r["tee"] == "0" and r["blocked"] == "1"])
                   for group in groups]
        tee = sum(int(r["sunk"]) for group in groups for r in group if r["tee"] == "1")
        keys = ("median_error_all", "median_error_wall", "p90_error_wall", "median_error_wall_encoded")
        errors = [[100 * float(by_model[size, seed][key]) for seed in SEEDS] for key in keys]
        series["overall"].append(success)
        series["blocked"].append(blocked)
        series["median"].append(errors[1])
        series["p90"].append(errors[2])
        cells = " | ".join(mean_sd(values) for values in errors)
        lines.append(f"| {size:,} | {mean_sd(success)} | {mean_sd(blocked)} | {tee}/{len(SEEDS)} | {cells} |")
    stay = 100 * float(models[0]["median_error_wall_stay"])
    lines.extend([
        "", f"The stationary-ball baseline has a {stay:.2f}% median error for the wall-affected shots.",
        "Encoded endpoint error is the location decoding error when the probe receives an image of",
        "the true resting position. It measures the probe and representation without a rollout.",
        "The same starts repeat across model seeds. Reported SD measures variation between models.",
    ])
    for i, size in enumerate(SIZES[1:], 1):
        delta = np.asarray(series["overall"][i]) - np.asarray(series["overall"][0])
        paired = ", ".join(f"{value:+.1f}" for value in delta)
        lines.extend(["", f"Success change from {SIZES[0]:,} to {size:,} shots: "
                      f"{delta.mean():+.1f} percentage points (paired by seed: {paired})."])
    baselines = read("pocket_data_reference.csv")
    if baselines:
        lines.extend(["", "| Reference planner | Uniform starts sunk | Blocked starts sunk | Tee sunk |",
                      "|---|---:|---:|---:|"])
        for name in dict.fromkeys(r["planner"] for r in baselines):
            group = [r for r in baselines if r["planner"] == name]
            if [tuple(r[k] for k in cases) for r in group] != reference:
                raise ValueError(f"Pocket starts differ for reference planner {name}")
            uniform = [r for r in group if r["tee"] == "0"]
            count = sum(int(r["sunk"]) for r in uniform)
            blocked_sunk = sum(int(r["sunk"]) for r in uniform if r["blocked"] == "1")
            lines.append(f"| {name} | {count}/{TEST_STARTS} | {blocked_sunk}/{blocked_count} | "
                         f"{group[0]['sunk']}/1 |")
    recheck = read("pocket_data_recheck.csv")
    if recheck:
        alternate, new_starts = group_episodes(recheck)
        if {start[1:3] for start in reference[1:]} & {start[1:3] for start in new_starts[1:]}:
            raise ValueError("Pocket recheck must use a separate set of uniform starts")
        lines.extend(["", "### Recheck on new starts", "",
                      "The same checkpoints plan from 60 new uniform starts per model, with fresh paired search seeds.",
                      "", "| Distinct shots | Success (%) | Per-seed counts out of 60 |",
                      "|---:|---:|---|"])
        for size in SIZES:
            counts = [sum(int(r["sunk"]) for r in alternate[size, seed] if r["tee"] == "0") for seed in SEEDS]
            lines.append(f"| {size:,} | {mean_sd([100 * n / TEST_STARTS for n in counts])} | "
                         + ", ".join(map(str, counts)) + " |")
    pocket_data_figure(SIZES, series)
    return lines


def pocket_data_figure(sizes, series: dict) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(3.4, 2.9), sharex=True)
    x = np.arange(len(sizes))
    for ax, keys, labels in (
        (axes[0], ("overall", "blocked"), ("All uniform starts", "Direct line blocked")),
        (axes[1], ("median", "p90"), ("Median", "90th percentile")),
    ):
        for key, label, color, marker in zip(keys, labels, (BLUE, ORANGE), ("o", "s")):
            values = np.asarray(series[key])
            ax.errorbar(x, values.mean(1), yerr=values.std(1, ddof=1), color=color,
                        marker=marker, ms=3, lw=1, capsize=1.5, label=label)
        ax.legend(fontsize=6.5, loc="best")
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Sunk in 10 shots (%)")
    axes[0].set_ylim(0, 100)
    axes[1].set_ylabel("Wall-shot miss\n(% of course width)")
    axes[1].set_ylim(bottom=0)
    axes[1].set_xticks(x, [f"{size // 1000}k" for size in sizes])
    axes[1].set_xlabel("Distinct training shots")
    fig.tight_layout(pad=0.4)
    fig.savefig(FIGURES / "pocket_data.png")
    plt.close(fig)


def distance_maps() -> None:
    size = 64
    centers = (np.arange(size) + 0.5) / size
    xx, yy = np.meshgrid(centers, centers)
    grid = np.stack([xx.ravel(), yy.ravel()], axis=1)
    fig, axes = plt.subplots(2, 4, figsize=(7.0, 3.55))
    for column, name in enumerate(MAIN_COURSES):
        course = COURSES[name]
        model = load(path_for(name, 0))
        free = is_free(course, grid)
        latent = model.encode(grid[free])
        goal = model.encode(np.array(course.hole)[None])[0]
        learned = np.full(size * size, np.nan)
        learned[free] = (latent - goal).norm(dim=1).numpy()
        true = np.full(size * size, np.nan)
        true[free] = lookup(geodesic_map(course), grid[free])
        for row, values in enumerate((learned, true)):
            ax = axes[row, column]
            limit = np.nanpercentile(values, 99)
            shown = np.ma.masked_invalid(values.reshape(size, size))
            colormap = plt.get_cmap("viridis").copy()
            colormap.set_bad("#3d3f46")
            ax.imshow(shown, cmap=colormap, vmin=0, vmax=limit, extent=(0, 1, 1, 0))
            ax.plot(*course.hole, marker="o", ms=3, mfc="white", mec=INK, mew=0.4)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axes[0, column].set_title(name.capitalize(), fontsize=8, pad=3)
    axes[0, 0].set_ylabel("Learned latent distance", fontsize=7.5)
    axes[1, 0].set_ylabel("True path length", fontsize=7.5)
    fig.subplots_adjust(left=0.035, right=0.995, top=0.94, bottom=0.01, wspace=0.04, hspace=0.05)
    fig.savefig(FIGURES / "distance_maps.png")
    plt.close(fig)


def power_figure(rows: list[dict]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.65))
    for course, color, marker in (("gate", BLUE, "o"), ("slalom", ORANGE, "s")):
        powers = (0.25, 0.5, 1.0)
        for ax, key in zip(axes, ("wall_gap", "success")):
            points = []
            for power in powers:
                group = [float(r[key]) for r in rows if r["course"] == course and (
                    (r["setting"] == "power_scale" and float(r["value"]) == power)
                    or (r["setting"] == "baseline" and power == 1.0))]
                points.append(group)
            means = [np.mean(group) for group in points]
            sds = [np.std(group, ddof=1) for group in points]
            ax.errorbar(powers, means, yerr=sds, color=color, marker=marker, ms=3, lw=1.1, capsize=1.2,
                        elinewidth=0.6, label=course.capitalize())
    axes[0].axhline(1.0, color=MUTED, lw=0.5, ls=(0, (3, 2)))
    axes[0].set_ylabel("Wall gap")
    axes[0].set_ylim(0, None)
    axes[1].set_ylabel("Success rate")
    axes[1].set_ylim(0, 1.05)
    axes[0].legend(loc="upper left", fontsize=6.5, handlelength=1.4, borderaxespad=0.1)
    for ax in axes:
        ax.set_xticks([0.25, 0.5, 1.0], ["1/4", "1/2", "Full"])
        ax.set_xlabel("Shot power")
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(FIGURES / "power.png")
    plt.close(fig)


def wall_profile() -> None:
    """Latent step across the wall row, for the real wall and the ghost wall."""
    from train_models import CHECKPOINTS

    positions = np.arange(0.08, 0.84, 0.02)
    start = np.stack([positions, np.full_like(positions, 0.6)], 1)
    end = start + [0.09, 0.0]
    fig, ax = plt.subplots(figsize=(3.4, 1.55))
    variants = (("Real wall", BLUE, lambda seed: path_for("gate", seed)),
                ("Dead wall", "#1baf7a", lambda seed: CHECKPOINTS / "ablation" / f"gate_dead_seed{seed}.pt"),
                ("Ghost wall", ORANGE, lambda seed: CHECKPOINTS / "ablation" / f"gate_ghost_seed{seed}.pt"))
    for label, color, path in variants:
        curves = []
        for seed in SEEDS:
            model = load(path(seed))
            curves.append((model.encode(start) - model.encode(end)).norm(dim=1).numpy())
        curves = np.array(curves)
        # Pairs with an end inside the real wall are unreachable there, so both are masked.
        solid = ~(is_free(COURSES["gate"], start) & is_free(COURSES["gate"], end))
        shown = np.where(solid, np.nan, curves.mean(0))
        ax.plot(positions + 0.045, shown, color=color, lw=1.2, marker="o", ms=1.8, label=label)
    ax.axvspan(0.485, 0.515, color="#3d3f46", alpha=0.25, lw=0)
    ax.set_xlabel("Midpoint of a pair 0.09 apart, along y = 0.6")
    ax.set_ylabel("Latent distance")
    ax.set_ylim(0, None)
    ax.set_xlim(0.08, 0.92)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8])
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.legend(loc="upper left", fontsize=6.5, handlelength=1.4, borderaxespad=0.1)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIGURES / "wall_profile.png")
    plt.close(fig)


def revision_pointers() -> list[str]:
    """Where the revision's audited numbers live; they are not recomputed here."""
    return ["", "## Revision audits (computed by their own scripts)", "",
            "| Question | Script | Output |", "|---|---|---|",
            "| Every number cited in the paper and slides, recomputed from raw CSVs | `audit_numbers.py` | "
            "`results/headline_numbers.md` |",
            "| Are the shots the search picks forecast well, and do they shorten the path? Learned forecast + "
            "straight-line score (E1, E2) | `selected_shots.py` | `results/selected_shots_summary.md`, "
            "`results/selected_shots.csv`, `results/selected_shots_episodes.csv` |",
            "| Why Flipped Gate fails; corrected counts with the tee (E3) | `gate_flip_mechanism.py` | "
            "`results/gate_flip_summary.md`, `results/gate_flip_mechanism.csv`, "
            "`results/gate_flip_first_shots.csv` |",
            "| Training on both Gate openings (E4) | `multi_layout.py` | `results/multi_layout_summary.md`, "
            "`results/multi_layout.csv` |",
            "| The browser's model shot, traced (E0, paper Figure 1) | `demo/trace_shot.mjs` | "
            "`results/gate_browser_trace.json` |",
            "| Figures 1-2 and the slide figures, drawn from the trace | `report/figures/make_trace_figures.py` | "
            "`report/figures/shot_trace*.pdf`, `report/figures/flip_trace.pdf` |"]


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    episodes = [row for seed in SEEDS for row in read(f"episodes_seed{seed}.csv")]
    episodes.extend(read("episodes_seedfinish.csv"))
    shapes = read("geometry_all.csv")
    ablations, ghosts = read("ablations.csv"), read("ghost_control.csv")
    summary, lines = planner_table(episodes)
    with (RESULTS / "planner_summary.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    lines = ["# Results summary", "", "Three model seeds per course and 20 episodes per seed. Seeds are the"
             " replication unit.", ""] + lines
    lines += geometry_table(shapes) + ablation_table(ablations) + ghost_table(ghosts) + factorial_table()
    lines += pocket_data_table() + revision_pointers()
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    distance_maps()
    power_figure(ablations)
    wall_profile()
    print("Wrote results/summary.md and report figures")


if __name__ == "__main__":
    main()
