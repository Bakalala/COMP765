"""Plot Pocket ball positions before and after shots from the existing training generator."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

from golf import BALL_RADIUS, COURSES, is_free
from model import make_dataset
from train_models import SEEDS


def accessible_area(course, edges: np.ndarray) -> np.ndarray:
    # Partition at the histogram edges and inflated obstacle boundaries, so each
    # subrectangle is entirely free or entirely solid.
    lower = course.solid[:, :2] - BALL_RADIUS
    upper = course.solid[:, 2:] + BALL_RADIUS
    x, y = [np.unique(np.clip(np.r_[edges, lower[:, i], upper[:, i]], 0, 1)) for i in range(2)]
    centers = np.meshgrid((x[:-1] + x[1:]) / 2, (y[:-1] + y[1:]) / 2, indexing="ij")
    points = np.column_stack([axis.ravel() for axis in centers])
    weights = np.outer(np.diff(x), np.diff(y)).ravel() * is_free(course, points)
    return np.histogram2d(*points.T, bins=edges, weights=weights)[0]


def relative_density(points: np.ndarray, edges: np.ndarray, area: np.ndarray) -> np.ndarray:
    counts = np.histogram2d(*points.T, bins=edges)[0]
    expected = len(points) * area / area.sum()
    return np.divide(counts, expected, out=np.full_like(expected, np.nan), where=expected > 0)


def main() -> None:
    course = COURSES["pocket"]
    samples = [make_dataset(course, 60_000, seed) for seed in SEEDS]
    starts, stops = [np.concatenate([data[key] for data in samples]) for key in ("start", "final")]
    sunk = (stops == np.asarray(course.hole, dtype=stops.dtype)).all(axis=1)
    edges = np.linspace(0, 1, 11)
    area = accessible_area(course, edges)
    plt.rcParams.update({"font.family": "serif", "font.size": 8})
    figure, axes = plt.subplots(1, 2, figsize=(3.35, 2.05), layout="constrained")
    norm = TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=2.0)
    for ax, points, title in zip(axes, (starts, stops[~sunk]), ("Starts", "Stops outside cup")):
        values = relative_density(points, edges, area)
        chart = ax.imshow(values.T, extent=(0, 1, 1, 0), cmap="RdBu_r", norm=norm, interpolation="nearest")
        for x0, y0, x1, y1 in course.solid:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor="#2c333a", zorder=3))
        ax.plot(*course.hole, marker="o", ms=4, color="#2c333a", mfc="white", mew=1, zorder=4)
        ax.set(title=title, xticks=[], yticks=[])
    figure.colorbar(chart, ax=axes, location="bottom", shrink=0.86, aspect=25, extend="max",
                    ticks=[0, 0.5, 1, 1.5, 2], label="Density relative to uniform free area")
    output = Path(__file__).parent / "results" / "pocket_coverage.png"
    figure.savefig(output, dpi=300)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
