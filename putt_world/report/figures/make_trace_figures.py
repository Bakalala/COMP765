"""Draw the shot-trace figures for the report and the station slides.

Every coordinate, score and miss comes from ``results/gate_browser_trace.json``
(written by ``demo/trace_shot.mjs``: a Node replay of the browser's model shot,
seed-0 export, search seed 1000 + shots taken). Nothing is typed by hand.

Run from ``putt_world/``:

    PYTHONDONTWRITEBYTECODE=1 .venv/bin/python report/figures/make_trace_figures.py

Outputs (in ``report/figures/``):
    shot_trace.pdf       four panels in a row (paper Figure 1)
    shot_trace_2x2.pdf   the same four panels as a 2x2 grid (slide 1)
    flip_trace.pdf       Original vs Flipped Gate, same model, same search seeds
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
TRACE = json.loads((ROOT / "results" / "gate_browser_trace.json").read_text())
OUT = Path(__file__).resolve().parent

TURF, WALL, INK, MUTED = "#EEF4E8", "#3E4A46", "#22312A", "#6F6E69"
GOLD, PATH, DOT, RED = "#B07A1E", "#1F7A6C", "#7C8DB5", "#B5482F"

plt.rcParams.update({
    "font.family": "serif", "font.size": 7.5, "text.color": INK,
    "axes.edgecolor": WALL, "savefig.dpi": 300, "pdf.fonttype": 42,
})


def board(ax, layout: dict, *, xlim=(0, 1), ylim=(0, 1), title: str | None = None) -> None:
    """Course in course units, y pointing down as in the simulator."""
    fig = layout["figure"]
    ax.add_patch(Rectangle((0, 0), 1, 1, facecolor=TURF, edgecolor="none", zorder=0))
    for x0, y0, x1, y1 in fig["borders"] + fig["walls"]:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, facecolor=WALL, edgecolor="none", zorder=1))
    hx, hy = fig["hole"]
    ax.add_patch(Circle((hx, hy), fig["hole_radius"], facecolor=INK, edgecolor="none", zorder=2))
    ax.set_xlim(*xlim)
    ax.set_ylim(ylim[1], ylim[0])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    if title:
        ax.set_title(title, fontsize=8, loc="left", pad=3)


def ball(ax, pos, *, face="white", size=0.018, z=6) -> None:
    ax.add_patch(Circle(pos, size, facecolor=face, edgecolor=INK, linewidth=0.8, zorder=z))


def ring(ax, pos, *, size=0.027, z=7, lw=1.4, color=GOLD) -> None:
    ax.add_patch(Circle(pos, size, facecolor=(0.69, 0.48, 0.12, 0.15), edgecolor=color,
                        linewidth=lw, zorder=z))


def path_of(shot: dict):
    xs, ys = zip(*shot["path"])
    return xs, ys


def label(ax, xy, text, *, dx=0.0, dy=0.0, ha="left", color=INK, size=6.8, z=9, box=True) -> None:
    kw = dict(fontsize=size, ha=ha, va="center", color=color, zorder=z)
    if box:
        kw["bbox"] = dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.85)
    ax.text(xy[0] + dx, xy[1] + dy, text, **kw)


def trace_panels(axes) -> None:
    gate = TRACE["original_gate"]
    shot = gate["episode"]["shots"][0]
    refs = gate["reference_scores"]
    tee, hole = gate["figure"]["start"], gate["figure"]["hole"]
    straight = next(c for c in gate["tee_grid"]["cells"] if c["angle_deg"] == 0 and c["power"] == 1)

    # (a) board, goal scores, proposed shot
    ax = axes[0]
    board(ax, gate, title="1  Board and goal score")
    ax.plot([tee[0], hole[0]], [tee[1], hole[1]], color=MUTED, lw=0.8, ls=(0, (3, 2)), zorder=3)
    for key, dx, ha in (("tee", 0.0, "center"), ("against_wall_cup_height", -0.03, "right"),
                        ("in_gap", 0.0, "center"), ("beside_cup", 0.0, "center")):
        pos, score = refs[key]["pos"], refs[key]["score"]
        if key != "tee":
            ax.plot(*pos, marker="x", color=RED, ms=3.5, mew=0.9, zorder=5)
        dy = {"tee": 0.085, "in_gap": -0.085, "beside_cup": 0.10, "against_wall_cup_height": 0.10}[key]
        label(ax, pos, f"{score:.1f}", dx=dx, dy=dy, ha=ha, color=RED)
    ax.add_patch(FancyArrowPatch(tee, (tee[0] + 0.25 * shot["action"][0], tee[1] + 0.25 * shot["action"][1]),
                                 arrowstyle="-|>", mutation_scale=7, color=GOLD, lw=1.3, zorder=8))
    ball(ax, tee)
    label(ax, (0.5, 0.93), "red: goal score at a spot\n(lower = looks closer to cup)", ha="center", size=6.2)

    # (b) candidate forecasts and the chosen ring
    ax = axes[1]
    board(ax, gate, title="2  Predict, then score")
    rounds = shot["rounds"]
    for i, rnd in enumerate(rounds):
        xs, ys = zip(*rnd["candidate_forecasts"])
        ax.scatter(xs, ys, s=5, color=DOT, alpha=0.35 + 0.1 * i, linewidths=0, zorder=4)
    sx, sy = straight["forecast"]
    ax.plot(sx, sy, marker="s", ms=3.6, mfc="white", mec=RED, mew=0.9, zorder=6)
    label(ax, (sx, sy), f"straight, full power:\nscore {straight['predicted_score']:.1f}", dy=0.17,
          color=RED, size=6.2)
    ring(ax, shot["chosen_forecast"])
    label(ax, shot["chosen_forecast"], f"forecast\nscore {shot['predicted_score']:.2f}", dx=0.05, dy=0.13,
          color=GOLD)
    ball(ax, tee)

    # (c) the simulator rolls the ball
    ax = axes[2]
    board(ax, gate, title="3  Play")
    xs, ys = path_of(shot)
    ax.plot(xs, ys, color=PATH, lw=1.3, zorder=5)
    ring(ax, shot["chosen_forecast"], z=4)
    ball(ax, tee, face="#DDE6E1", size=0.014)
    ball(ax, shot["stop"])
    label(ax, (0.5, 0.93), f"full power, {shot['angle_deg_up_is_positive']:.1f}° up-right;\n"
          "the simulator runs only now", ha="center", size=6.2)

    # (d) zoom on forecast vs actual stop
    ax = axes[3]
    fx, fy = shot["chosen_forecast"]
    px, py = shot["stop"]
    cx, cy = (fx + px) / 2, (fy + py) / 2
    half = 0.085
    board(ax, gate, xlim=(cx - half, cx + half), ylim=(cy - half, cy + half), title="4  Actual stop vs forecast")
    ax.plot(xs, ys, color=PATH, lw=1.3, zorder=5)
    ring(ax, (fx, fy), size=0.012, lw=1.6)
    ball(ax, (px, py), size=0.006)
    ax.plot([fx, px], [fy, py], color=INK, lw=0.7, ls=(0, (2, 1.5)), zorder=8)
    label(ax, (px, py), "Actual stop", dx=0.012, dy=0.022, size=6.5)
    label(ax, (fx, fy), "Forecast", dx=0.014, dy=-0.016, color=GOLD, size=6.5)
    label(ax, (cx, cy + 0.065), f"miss {100 * shot['miss']:.1f}% of course width\n"
          f"(cup radius {100 * gate['figure']['hole_radius']:.0f}%)", ha="center", size=6.4)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color(MUTED)
        spine.set_linewidth(0.6)


def shot_trace() -> None:
    fig, axes = plt.subplots(1, 4, figsize=(7.0, 1.95))
    trace_panels(axes)
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.9, wspace=0.06)
    fig.savefig(OUT / "shot_trace.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(3.9, 4.05))
    trace_panels(axes.ravel())
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.95, wspace=0.06, hspace=0.12)
    fig.savefig(OUT / "shot_trace_2x2.pdf")
    plt.close(fig)


def flip_trace() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.95))
    for ax, key, title, shown in ((axes[0], "original_gate", "Original Gate (trained)", 3),
                                  (axes[1], "flipped_gate", "Flipped Gate (never seen)", 2)):
        layout = TRACE[key]
        shots = layout["episode"]["shots"]
        board(ax, layout, title=title)
        for i, shot in enumerate(shots[:shown]):
            xs, ys = path_of(shot)
            ax.plot(xs, ys, color=PATH, lw=1.0, alpha=1.0 if i < 2 else 0.6, zorder=5)
            if shot["sunk"]:
                continue
            ring(ax, shot["chosen_forecast"], size=0.026, lw=1.2)
            ball(ax, shot["stop"], size=0.014)
            ax.plot(*zip(shot["chosen_forecast"], shot["stop"]), color=INK, lw=0.6, ls=(0, (2, 1.5)), zorder=8)
            fx, fy = shot["chosen_forecast"]
            ax.text(fx + 0.04, fy - 0.045, str(shot["shot"]), fontsize=6.5, ha="center", va="center",
                    color=GOLD, zorder=9, fontweight="bold")
        ball(ax, layout["figure"]["start"], face="#DDE6E1", size=0.014)
        ep = layout["episode"]
        if ep["sunk"]:
            note = f"sinks on shot {ep['strokes']}"
        else:
            s2 = shots[1]
            note = f"shot 2 miss {100 * s2['miss']:.0f}%; no sink in {ep['strokes']}"
        label(ax, (0.5, 0.93) if key == "original_gate" else (0.5, 0.88), note, ha="center", size=6.2)
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.01, top=0.9, wspace=0.06)
    fig.savefig(OUT / "flip_trace.pdf")
    plt.close(fig)


if __name__ == "__main__":
    shot_trace()
    flip_trace()
    print("Wrote report/figures/shot_trace.pdf, shot_trace_2x2.pdf, flip_trace.pdf")
