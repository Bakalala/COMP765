# Results summary

Three model seeds per course and 20 episodes per seed. Seeds are the replication unit.

## Planner success (mean ± SD over seeds; shots when sunk in brackets)

| Planner | open | gate | slalom | pocket |
|---|---:|---:|---:|---:|
| random | 0.13 ± 0.10 (7.1) | 0.13 ± 0.15 (4.6) | 0.15 ± 0.05 (3.9) | 0.07 ± 0.03 (5.0) |
| aim | 1.00 ± 0.00 (1.4) | 0.47 ± 0.16 (1.2) | 0.27 ± 0.13 (1.1) | 0.10 ± 0.05 (1.2) |
| true physics, straight cost | 1.00 ± 0.00 (1.4) | 0.73 ± 0.10 (2.0) | 0.35 ± 0.13 (2.0) | 0.40 ± 0.26 (3.0) |
| true physics, geodesic cost | 1.00 ± 0.00 (1.4) | 1.00 ± 0.00 (2.3) | 1.00 ± 0.00 (2.7) | 1.00 ± 0.00 (2.5) |
| latent L2, H=1 | 0.93 ± 0.12 (1.9) | 1.00 ± 0.00 (2.2) | 0.97 ± 0.06 (3.4) | 0.48 ± 0.06 (3.2) |
| latent L2, H=2 | 0.47 ± 0.29 (5.4) | 0.42 ± 0.38 (5.2) | 0.55 ± 0.09 (5.9) | 0.45 ± 0.13 (4.3) |
| latent L2, H=3 | 0.20 ± 0.05 (7.0) | 0.17 ± 0.08 (4.5) | 0.38 ± 0.15 (7.7) | 0.32 ± 0.26 (6.2) |
| latent L2 anytime, H=3 | 0.95 ± 0.09 (2.2) | 1.00 ± 0.00 (3.2) | 0.98 ± 0.03 (4.4) | 0.28 ± 0.10 (4.5) |
| neighbour graph, H=1 | 0.95 ± 0.05 (1.6) | 1.00 ± 0.00 (2.2) | 1.00 ± 0.00 (3.1) | 0.48 ± 0.34 (4.1) |
| shot graph replay, H=1 | 0.62 ± 0.33 (1.4) | 0.87 ± 0.19 (2.3) | 0.98 ± 0.03 (3.7) | 0.57 ± 0.20 (3.2) |
| shot graph model, H=1 | 0.60 ± 0.35 (1.3) | 0.82 ± 0.20 (2.4) | 1.00 ± 0.00 (3.6) | 0.55 ± 0.23 (4.0) |
| shot graph + L2 finish (post hoc) | 0.92 ± 0.10 (2.1) | 1.00 ± 0.00 (2.1) | 1.00 ± 0.00 (3.4) | 0.40 ± 0.26 (2.4) |

## Latent geometry

| Course | Spearman vs path length | Spearman vs straight line | Near-hole Spearman | Wall gap | Probe RMSE |
|---|---:|---:|---:|---:|---:|
| open | 0.93 ± 0.03 | 0.93 ± 0.03 | 0.81 ± 0.08 | n/a | 0.01 ± 0.00 |
| gate | 0.79 ± 0.01 | 0.77 ± 0.02 | 0.70 ± 0.07 | 7.88 ± 0.99 | 0.02 ± 0.00 |
| slalom | 0.82 ± 0.04 | 0.77 ± 0.06 | 0.63 ± 0.08 | 8.33 ± 0.11 | 0.02 ± 0.00 |
| pocket | 0.79 ± 0.01 | 0.72 ± 0.04 | 0.41 ± 0.13 | 6.99 ± 0.51 | 0.03 ± 0.00 |

## Ablations

| Setting | Value | Course | Seeds | Wall gap | Spearman vs path length | Success | Probe RMSE |
|---|---:|---|---:|---:|---:|---:|---:|
| baseline | 1 | gate | 3 | 7.88 ± 0.99 | 0.79 ± 0.01 | 1.00 ± 0.00 | 0.02 ± 0.00 |
| baseline | 1 | slalom | 3 | 8.33 ± 0.11 | 0.82 ± 0.04 | 0.98 ± 0.03 | 0.02 ± 0.00 |
| power_scale | 0.25 | gate | 3 | 1.93 ± 0.15 | 0.17 ± 0.02 | 0.17 ± 0.08 | 0.02 ± 0.00 |
| power_scale | 0.25 | slalom | 3 | 2.05 ± 0.10 | 0.22 ± 0.01 | 0.12 ± 0.08 | 0.02 ± 0.00 |
| power_scale | 0.5 | gate | 3 | 4.04 ± 0.31 | 0.51 ± 0.01 | 0.37 ± 0.13 | 0.01 ± 0.00 |
| power_scale | 0.5 | slalom | 3 | 5.05 ± 0.10 | 0.44 ± 0.03 | 0.35 ± 0.13 | 0.03 ± 0.00 |
| transitions | 5000 | gate | 2 | 6.72 ± 1.91 | 0.66 ± 0.02 | 0.93 ± 0.11 | 0.07 ± 0.01 |
| transitions | 20000 | gate | 2 | 8.05 ± 1.43 | 0.79 ± 0.00 | 1.00 ± 0.00 | 0.02 ± 0.01 |
| weight | 0.01 | gate | 2 | 12.85 ± 17.47 | 0.34 ± 0.80 | 0.50 ± 0.71 | 0.13 ± 0.13 |
| weight | 1 | gate | 2 | 2.57 ± 0.11 | 0.54 ± 0.03 | 0.95 ± 0.00 | 0.02 ± 0.00 |

## Wall controls

| Variant | Seeds | Wall gap |
|---|---:|---:|
| real wall | 3 | 7.88 ± 0.99 |
| dead wall | 3 | 3.82 ± 0.22 |
| ghost wall | 3 | 0.96 ± 0.01 |

## Dynamics and cost swapped (H=1)

| Dynamics, cost | open | gate | slalom | pocket |
|---|---:|---:|---:|---:|
| physics, latent L2 | 1.00 ± 0.00 | 0.95 ± 0.09 | 0.88 ± 0.13 | 1.00 ± 0.00 |
| physics, shot graph | 0.72 ± 0.26 | 0.93 ± 0.12 | 0.98 ± 0.03 | 0.92 ± 0.10 |
| predictor, latent L2 | 0.88 ± 0.16 | 1.00 ± 0.00 | 0.98 ± 0.03 | 0.50 ± 0.18 |
| predictor, path length | 1.00 ± 0.00 | 1.00 ± 0.00 | 0.88 ± 0.20 | 0.53 ± 0.28 |

## Prediction error and rank

| Course | Error, wall shots | Error, other shots | Effective rank |
|---|---:|---:|---:|
| open | nan | 0.031 | 6.2 |
| gate | 0.052 | 0.044 | 6.8 |
| slalom | 0.059 | 0.054 | 7.3 |
| pocket | 0.074 | 0.041 | 7.1 |

## Share of random shots changed by a wall

| Course | Power | Share |
|---|---:|---:|
| gate | 1 | 0.228 |
| gate | 0.5 | 0.068 |
| gate | 0.25 | 0.017 |
| slalom | 1 | 0.415 |
| slalom | 0.5 | 0.134 |
| slalom | 0.25 | 0.035 |

## Pocket with matched rollout search seeds

| Dynamics | Sunk | Attempts | Per-seed mean ± SD | Course tee sunk |
|---|---:|---:|---:|---:|
| predictor | 24 | 60 | 0.40 ± 0.09 | 0/3 |
| physics | 60 | 60 | 1.00 ± 0.00 | 3/3 |

## Pocket training data sweep

Each model faced the same 60 uniform starts (52 with the direct line blocked)
plus the fixed tee. Prediction errors use 6,000 held-out random shots, including
1,836 whose endpoints changed when the interior walls were removed.
Errors are percentages of course width. Each cell reports a mean ± sample SD over model seeds.

| Distinct shots | Success (%) | Blocked success (%) | Tee sunk | Median error, all (%) | Median error, wall (%) | 90th pct. error, wall (%) | Encoded endpoint error, wall (%) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5,000 | 43.33 ± 6.67 | 39.74 ± 4.00 | 0/3 | 5.31 ± 0.29 | 8.47 ± 0.17 | 20.22 ± 0.64 | 5.00 ± 0.39 |
| 20,000 | 57.78 ± 4.81 | 58.33 ± 4.84 | 2/3 | 4.78 ± 0.24 | 7.55 ± 0.07 | 17.60 ± 0.25 | 2.87 ± 0.43 |
| 60,000 | 43.33 ± 1.67 | 43.59 ± 1.11 | 2/3 | 4.79 ± 0.60 | 7.34 ± 0.61 | 17.79 ± 1.38 | 2.66 ± 0.44 |

The stationary-ball baseline has a 20.71% median error for the wall-affected shots.
Encoded endpoint error is the location decoding error when the probe receives an image of
the true resting position. It measures the probe and representation without a rollout.
The same starts repeat across model seeds. Reported SD measures variation between models.

Success change from 5,000 to 20,000 shots: +14.4 percentage points (paired by seed: +5.0, +26.7, +11.7).

Success change from 5,000 to 60,000 shots: +0.0 percentage points (paired by seed: -8.3, +8.3, +0.0).

| Reference planner | Uniform starts sunk | Blocked starts sunk | Tee sunk |
|---|---:|---:|---:|
| direct aim | 8/60 | 0/52 | 0/1 |
| true physics, path-length cost | 60/60 | 52/52 | 1/1 |

### Recheck on new starts

The same checkpoints plan from 60 new uniform starts per model, with fresh paired search seeds.

| Distinct shots | Success (%) | Per-seed counts out of 60 |
|---:|---:|---|
| 5,000 | 41.11 ± 0.96 | 25, 25, 24 |
| 20,000 | 45.56 ± 6.74 | 25, 32, 25 |
| 60,000 | 38.89 ± 15.12 | 15, 33, 22 |

## Revision audits (computed by their own scripts)

| Question | Script | Output |
|---|---|---|
| Every number cited in the paper and slides, recomputed from raw CSVs | `audit_numbers.py` | `results/headline_numbers.md` |
| Are the shots the search picks forecast well, and do they shorten the path? Learned forecast + straight-line score (E1, E2) | `selected_shots.py` | `results/selected_shots_summary.md`, `results/selected_shots.csv`, `results/selected_shots_episodes.csv` |
| Why Flipped Gate fails; corrected counts with the tee (E3) | `gate_flip_mechanism.py` | `results/gate_flip_summary.md`, `results/gate_flip_mechanism.csv`, `results/gate_flip_first_shots.csv` |
| Training on both Gate openings (E4) | `multi_layout.py` | `results/multi_layout_summary.md`, `results/multi_layout.csv` |
| The browser's model shot, traced (E0, paper Figure 1) | `demo/trace_shot.mjs` | `results/gate_browser_trace.json` |
| Figures 1-2 and the slide figures, drawn from the trace | `report/figures/make_trace_figures.py` | `report/figures/shot_trace*.pdf`, `report/figures/flip_trace.pdf` |
