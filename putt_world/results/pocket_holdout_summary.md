# Pocket spatial holdout

The training seed is the replication unit. Values are mean ± sample SD across seeds.
Landing misses are percentages of course width.
The cup radius is 4% of course width. Episode success uses the ten-shot limit.

## Training mix

The replacement count compares B with A and C with B. Core counts refer to example centers.

| Seed | Arm | Replaced | Core starts | Core endpoints | Nearby starts | Sinks | Wall-affected (%) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | A · Full | 0 | 737 | 830 | 2785 | 478 | 30.11 |
| 0 | B · Withheld | 3803 | 0 | 0 | 2686 | 573 | 26.37 |
| 0 | C · Nearby | 4000 | 0 | 0 | 6686 | 573 | 31.79 |
| 1 | A · Full | 0 | 719 | 837 | 2790 | 463 | 29.42 |
| 1 | B · Withheld | 3867 | 0 | 0 | 2695 | 555 | 25.68 |
| 1 | C · Nearby | 4000 | 0 | 0 | 6695 | 555 | 31.30 |
| 2 | A · Full | 0 | 758 | 834 | 2748 | 493 | 30.05 |
| 2 | B · Withheld | 3774 | 0 | 0 | 2684 | 617 | 26.48 |
| 2 | C · Nearby | 4000 | 0 | 0 | 6684 | 617 | 31.66 |

## Paired effects on the pooled core patches

| Comparison | Metric | Seed 0 | Seed 1 | Seed 2 | Mean ± SD |
|---|---|---:|---:|---:|---:|
| B − A | Median landing miss | +2.73 | +5.96 | +5.30 | 4.66 ± 1.71 |
| B − A | Sink rate (percentage points) | +34.17 | -18.33 | -46.67 | -10.28 ± 41.01 |
| C − B | Median landing miss | -0.11 | -3.65 | -2.53 | -2.09 ± 1.81 |
| C − B | Sink rate (percentage points) | -7.50 | +25.00 | +11.67 | 9.72 ± 16.34 |

## Wall-sensitive and withheld endpoints

Core shots only. Errors are medians of decoded landings and of decoded true endpoints.

| Subset | Arm | Shots per seed | Median landing miss | Median encoded-endpoint miss |
|---|---|---:|---:|---:|
| Walls affect endpoint | A · Full | 1398 | 8.27 ± 0.40 | 3.45 ± 0.20 |
| Walls affect endpoint | B · Withheld | 1398 | 13.91 ± 1.86 | 4.53 ± 0.78 |
| Walls affect endpoint | C · Nearby | 1398 | 12.09 ± 0.63 | 2.87 ± 0.11 |
| Endpoint inside a core | A · Full | 521 | 7.44 ± 0.62 | 7.78 ± 0.72 |
| Endpoint inside a core | B · Withheld | 521 | 10.07 ± 2.03 | 6.91 ± 0.60 |
| Endpoint inside a core | C · Nearby | 521 | 6.93 ± 0.48 | 5.78 ± 1.43 |

## One-shot predictions

Each entry first summarizes the frozen shots within one training seed.
Encoded-endpoint miss uses the decoded image of the simulator endpoint.

| Panel | Arm | Shots per seed | Median miss | 90th-percentile miss | Within 4% of true endpoint (%) | Median encoded-endpoint miss | Median stationary-ball miss |
|---|---|---:|---:|---:|---:|---:|---:|
| core | A · Full | 3000 | 7.38 ± 0.15 | 16.48 ± 0.82 | 20.93 ± 0.10 | 3.46 ± 0.29 | 16.36 ± 0.00 |
| core | B · Withheld | 3000 | 12.04 ± 1.55 | 25.81 ± 2.20 | 7.88 ± 1.82 | 4.51 ± 0.80 | 16.36 ± 0.00 |
| core | C · Nearby | 3000 | 9.95 ± 0.33 | 24.96 ± 0.79 | 14.52 ± 0.69 | 2.91 ± 0.17 | 16.36 ± 0.00 |
| core, top | A · Full | 1500 | 7.32 ± 0.36 | 15.95 ± 1.24 | 20.64 ± 1.39 | 3.73 ± 0.11 | 16.35 ± 0.00 |
| core, top | B · Withheld | 1500 | 12.90 ± 2.01 | 27.11 ± 2.34 | 8.29 ± 3.28 | 4.46 ± 0.23 | 16.35 ± 0.00 |
| core, top | C · Nearby | 1500 | 11.59 ± 1.04 | 26.42 ± 2.19 | 10.67 ± 0.88 | 2.78 ± 0.33 | 16.35 ± 0.00 |
| core, bottom | A · Full | 1500 | 7.42 ± 0.09 | 16.97 ± 1.22 | 21.22 ± 1.19 | 3.21 ± 0.45 | 16.36 ± 0.00 |
| core, bottom | B · Withheld | 1500 | 11.52 ± 2.61 | 22.29 ± 4.60 | 7.47 ± 2.80 | 4.59 ± 1.52 | 16.36 ± 0.00 |
| core, bottom | C · Nearby | 1500 | 8.80 ± 1.02 | 22.66 ± 2.25 | 18.38 ± 2.27 | 3.12 ± 0.35 | 16.36 ± 0.00 |
| retained_blocked | A · Full | 1200 | 5.13 ± 0.33 | 12.40 ± 0.33 | 36.97 ± 2.62 | 2.40 ± 0.16 | 24.29 ± 0.00 |
| retained_blocked | B · Withheld | 1200 | 5.14 ± 0.27 | 13.76 ± 1.54 | 37.36 ± 2.62 | 2.65 ± 0.40 | 24.29 ± 0.00 |
| retained_blocked | C · Nearby | 1200 | 5.14 ± 0.25 | 13.15 ± 0.94 | 37.00 ± 1.42 | 1.93 ± 0.04 | 24.29 ± 0.00 |
| retained_blocked, top | A · Full | 600 | 5.27 ± 0.27 | 12.52 ± 0.88 | 34.44 ± 3.56 | 2.52 ± 0.20 | 24.49 ± 0.00 |
| retained_blocked, top | B · Withheld | 600 | 5.07 ± 0.27 | 14.22 ± 1.40 | 38.44 ± 3.26 | 2.65 ± 0.31 | 24.49 ± 0.00 |
| retained_blocked, top | C · Nearby | 600 | 4.94 ± 0.30 | 13.06 ± 1.07 | 38.67 ± 2.18 | 1.98 ± 0.09 | 24.49 ± 0.00 |
| retained_blocked, bottom | A · Full | 600 | 4.95 ± 0.61 | 12.40 ± 0.08 | 39.50 ± 6.83 | 2.30 ± 0.16 | 23.87 ± 0.00 |
| retained_blocked, bottom | B · Withheld | 600 | 5.20 ± 0.24 | 13.15 ± 1.72 | 36.28 ± 2.28 | 2.64 ± 0.55 | 23.87 ± 0.00 |
| retained_blocked, bottom | C · Nearby | 600 | 5.36 ± 0.31 | 13.02 ± 0.75 | 35.33 ± 1.42 | 1.91 ± 0.04 | 23.87 ± 0.00 |

## Planning

| Panel | Planner | Seed 0 | Seed 1 | Seed 2 | Sink rate (%) |
|---|---|---:|---:|---:|---:|
| core | A · Full | 62/120 | 65/120 | 87/120 | 59.44 ± 11.38 |
| core | B · Withheld | 103/120 | 43/120 | 31/120 | 49.17 ± 32.15 |
| core | C · Nearby | 94/120 | 73/120 | 45/120 | 58.89 ± 20.49 |
| core | direct_aim | — | — | — | 1/120 (0.83%) |
| core | physics_geodesic | — | — | — | 120/120 (100.00%) |
| core, top | A · Full | 23/60 | 44/60 | 40/60 | 59.44 ± 18.58 |
| core, top | B · Withheld | 53/60 | 26/60 | 16/60 | 52.78 ± 31.90 |
| core, top | C · Nearby | 46/60 | 38/60 | 24/60 | 60.00 ± 18.56 |
| core, top | direct_aim | — | — | — | 1/60 (1.67%) |
| core, top | physics_geodesic | — | — | — | 60/60 (100.00%) |
| core, bottom | A · Full | 39/60 | 21/60 | 47/60 | 59.44 ± 22.19 |
| core, bottom | B · Withheld | 50/60 | 17/60 | 15/60 | 45.56 ± 32.76 |
| core, bottom | C · Nearby | 48/60 | 35/60 | 21/60 | 57.78 ± 22.51 |
| core, bottom | direct_aim | — | — | — | 0/60 (0.00%) |
| core, bottom | physics_geodesic | — | — | — | 60/60 (100.00%) |
| retained_blocked | A · Full | 65/120 | 64/120 | 82/120 | 58.61 ± 8.43 |
| retained_blocked | B · Withheld | 109/120 | 45/120 | 23/120 | 49.17 ± 37.23 |
| retained_blocked | C · Nearby | 53/120 | 41/120 | 41/120 | 37.50 ± 5.77 |
| retained_blocked | direct_aim | — | — | — | 0/120 (0.00%) |
| retained_blocked | physics_geodesic | — | — | — | 120/120 (100.00%) |
| retained_blocked, top | A · Full | 33/60 | 28/60 | 37/60 | 54.44 ± 7.52 |
| retained_blocked, top | B · Withheld | 55/60 | 29/60 | 8/60 | 51.11 ± 39.24 |
| retained_blocked, top | C · Nearby | 23/60 | 17/60 | 24/60 | 35.56 ± 6.31 |
| retained_blocked, top | direct_aim | — | — | — | 0/60 (0.00%) |
| retained_blocked, top | physics_geodesic | — | — | — | 60/60 (100.00%) |
| retained_blocked, bottom | A · Full | 32/60 | 36/60 | 45/60 | 62.78 ± 11.10 |
| retained_blocked, bottom | B · Withheld | 54/60 | 16/60 | 15/60 | 47.22 ± 37.06 |
| retained_blocked, bottom | C · Nearby | 30/60 | 24/60 | 17/60 | 39.44 ± 10.84 |
| retained_blocked, bottom | direct_aim | — | — | — | 0/60 (0.00%) |
| retained_blocked, bottom | physics_geodesic | — | — | — | 60/60 (100.00%) |
| uniform | A · Full | 30/60 | 38/60 | 42/60 | 61.11 ± 10.18 |
| uniform | B · Withheld | 52/60 | 24/60 | 11/60 | 48.33 ± 34.92 |
| uniform | C · Nearby | 34/60 | 26/60 | 29/60 | 49.44 ± 6.74 |
| uniform | direct_aim | — | — | — | 11/60 (18.33%) |
| uniform | physics_geodesic | — | — | — | 60/60 (100.00%) |

## True physics with latent goal cost

Each entry uses the same four frozen starts, with paired initial search seeds.

| Arm | Learned rollouts (seeds 0, 1, 2) | True physics (seeds 0, 1, 2) |
|---|---|---|
| A · Full | 1/4, 2/4, 3/4 | 4/4, 4/4, 4/4 |
| B · Withheld | 4/4, 1/4, 2/4 | 4/4, 4/4, 4/4 |
| C · Nearby | 3/4, 4/4, 2/4 | 3/4, 4/4, 4/4 |
