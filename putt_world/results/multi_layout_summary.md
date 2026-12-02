# E4: two-layout training (WP-X)

## Plan (written 2026-12-02, before any model was trained)

Question: does training one model on both gap positions (Original Gate, opening at the top;
Flipped Gate, opening at the bottom) remove the layout dependence seen in `gate_transfer.py`?

- **Training.** Seeds 0, 1, 2. Per seed: 30,000 random shots on Original Gate
  (`model.make_dataset(gate, 30000, seed)`) and 30,000 on Flipped Gate
  (`model.make_dataset(REFLECTED, 30000, 1000 + seed)`), 60,000 total, pooled. One encoder and one
  predictor; each sampled transition is rendered on its own layout's background. Everything else
  copied from `model.train`: latent 32, 4,000 updates, batch 256 sampled uniformly from the pool,
  AdamW lr 1e-3, weight decay 1e-5, cosine schedule, SIGReg weight 0.09 (1,024 projections, 17
  knots), `torch.manual_seed(seed)`. Device MPS.
- **Planning cases.** The 61 cases of `gate_transfer.cases()` (tee + 60 uniform starts, rng
  765321), as-is on Original and reflected (`gate_transfer.reflect`) on Flipped; blocked flag by
  the 128-point line rule on the Original layout (unchanged by reflection). Tee included.
- **Planner and budget.** Identical to `gate_transfer.py`: `choose_learned` (latent distance to the
  encoded cup, horizon 1, CEM 300 samples x 6 iterations, 30 elites), action signs (1, -1) on
  Flipped, search generator reseeded with `765322 + case_id`, 10 shots per episode, CPU inference,
  frozen BatchNorm (eval mode). The model's renderer is set to the layout being played.
- **Metric 1 (finishes).** Per seed and layout: blocked-start finishes (of 30) and all finishes
  (of 61). Compared with the single-layout Gate models in `results/gate_reflection.csv`
  (Original 30/30 and 61/61 per seed; Flipped blocked 0, 1, 0 and all 29, 9, 4).
- **Metric 2 (forecast miss).** E3 protocol (a): 2,048 starts free on both layouts x 2 random
  actions (rng 765501), each played on both layouts. Layout-sensitive = true stops on the two
  layouts differ by more than 0.05. Per model and layout, a linear probe is fit on 4,000 encodings
  of that layout (rng 765502); forecast = probe(predictor(encoder(start image), action)); miss =
  Euclidean distance to the true stop (unit square). Reported: median miss, all shots and
  layout-sensitive shots; share of layout-sensitive forecasts closer to the *other* layout's stop.
  The same metric is computed for the three single-layout Gate checkpoints as the reference.
- **Procedure.** Seed 0 is trained and evaluated end to end first; seeds 1 and 2 follow
  unchanged. No settings are tuned after seeing results.

How outcomes change the paper (Section 4.4, one paragraph and one table row):

- **Both layouts solved** (each seed at least 28/30 blocked on both layouts, and layout-sensitive
  median miss on Flipped within 1.5x of Original): "layout dependence is a coverage problem; one
  model can condition on the visible wall."
- **Flipped improves but stays well short, or results split across seeds:** report per seed; the
  claim becomes "two-layout data helps but does not make the small encoder reliably read the
  wall"; E4 is a partial result.
- **Flipped not solved (blocked finishes near the single-layout 0-1/30), or Original collapses:**
  "the small encoder does not carry the wall position to the predictor", which strengthens E3.

Known mismatch: the two-layout models see 30,000 Original shots, half of the single-layout
models' 60,000, with the same number of updates. The Original-layout comparison is therefore not
perfectly matched; a drop on Original may come from less Original data rather than from mixing.

## Amendment (post hoc, recorded after seed 0 of the planned recipe and before any variant run)

Seed 0 of the planned recipe ("pooled") collapsed during training: prediction loss fell to
0.0002 while SIGReg rose to about 60, against 0.45 and 18 for the single-layout Gate model. Its
latent separates the two layouts by 6.56 (mean distance for the same ball position) against a
within-layout spread of 0.013, and a linear probe recovers the ball position only to a median
0.34. The encoder learned the layout and dropped the ball. With mixed batches, the layout is
the cheapest feature that satisfies BatchNorm's unit variance, and predicting it is trivial
(a shot never changes the layout). A control run of the same loop with both halves drawn from
Original Gate tracked the original training curve (step 1000: predict 0.54, SIGReg 26.7), so this is
not a code error. Seeds 1 and 2 of the pooled recipe are still run and reported as planned.

One variant ("per_layout") changes a single thing: SIGReg is computed separately on each
layout's latents in the batch and the two values are **summed** (each sub-batch holds about half
the samples, so the sum keeps the regularizer's scale comparable to one pooled call on a
single-layout batch). This makes the "layout only" latent expensive, because each layout's
latents must themselves be spread like a standard normal. Data, seeds, updates, batch, lr,
weight 0.09, evaluation, and outcome rules are unchanged. It is reported as a post-hoc
variant, not as the planned result.

## Results

Script: `multi_layout.py` (`train SEED [pooled|per_layout]`, `evaluate`). Checkpoints:
`checkpoints/multi_layout/{pooled,per_layout}_seed{0,1,2}.pt`. Raw: `results/multi_layout.csv`
(`row_type=model` rows hold the per-model summary below; `row_type=episode` rows hold every
episode, same fields as `gate_reflection.csv`). Single-layout finishes are copied from
`gate_reflection.csv`; their forecast numbers are recomputed here with the same protocol
(they agree with the review's pilot: Flipped all-shot miss 6.2, 15.7, 29.9% vs 6.5, 16.2, 29.2%).

Miss values are medians in % of the course width. "Other" is the share of layout-sensitive
forecasts closer to the other layout's true stop (434 of 4,096 shots are layout-sensitive).
"Probe fit" is the probe's in-sample error on ball position (low means the latent carries the ball).

| Model | Seed | Layout | Blocked | All | Strokes (sunk) | Probe fit | Miss all | Miss sensitive | Other |
|---|---|---|---|---|---|---|---|---|---|
| Single-layout Gate | 0 | Original | 30/30 | 61/61 | 2.13 | 1.5 | 4.5 | 5.9 | 3% |
| | 1 | Original | 30/30 | 61/61 | 2.05 | 1.6 | 4.6 | 5.8 | 4% |
| | 2 | Original | 30/30 | 61/61 | 2.00 | 1.6 | 4.0 | 5.2 | 5% |
| | 0 | Flipped | 0/30 | 29/61 | 1.38 | 1.4 | 6.2 | 37.9 | 93% |
| | 1 | Flipped | 1/30 | 9/61 | 5.89 | 2.0 | 15.7 | 44.1 | 97% |
| | 2 | Flipped | 0/30 | 4/61 | 2.75 | 1.9 | 29.9 | 47.0 | 64% |
| Two-layout, pooled SIGReg (planned) | 0 | Original | 0/30 | 9/61 | 4.44 | 34.4 | 37.3 | 38.9 | 46% |
| | 1 | Original | 0/30 | 6/61 | 6.83 | 33.9 | 37.1 | 38.4 | 44% |
| | 2 | Original | 3/30 | 14/61 | 5.85 | 30.5 | 36.1 | 37.2 | 52% |
| | 0 | Flipped | 11/30 | 21/61 | 5.05 | 34.0 | 36.8 | 39.6 | 54% |
| | 1 | Flipped | 0/30 | 1/61 | 3.00 | 33.4 | 37.3 | 39.8 | 61% |
| | 2 | Flipped | 0/30 | 12/61 | 5.75 | 30.2 | 35.0 | 37.8 | 54% |
| Two-layout, per-layout SIGReg (post hoc) | 0 | Original | 30/30 | 61/61 | 2.40 | 2.0 | 7.1 | 8.0 | 9% |
| | 1 | Original | 30/30 | 61/61 | 3.09 | 2.4 | 8.7 | 10.0 | 13% |
| | 2 | Original | 29/30 | 60/61 | 3.00 | 2.0 | 7.7 | 8.6 | 11% |
| | 0 | Flipped | 30/30 | 61/61 | 2.72 | 1.9 | 6.9 | 7.2 | 10% |
| | 1 | Flipped | 30/30 | 61/61 | 2.83 | 2.4 | 8.1 | 12.5 | 16% |
| | 2 | Flipped | 21/30 | 52/61 | 2.88 | 2.0 | 7.1 | 8.4 | 11% |

Totals, blocked starts (Original / Flipped): single-layout 90/90 / 1/90; pooled 3/90 / 11/90;
per-layout 89/90 / 81/90. All starts: single-layout 183/183 / 42/183; pooled 29/183 / 34/183;
per-layout 182/183 / 174/183.

### Reading against the planned rules

- **Planned recipe (pooled): neither layout is solved, on all three seeds.** This is not the
  failure the rules anticipated. The encoder does carry the wall position. It carries *only* the wall
  position: the probe cannot find the ball (30-34% fit error), forecasts are at chance with
  respect to layout (44-61% "other"), and the model also loses Original Gate. A few finishes come
  from search noise around a nearly constant cost. With mixed batches, encoding the layout alone
  satisfies BatchNorm and makes prediction trivial, and SIGReg at weight 0.09 does not pay enough
  to stop it. Statement for the paper: "Naively mixing the two layouts makes the encoder collapse
  to the one feature that differs between them, the wall, and drop the ball."
- **Post-hoc variant (per-layout SIGReg): the forecast becomes layout-aware on every seed,
  and finishing is solved on two of three seeds.** Layout-sensitive miss on Flipped is within
  1.5x of Original for all seeds (7.2 vs 8.0, 12.5 vs 10.0, 8.4 vs 8.6), and the old-layout
  signature is gone (10-16% of forecasts closer to the other layout, against 64-97% for the
  single-layout models on Flipped). Seeds 0 and 1 finish 30/30 blocked on both layouts. Seed 2
  finishes 29/30 on Original but only 21/30 on Flipped, below the 28/30 bar, despite a Flipped
  forecast as accurate as its Original one. Under the stated rules this is the middle branch
  ("improves but split across seeds"), close to the "coverage problem" branch. Suggested
  wording: "Trained on both gap positions, with SIGReg applied per layout, one model reads the
  wall from the image: its forecasts on Flipped are as accurate as on Original, and two of three
  models finish every blocked start on both layouts (81/90 on Flipped against 1/90 for the
  single-layout models). Layout dependence is largely a coverage problem, but mixing layouts
  naively collapses the encoder, so the regularizer has to see each layout separately."
- **Unmatched data.** Two-layout models see 30,000 Original shots, half of what the
  single-layout models saw, with the same 4,000 updates. Their Original forecasts are worse
  (7.1-8.7% vs 4.0-4.6% all-shot miss) and take more strokes (2.4-3.1 vs 2.0-2.1). That cost may
  come from less Original data, from sharing capacity across two layouts, or both; this run
  cannot separate them.
- **Caveat.** The per-layout variant was chosen after seeing the pooled collapse. It changes one
  line, and its evaluation follows the planned protocol unchanged, but it was not
  planned. Seed 2's Flipped shortfall was not investigated further.

Runtime: about 4.8 min per model on MPS (6 models, about 29 min), evaluation of all six models
plus the three single-layout forecast references about 2.3 min on CPU (3 threads).
