# Putt World

A small LeWorldModel for continuous mini-golf. A JEPA world model learns the game from
pixels of random shots, with no rewards, rules, or wall positions, then plans shots by
searching in its latent space. This is the COMP 765 course project. The earlier tabular
Dyna project is in [`../dynaputt/`](../dynaputt/).

The model's latent distance changes sharply across the walls on Gate and Slalom.
On Gate, the wall gap is 7.88 with normal physics and 0.96 with a visually identical
ghost wall. The variant with zero restitution at all walls gives an intermediate 3.82.

- Report: [`report/report.pdf`](report/report.pdf)
- Results: [`results/summary.md`](results/summary.md)
- Station materials: [`station/`](station/)

## Play the demo

Open [`demo/index.html`](demo/index.html) in a current browser. It runs offline.
On **Original Gate**, drag back from the ball and release, or choose **Watch one
model shot**. Gate can be finished from the tee in two putts. For model shots,
the labelled gold ring marks the model's predicted stop and the white ball shows
the actual stop. **Show the model’s goal map** colours positions by their learned score.

Choose **Flipped Gate** to move the opening to the bottom. The original Gate
checkpoint never trained on that layout. The demo uses the same predictor and
cached embeddings of the reflected board and cup, encoded with the frozen Gate
encoder. Additional courses use their own separately trained models.

The report evaluates the full Python encoder and predictor. The browser interpolates
cached image embeddings and draws the closest matching landing location. Physics
executes the chosen shot after search.

## Reproduce

```bash
uv venv --python 3.13 .venv
```

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

Then run these from this folder, in order. Training takes about an hour on an Apple M4,
and the ablations about another hour.

```bash
.venv/bin/python train_models.py
```

```bash
for seed in 0 1 2; do .venv/bin/python evaluate.py $seed; done
```

```bash
.venv/bin/python evaluate.py finish
```

```bash
.venv/bin/python evaluate.py geometry
```

```bash
.venv/bin/python run_ablations.py ghost
```

```bash
.venv/bin/python run_ablations.py
```

```bash
.venv/bin/python factorial.py
```

```bash
.venv/bin/python factorial.py paired-pocket
```

Run `.venv/bin/python action_swap.py` to reproduce the same-start action swap
and ignored-wall controls for the frozen Gate, Slalom, and Pocket models.
The per-model medians are in [`results/action_swap.csv`](results/action_swap.csv).

Run `.venv/bin/python stroke_efficiency.py` to tabulate stroke counts on the
shared starts and compare simulator and learned searches over the same 256-shot
action grid. The outputs are [the stroke counts](results/stroke_efficiency.csv)
and [the tee routes with predicted and actual stops](results/tee_routes.csv).

Run the Pocket training data sweep with:

```bash
.venv/bin/python pocket_data.py --device mps
```

This trains separate Pocket models at 5,000, 20,000, and 60,000 distinct shots
for each of three seeds. It holds the update count, batch size, architecture, and
optimizer fixed. For each seed, the smaller datasets are prefixes of the same
60,000-shot pool. The original Pocket checkpoints are stored separately.
The script resumes from completed sweep checkpoints. It scores the same 60
random starts plus the tee for every model and two reference planners. It also
measures landing error on 6,000 separate random shots and rechecks planning on
another 60 starts with new search seeds. See
`results/pocket_data_episodes.csv`, `results/pocket_data_models.csv`, and
`results/pocket_data_reference.csv` for the primary results and
`results/pocket_data_recheck.csv` for the recheck. Use `--evaluate-only` to
score existing sweep checkpoints. CPU training is available with `--device cpu`.

```bash
.venv/bin/python analyze.py
```

### Withheld positions and layout transfer

The [coverage protocol](docs/coverage_and_generalization_plan.md) explains the split.
From this directory, regenerate the coverage plot and freeze the evaluation before
training. The preflight verifies existing frozen files when they are present.

```bash
.venv/bin/python coverage_audit.py
.venv/bin/python pocket_coverage_eval.py --preflight
.venv/bin/python -u train_pocket_coverage.py --device mps
.venv/bin/python pocket_coverage_eval.py --evaluate
.venv/bin/python pocket_coverage_eval.py --diagnostic
.venv/bin/python summarize_pocket_holdout.py
.venv/bin/python gate_transfer.py
```

The training runner resumes from matching checkpoints. For each seed,
`pocket_coverage_data.py` deterministically reconstructs the training arrays
and source IDs. The selection hashes and per-arm mix are recorded in
`results/pocket_coverage_training_design.csv`. The holdout evaluator stores the
frozen inputs, references, and row-level measurements in
`results/pocket_holdout_*.csv`. The Gate reflection check uses existing Gate
weights and writes `results/gate_reflection.csv`.

The [holdout results](results/pocket_holdout_summary.md) give per-seed paired
effects, visible controls, and the true-physics diagnostic. The report includes
the [start and stop densities](results/pocket_coverage.png) and the holdout figure.

### Report and tests

Build the report with `tectonic report.tex` in `report/`. Run the tests with:

```bash
PYTHONPATH=. .venv/bin/python -m pytest tests
```

Checkpoints are not stored in git. `export_demo.py` rebuilds `demo/model_data.js` from
them. From this directory, Node can check browser physics, predictor parity, and
agent behavior on the bundled data:

```bash
node demo/parity_test.mjs
node demo/predictor_test.mjs
node demo/world_model_check.mjs
node demo/agent_test.mjs
```

`world_model_check.mjs` compares one-shot landing error with a stationary-ball
baseline on seeded random shots. It also compares the exported latent planner
with direct aim on the same blocked Gate starts and ten-shot budget.

The seeded browser check gives a 3.1% median landing miss on Gate, compared with
23.2% for the stationary-ball baseline (256 shots, errors relative to course
width). The planner sinks 12/12 blocked Gate starts within ten shots, versus 0/12
for direct aim. This uses the exported model from seed 0 and fixed test starts.

## Files

| File | Purpose |
|---|---|
| `golf.py` | Physics, courses, ground-truth path lengths |
| `model.py` | Encoder, predictor, SIGReg, training |
| `plan.py` | CEM, baselines, graph planners, episode loop |
| `evaluate.py` | Planner evaluation, latent geometry, wall gap |
| `run_ablations.py` | Shot power, SIGReg weight, dataset size, ghost and dead walls |
| `factorial.py` | Dynamics and cost swapped, matched Pocket recheck, prediction error, wall involvement |
| `pocket_data.py` | Pocket training data sweep with shared planning and landing prediction cases |
| `pocket_coverage_data.py`, `train_pocket_coverage.py` | Paired Pocket training sets and checkpoints |
| `pocket_coverage_eval.py`, `summarize_pocket_holdout.py` | Frozen coverage cases, paired evaluation, and result figure |
| `gate_transfer.py` | Frozen Gate checkpoints tested on original and reflected layouts |
| `analyze.py` | Summary tables and figures |
| `docs/related_work_notes.md` | Verified notes on related work |
