# Putt World coverage and generalization study

**Main question:** Does the model learn shot dynamics it can use at ball positions missing from training, and can examples from nearby wall interactions help? The earlier Pocket study varied how many random transitions the model saw. This study varies where those transitions come from.

## Evidence from the current generator

The Pocket audit regenerated the exact 60,000-shot pools for seeds 0, 1, and 2. Starts are uniform by accessible area. Actions are uniform over the unit disc, so stronger shots are more common than weaker shots. Outcomes follow the simulator, which makes the distribution of final positions different from the distribution of starts. Sunk outcomes are placed at the center of the cup.

| Check across three pools | Count |
|---|---:|
| Geometrically valid starts and endpoints | 180,000 of 180,000 each |
| Starts within the cup's capture radius | 1,186 of 180,000 (0.66%) |
| Sunk endpoints | 4,673 of 180,000 (2.60%) |
| Endpoints changed by removing interior walls | 53,910 of 180,000 (29.95%) |
| Entries through the mouth from outside the pocket | 3,247 of 154,318 (2.10%) |
| Entries that started in the lane just beyond the mouth | 2,063 of 3,247 (63.5%) |

The wall measure replays the same position and action with the interior walls removed and counts endpoint changes greater than `1e-6`. Arena border collisions still apply. For the mouth measure, the ball starts outside the pocket interior and its recorded path crosses left through the plane at `x = .918` with `.328 < y < .672`. Entry counts describe single shots. They do not count the useful intermediate moves on a multi-shot route.

The current training generator rejects positions that overlap a solid after accounting for ball radius. It samples minibatches uniformly from accepted transitions. It applies no data augmentation or outcome rebalancing. A small number of shots start inside the cup because geometric validity and episode termination are separate. In the proposed sweep, exclude starts within the capture circle in every arm and keep shots that legitimately sink. Report the number removed. This is a common input rule, separate from the coverage intervention.

The [coverage figure](../results/pocket_coverage.png) compares starts and nonterminal stops on the same scale. Regenerate it with `python coverage_audit.py` from `putt_world`.

## Main study: withhold the approaches to Pocket

Use two mirrored patches near Pocket's open end, outside the horizontal walls:

- Top: `x ∈ [.78, .952], y ∈ [.17, .25]`.
- Bottom: `x ∈ [.78, .952], y ∈ [.75, .83]`.

A geometry-only pilot found that about 3.7% of valid starts are in these two patches and their direct path to the cup is blocked. The tee and the cup are outside the withheld area. In the restricted arms, exclude any transition whose start **or** final center is within .076 course units of either patch. The rendered ball has a soft edge out to .0378125 units, so this guard also separates the visible ball footprints. Verify the guard against rendered pixels and verify that the test starts are valid. Training uses resting images at the two ends of a shot. The path between them may cross a patch.

| Arm | Training support and sampling | Comparison it enables |
|---|---|---|
| A. Full support | Uniform positions and actions after the common validity and cup-start rules | Reference with local examples available |
| B. Withheld support | Same sampler, with the start and endpoint guard around both patches | A vs. B measures the effect of withholding local examples at fixed data size |
| C. Withheld plus nearby examples | Same guard as B. Keep 16,000 B rows and replace 4,000 with eligible shots from a ring just outside the guard, balanced across the two patches | B vs. C tests whether nearby examples help inside the missing regions |

Generate one shared 200,000-shot candidate pool per training seed. Pair A and B by retaining admissible rows and using a fixed replacement order. Pair B and C by retaining the same 16,000 rows in the same slots. Reserve shared transitions near the cup and match eight angle bins and four equal-mass power bins in the B-to-C replacements. A 120,000-shot pilot supplied enough candidates in total but could not fill all matched bins. Log the realized mix, wall influence, sink proportions, and replacement counts. Check quotas before committing to arm C. Keep outcome or geometry labels used for auditing and selection out of the model inputs.

The finalized nearby ring spans distances above `.076` through `.16` from the nearest patch. A development-only quota check narrowed the cup reserve from `.16` to `.12` before training or predictive evaluation. Protected rows include all sinks and transitions with either endpoint within that reserve. The [frozen design manifest](../results/pocket_coverage_training_design.csv) records replacement counts, bin quotas, pool exclusions, and source hashes for each arm and seed.

Hold the unique-shot budget at 20,000, with 4,000 updates, batch size 256, the existing architecture, and three matched initialization seeds. Use fresh controls because the original sweep allowed cup starts and used different pools. A and B are the minimum study. Arm C adds the data selection question and requires the preflight checks to pass. Nine fits are roughly 40–60 minutes of M4 training plus evaluation, based on the previous sweep.

### Evaluation frozen before training

1. **Primary measure:** median one-shot landing miss on a balanced panel of new shots starting inside the two patches. Report each patch and paired differences per seed. Fit a separate position probe per model on the same visible calibration positions. Also decode the *true* final image to measure the probe and representation on their own.
2. **Secondary measure:** sinking within ten shots from 60 shared starts per patch, plus matched blocked starts in visible regions and a separate uniform panel. Report the wall-affected subset and large prediction misses. The planning test starts in the withheld region and may leave it.
3. **Diagnostic references:** direct aim, true physics with the same learned goal cost on a predeclared subset, and true physics with path-length cost as a privileged reference. Use the same search settings and paired seeds for each stochastic planner.
4. **Decision rule:** check split integrity, the actual sampling mix, and at least 90% privileged-reference success on each patch before training. A small physics-only pilot sank all ten reference episodes per patch. Report the paired seed effects and uncertainty. If directions differ between seeds or between an independent check and the main panel, call the effect inconclusive. A smaller prediction error and a higher sink rate are separate findings.

Freeze masks, sample IDs, and search seeds before seeing model results. Keep a development panel distinct from the final evaluation. Preserve the raw per-shot measurements and per-episode outcomes, and state that the training seed is the replication unit.

## Separate questions about transfer

| Priority | What is unseen? | What the result can support |
|---|---|---|
| Main | Ball positions in the two Pocket patches | Generalization to withheld positions on a familiar course |
| Optional, no retraining | A reflected Gate divider with the opening on the other side | Behavior of frozen Gate models on one new arrangement within the same family |
| Later | Entire families of layouts, such as U-shaped pockets versus staggered dividers | Transfer across layout families when one shared model trains on other families |
| Separate diagnostic | A bounce rule change with the same course image | Sensitivity to changed physics with no visual cue for which rule is active |

For the frozen Gate test, render both current observations and goal images on the target course. The current loader binds its renderer to the checkpoint's course, so changing the course used by the game simulator alone gives the wrong test. Use shared starts valid on both courses, avoid fitting on target transitions, and keep any target-trained planning result labeled separately. For the later multi-layout study, reserve whole families and all derivatives of each parent in one split. Train shared weights and evaluate multiple independent layouts per family.

## Sol work packets

| Owner | Inputs | Deliverable and completion check |
|---|---|---|
| Data and split | Geometry and the audited generator | Coverage figure, fixed candidate manifests and masks, validity and pixel overlap checks, realized mix by stratum |
| Training | Frozen split manifests and the existing training loop | Opt-in runner, checkpoint metadata and resume handling. Match architecture, steps, batch size, and seed pairing. Own GPU execution with one scheduler |
| Evaluation | Frozen case manifests, checkpoint interface, existing simulator and planners | Paired prediction, planning, and reference results. Validate matching cases, support exclusions, and independence of probe calibration |
| Transfer audit | Existing Gate checkpoints, mirrored geometry | Optional source-versus-target harness and a renderer parity check. No target-data training in this experiment |
| Paper and review | Checked results and artifacts from the prior roles | A compact results figure, limitations, and independent trace of headline claims to the raw data. Review once numbers are frozen |

The [case manifest](../results/pocket_holdout_cases.csv), [prediction shots](../results/pocket_holdout_shots.csv), [probe calibration points](../results/pocket_holdout_calibration.csv), and [reference results](../results/pocket_holdout_references.csv) were frozen before training. The reference planner sank all 120 core cases and direct aim sank one. All nine models were then trained on Metal and evaluated on the frozen panels. The [Pocket results](../results/pocket_holdout_summary.md) report the paired effects and the four-start diagnostic. The [Gate reflection results](../results/gate_reflection.csv) retain the paired starts and outcomes from both layouts. The README lists the full sequence of reproduction commands.
