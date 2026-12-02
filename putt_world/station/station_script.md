# Putt World station

Open `demo/index.html` on **Original Gate** and keep `station_slides.pdf` (two slides) beside it.

## 30-second opening (say aloud)

"This little model learned mini-golf from 60,000 random putts. For each one it saw a picture before, the shot, and a picture after. Nothing else: no score, no wall positions. To pick a shot it does three things. Predict: it imagines where each candidate shot would stop. Score: it rates each forecast by how much it looks like the ball in the cup. Play: only then does the simulator roll the real ball. On this board it gets around the wall from every blocked start we tried. I'll show you that, and then I'll move the wall and show you where it breaks."

## Demo, click by click

1. **Your putt.** Invite the visitor: drag back from the ball and let go. A gold ring labelled **Model's forecast** appears on release; after the stop the page says how far the forecast was from the **Actual stop**. A straight putt meets the divider.
2. If the visitor putted, press **Reset to tee** (the button that would otherwise read **Let the model continue from here** then returns to **Watch the model's shot**). Press **Watch the model's shot**. Point at the strip: **Predict** (dots are forecast stops over six rounds), **Score** (the gold ring, "Forecast · score 20"; the ball's spot now scores 54), **Play** (the ball rolls). Say: "It forecast that a straight shot bounces back off the wall, so no straight shot looks better than staying near the tee. The best score it could find was a full-power shot into the opening." After the stop: "Forecast missed by 1.3% of the course width."
3. **Watch its next shot**, twice. It sinks on shot 3. Point at the note under the board: from the tee, 2 putts is the fewest possible; this model takes 3.
   - If the visitor putted in between, the button reads **Let the model continue from here**. That is fine: it plans from wherever the ball is. The tally shows "You" and "Model" separately.
4. **Slide 1.** "37 of 37 blocked starts. With exact physics but a straight-line score, 18 to 21. With its own forecast but a straight-line score, 16. With exact physics and its learned score, 34. So the learned score is what finds the detour, and the learned forecast is good enough to replace exact physics."
5. **Flipped Gate** tab, then **Watch the model's shot**. The page says: "It aimed for where the opening used to be." Press **Watch its next shot**: the gold ring lands past the wall, the ball does not, and the page adds "It forecast the ball past the wall; the real ball did not get through." The dashed miss line crosses the wall (about 43%).
6. **Slide 2.** "Same weights. 90 of 90 blocked starts on the board it trained on, 1 of 90 on the flipped one. It aims for the old opening on 82 of 90 first shots. Our planned recipe for training one model on both openings collapsed. Applying the regularizer per layout, a change made afterwards, gives 81 of 90 on the flipped board, which those models now trained on; one of the three gets only 21 of 30."
7. Optional: **Show how the model scores positions** colours the board by the model's score (light = looks close to the cup).

## Likely questions

**What exactly did it train on?** 60,000 random shots on one course: a 64x64 picture of the resting ball, the shot (direction and power), and a picture of where it stopped. Uniform random starts and shots. No rewards, coordinates, trajectories, or good examples. 4,000 updates.

**Is the demo the same model as the paper?** It is one of the three Gate models (seed 0). All counts on the slides use all three. The page uses a stored 48x48 table of the model's picture encodings instead of running the encoder, and draws the ring at the nearest table cell.

**How good are the forecasts?** Median miss 4.5% of the course width on Gate with the right shot, 29.2% if you give it a different shot from the same picture. The cup radius is 4%, so it replans after every shot.

**Isn't 37/37 vs direct aim unfair?** Yes, direct aim fails on blocked starts by design; it is a floor. The fair comparisons are exact physics with a straight-line score (18-21/37), exact physics with the model's learned score (34/37), and the map-based planner (37/37, 2.33 strokes on average vs 2.20 for the model).

**Which part does the work, the forecast or the score?** The score. Switching from a straight-line score to the learned score takes the learned forecast from 16 to 37 and exact physics from 18-21 to 34. Switching the forecast changes the count by only a few, and the learned forecast does slightly better than exact physics under the learned score (37 vs 34).

**Does the search exploit model errors?** Not on Gate: the shots it picks are forecast about as well as random shots from the same spots (4.8% vs 4.5%), and 95% shorten the playable path. On Pocket, partly: picked shots miss by 12.7% vs 7.2% for random ones, but mostly in one of the three models.

**Why does Pocket fail?** The forecast, not the score. Same 60 starts, same score: 24/60 with the learned forecast, 60/60 with true physics. Different search seeds give 24-32.

**Why does Flipped Gate fail?** For the demo model the encoder barely registers the moved wall (its embedding moves 0.09 of the typical spread, and the old probe still reads the ball to 4.7%), and the predictor applies the old layout: 86% of layout-dependent forecasts sit closer to where the ball would stop on the original board. That clean story is for the demo model only. The other two models' encoders register the flip much more (0.26 and 0.51 of the spread), so the unfamiliar picture is part of their failure too.

**Did training on both layouts fix it?** Partly, and not the first way we tried. We wrote the plan down before training, in a note in the repo the same day; that is not an external pre-registration. The planned recipe collapsed: the model encoded only which layout it was on and lost the ball. Applying the regularizer to each layout separately (a change made after seeing that) gives 89/90 on Original and 81/90 on Flipped. Those models trained on both boards, so 81/90 is not a test on an unseen layout, and nothing here shows what happens on a third layout. One of the three models gets only 21/30 on Flipped although its forecasts are accurate; I have not found why. Those models also saw half as much Original data and forecast a bit worse there.

**Why did the planned recipe collapse?** My hypothesis: with both layouts in one batch, a latent that only says which layout it is satisfies BatchNorm's per-batch statistics and makes prediction trivial (a shot never changes the layout), and the regularizer at weight 0.09 does not pay enough to stop it. I have not tested that with any control. BatchNorm statistics stay pooled in the fix too, so BatchNorm alone is not the whole story.

**Did you try a larger SIGReg weight on the pooled batch, or per-layout BatchNorm?** No. Neither was tried, nor layout-balanced batches. Per-layout SIGReg is one change that was sufficient on three seeds; I cannot say it is necessary.

**Doesn't the fix tell the model which layout each picture is?** During training, yes: the loss splits the batch by layout label and applies the regularizer to each half. That is one bit of layout supervision in the loss. The model never gets the label at test time; it only sees the picture.

**Does the demo model play the same shot in Python?** Not from the tee. The predictor weights are the same, but the browser interpolates a stored 48x48 table of encoder outputs, and the Python run uses different search seeds; I have not separated which of the two causes the difference. In Python the demo model opens from the Original tee with a bank off the left border (162 degrees) and still sinks in three. Over 90 blocked starts, a model's flipped first shot differs from its own original-board first shot by a median of about 21 degrees, so "aims for the old opening" holds (82 of 90 head up), but "plays exactly the same shot" is only the browser example.

**Why 37 starts on slide 1 and 90 on slide 2?** Different panels. Slide 1: the tee plus 19 random starts per model, 37 of them blocked. Slide 2: the tee plus 60 shared starts per model, 30 blocked each, 90 over three models.

**How sure are the selected-shot ratios, with three seeds?** The intervals bootstrap over model-start pairs and ignore that the pairs come from only three models, so they are optimistic. Per model the Pocket ratio is 2.34, 1.36 and 1.14, so one model carries most of the pooled 1.78. The model with the smallest gap finishes fewest (8 of 20), so selection does not explain every model; the true-physics swap does. Pocket's finish count alone moves from 24 to 32 with the search seed.

**How is this different from NGC, SCALE and TRM?** Those papers repair the score on two-room navigation. Here the score works (37/37 on Gate; 60/60 on Pocket with true physics), and both failures trace to the forecast. I did not run their methods on my courses.

**Why can't it make it in one?** One shot from the tee would have to bounce off the top border and roll farther than the strongest shot can (needs 1.083, the maximum roll is 0.860). A dense search of 720,000 tee shots finds no sink. Two putts is the minimum; the demo model takes three.

**Does it learn about walls?** With a ghost wall that looks identical but lets the ball through, the embedding gap across the wall falls from 7.88 to 0.96. So what the model learns depends on what shots do, not only on the pixels.

**Did more nearby data help on Pocket?** It improved landing forecasts at withheld spots (12.04% to 9.95% miss) but did not reliably improve finishing.
