# Related work draft (WP-F)

## Draft text

This project began as a tabular study of Dyna \cite{sutton1990dyna}, where an agent learns a lookup-table model of a mini-golf course from real shots and updates its values from imagined ones. Here the model is a neural network that reads images, and the agent plans with it instead of learning values. The planning loop is the receding-horizon control from the course's cart-pole assignment: search over actions with a learned model, play, observe, and search again. We search with the cross-entropy method \cite{rubinstein1999cem}, as PETS does with an ensemble of learned dynamics models \cite{chua2018pets}. Search against a learned model tends to favor actions the model gets wrong. We see this on Pocket, where the shots the planner selects are forecast worse than random shots.

I-JEPA predicts representations of masked image regions instead of pixels \cite{assran2023ijepa}. V-JEPA~2 extends this to video and adds an action-conditioned stage for planning toward goal images \cite{assran2025vjepa2}. DINO-WM learns dynamics on frozen DINOv2 features \cite{zhou2025dinowm}. PLDM plans with a latent dynamics model learned from reward-free data, and introduced the two-room task \cite{sobal2025pldm}. LeJEPA proposes SIGReg to make embeddings isotropic Gaussian \cite{balestriero2025lejepa}. LeWM trains the encoder and predictor jointly from pixels with a prediction loss plus SIGReg, and plans by CEM on the squared latent distance to the goal image \cite{maes2026lewm}. We reuse that recipe at small scale. Our actions are shots, and the model forecasts where the ball rests after any bounces.

Three 2026 preprints study LeWM on two-room navigation, and each finds the latent distance to the goal unreliable across a wall. You et al.\ found that it tracks path length only near the goal, and replaced it with shortest paths over a graph of latents \cite{you2026ngc}. SCALE found that LeWM's latent distances rank states poorly against true state distance, and adds a training loss that uses simulator state \cite{hu2026scale}. TRM trains a small cost head on logged trajectories to rerank a frozen LeWM's candidate plans \cite{li2026trm}. Our results point elsewhere. On Gate, scoring forecasts one shot at a time got around a divider (37 of 37 blocked starts). On Pocket, the search picked shots the model forecast badly (24 of 60 finishes, against 60 of 60 with true physics). On the unseen Flipped Gate layout, the model played the shot that worked on the old wall (1 of 87 attempts). We have not run NGC, SCALE, or TRM on our courses.

## Claims and reading depth

Depth key, from `docs/related_work_notes.md`: FULL = read in full; PART = read in part (HTML); ABSTRACT = abstract and metadata only ("check any detail in the paper before citing it"). FLAG = rests on abstract-level reading; author to confirm. PROJECT = our own result, verified against the review or report, not a literature claim.

### Paragraph 1

| Claim | Source | Depth | Flag |
|---|---|---|---|
| Project began as tabular Dyna; agent learns a lookup-table model from real shots and updates values from imagined ones | `dynaputt/README.md` (Dyna-Q "learned lookup-table model", "simulated transitions"); `sutton1990dyna` | PROJECT; Sutton 1990 ABSTRACT | FLAG (Dyna as "model from real experience, values updated from simulated experience" is notes-level summary only) |
| Here the model is a neural net on images and the agent plans rather than learning values | project | PROJECT | |
| Course assignment used receding-horizon control with a cart-pole model | task brief; existing `report.tex` line 226 says the same | PROJECT | Author to confirm. `assignment1/README.md` does not mention CEM or MPC by name; the draft does not claim the assignment used CEM. |
| CEM as optimiser | `rubinstein1999cem` (notes: "cite 1999 for CEM as an optimiser") | ABSTRACT | FLAG |
| PETS pairs an ensemble of learned dynamics models with CEM-based MPC | `chua2018pets` | ABSTRACT | FLAG |
| Search against a learned model tends to favor actions the model gets wrong (model exploitation) | review 5.2/sec. 4.3; PETS is cited only for the CEM and ensemble sentence, not for this one | PROJECT / general knowledge | Author to confirm whether to attach a citation here. |
| On Pocket, selected shots are forecast worse than random shots | review notes a pilot (selected miss 12.7% vs 4.7% matched random) | PROJECT, pilot only | FLAG: confirm against the final E1 numbers before submitting. |

### Paragraph 2

| Claim | Source | Depth | Flag |
|---|---|---|---|
| I-JEPA predicts representations of masked image blocks instead of pixels | `assran2023ijepa` | ABSTRACT | FLAG |
| V-JEPA 2 extends JEPA to video and adds an action-conditioned stage for planning toward image goals | `assran2025vjepa2` | ABSTRACT | FLAG |
| DINO-WM learns dynamics on frozen DINOv2 features and plans toward goal features | `zhou2025dinowm` | ABSTRACT | FLAG |
| PLDM plans with a latent dynamics model learned from reward-free offline data | `sobal2025pldm` | ABSTRACT | FLAG |
| PLDM introduced the two-room task | notes: "origin of TwoRoom" | ABSTRACT | FLAG |
| LeJEPA argues for isotropic Gaussian embeddings and proposes SIGReg | `balestriero2025lejepa` | ABSTRACT | FLAG |
| LeWM trains encoder and predictor jointly from pixels, loss = prediction + SIGReg | `maes2026lewm` | FULL | |
| LeWM has no stop-gradient or EMA target | `maes2026lewm` | FULL | |
| LeWM plans by CEM on squared latent distance to the goal image | `maes2026lewm` | FULL | |
| We reuse the recipe at small scale; our actions are shots and the model forecasts the resting position | project | PROJECT | |

### Paragraph 3

| Claim | Source | Depth | Flag |
|---|---|---|---|
| NGC, SCALE and TRM all study LeWM on two-room navigation and each finds latent L2 distance unreliable as a reachability proxy | notes "The research question is partly answered" | PART (each) | Moderate: the sentence generalises over three partly-read papers. Confirm. |
| NGC: distance tracks path length only near the goal; replaced by graph shortest paths over latents | `you2026ngc` (notes: Spearman .91 within 12 px, -.17 overall) | PART | Confirm wording. Numbers deliberately omitted. |
| SCALE: LeWM latent distances rank states poorly against true state distance; adds a training loss using simulator state (the notes say privileged state, training only) | `hu2026scale` (notes: Spearman .41 vs .85 for DINO-WM on Two-Room) | PART | Confirm. The draft says "rank poorly" rather than quoting the figure. |
| TRM: small cost head trained on logged trajectories reranks a frozen LeWM's candidates | `li2026trm` | PART | Confirm. |
| Gate 37 of 37 blocked starts; Slalom no longer quoted | `report.tex` line 24, 144 | PROJECT | |
| Pocket 24 of 60 learned vs 60 of 60 true physics, same score | `report.tex` line 192; review 5.1 | PROJECT | |
| Flipped Gate 1 of 87 blocked-start attempts | `report.tex` line 223 | PROJECT | FLAG: the review's revised plan (line 333) shows Original 90/90 -> Flipped 1/90 after the E3 rerun. Update this count if that run is adopted. |
| Pocket and Flipped Gate failures are forecast-side ("Our results point elsewhere") | review 5.1 | PROJECT | The Flipped Gate "plays the shot that worked on the old layout" wording comes from the review, which called its mechanism one line from E3; confirm it is evidenced. |
| We have not run NGC, SCALE or TRM on our courses | project | PROJECT | |

### Abstract-level flags summary

Every claim about I-JEPA, V-JEPA 2, DINO-WM, PLDM, LeJEPA, PETS, CEM (Rubinstein 1999) and Dyna (Sutton 1990) rests on abstract-level reading. The notes tell the author to check each detail in the paper before citing. NGC, SCALE and TRM were read in part only. No sentence states a result the notes mark as unread.
