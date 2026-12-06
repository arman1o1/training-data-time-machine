# Training data time machine benchmark

CPU run with PyTorch 2.12.0+cpu, base seed 719, and adapter seeds 11, 23, 47.
Each matched branch used 120 adapter steps. The short retrain used 12 further steps per group and the same number for its unchanged control.

| Outcome | Count |
|---|---:|
| Baseline chose the designated original answer | 18/18 |
| Removing the designated support family flipped the answer | 18/18 |
| Removing one article from that family flipped the answer | 0/72 |

Removal rates condition on the baseline getting the case right. An answer flip means the alternative outranked the original within the two candidates.

| Attribution method | Top-ranked family flipped the answer | Pairwise ranking agreement |
|---|---:|---:|
| Lexical overlap | 18/18 | 64.8% |
| Checkpoint gradients | 18/18 | 91.7% |
| Short warm-start retrain | 18/18 | 91.7% |

Top-rank accuracy uses baseline-correct cases with at least one flipping candidate family. Pairwise agreement compares predicted and observed drop in answer log-odds across families for all baseline-correct cases. Predicted ties count as half agreement. Observed ties are excluded.

## Group effect and individual effects

The table compares the observed group effect with the sum of that group's individual removal effects in natural-log odds. A positive difference means the whole-family removal did more than the sum of the one-at-a-time removals in that case.

| Case | Seed | Group drop | Sum of individual drops | Difference |
|---|---:|---:|---:|---:|
| morrow-ferry | 11 | +10.832 | +1.148 | +9.684 |
| fenwick-beacon | 11 | +19.389 | +1.196 | +18.193 |
| hollow-orchard | 11 | +17.365 | +1.173 | +16.192 |
| ridge-clock | 11 | +10.975 | +1.156 | +9.819 |
| redvale-archive | 11 | +14.119 | +1.157 | +12.962 |
| aster-museum | 11 | +16.299 | +1.166 | +15.133 |
| morrow-ferry | 23 | +17.077 | +1.154 | +15.923 |
| fenwick-beacon | 23 | +9.571 | +1.177 | +8.394 |
| hollow-orchard | 23 | +11.134 | +1.161 | +9.973 |
| ridge-clock | 23 | +11.595 | +1.205 | +10.390 |
| redvale-archive | 23 | +20.551 | +1.154 | +19.397 |
| aster-museum | 23 | +12.004 | +1.170 | +10.834 |
| morrow-ferry | 47 | +11.909 | +1.196 | +10.714 |
| fenwick-beacon | 47 | +13.470 | +1.097 | +12.374 |
| hollow-orchard | 47 | +20.036 | +1.192 | +18.844 |
| ridge-clock | 47 | +18.475 | +1.185 | +17.290 |
| redvale-archive | 47 | +20.740 | +1.135 | +19.605 |
| aster-museum | 47 | +7.741 | +1.166 | +6.575 |

One-article and whole-family exclusions have different doses. Even additive margin changes can produce a group-level flip if they cross zero together.

## Independent inventory and related probes

Removing the supply inventories flipped 0/18 baseline-correct primary answers. The median absolute margin shift was 0.007 log-odds.

| Probe | Baseline chose original | Support-family flip |
|---|---:|---:|
| Practiced consequence | 18/18 | 18/18 |
| Held-out paraphrase | 8/18 | 4/8 |

The benchmark uses six synthetic questions with controlled conflicts, a tiny frozen language-model backbone, and forced-choice candidate probabilities. It measures dependence under the specific neutral replacement protocol. Adapter seeds vary initialization over the same full-batch corpus.

[Machine-readable run](run.json)
