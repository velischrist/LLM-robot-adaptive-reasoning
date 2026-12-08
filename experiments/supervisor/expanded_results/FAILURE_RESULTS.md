# Can we predict an incomplete CaP-X block before native feedback?

The frozen risk model learned from 12 training layouts and 459 pre-motion observations. The test contained 110 native blocks with at least one decision and 0 blocks without a decision. Labels are the physical stack at the next automatic feedback boundary or simulator termination under Continue. A program can intentionally do only part of the task.

| Held-out native block | Alarm before exit | No alarm |
|---|---:|---:|
| Stack incomplete | 0 | 90 |
| Stack complete | 0 | 20 |

Alarm precision was undefined and recall was 0.000 at the prespecified 0.80 threshold. Median lead for a true alarm was unavailable simulator steps. Mean within-block Brier score was 0.204 versus 0.225 for a constant trained on the same layouts (lower is better). Ranking blocks by maximum predicted risk gave AUROC 0.761.

Native later finished the stack in episodes containing 25 of the 90 incomplete blocks. 0 true alarms occurred in such episodes. These are counts of blocks. A true early warning in a recoverable episode may still save time, but the early feedback call must earn its cost.

The risk policy's full sequence of actions matched an executed trajectory in 32 cases, with 19 stacks versus 19 for native on that subset. 0 evaluated cases have no matching complete path. Exact path reuse establishes an endpoint only. The [timed study](RESULTS.md) reports paired times on layouts where both risk episodes ran.

See the [prospective design](FAILURE_PREDICTION.md), [frozen model](risk-freeze.json), and [block-level results](failure-analysis.json).

## Training-calibrated threshold

The prespecified 0.80 threshold gave no training alarms. A leave-one-training-layout-out comparison selected 0.725. It flagged 3/61 incomplete blocks and 0/17 stacked blocks in training folds. On test it flagged 0/90 incomplete blocks and 0/20 stacked blocks. Its precision was undefined and its recall was 0.000. 32 complete test trajectories matched this policy. 0 cases lacked an observed complete path.

See the [training-only threshold selection](FAILURE_THRESHOLD.md) and [calibrated test data](calibrated-failure-analysis.json).
