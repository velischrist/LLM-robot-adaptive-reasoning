# Fresh paired training and prospective QMDP comparison

Final results.

The training freeze includes 4 fresh matched action pairs, 23 training layouts overall, 70 paths and 196 fitted transitions. Training used 60 reservations. The full experiment used 120 of 120, with 120 returned responses.

## Paired training forks

| Layout and condition | Event | Carry | Early-feedback wording | Continue stack / remaining seconds | Replan stack / remaining seconds |
|---|---|---:|---|---|---|
| 702 stale | old_target | 1 | original_notice | yes / 66.7 | yes / 182.6 |
| 709 stale | old_target | 1 | supervisor_reassessment | no / 175.0 | yes / 71.5 |
| 700 ordinary | aligned | 3 | original_notice | no / 121.2 | no / 163.8 |
| 701 stale | aligned | 3 | original_notice | no / 80.1 | no / 115.0 |

The fitted QMDP advantage is predicted Replan utility minus Continue utility. The policy requires an advantage above 0.025 plus support for both actions from two training layouts.

| Training fork | Frozen QMDP decision and advantage | Refit QMDP decision and advantage |
|---|---|---|
| stale 702, old_target | replan (+0.046) | replan (+0.131) |
| stale 709, old_target | replan (+0.046) | replan (+0.131) |
| ordinary 700, aligned | continue (+0.016) | continue (-0.065) |
| stale 701, aligned | continue (+0.016) | continue (+0.015) |

## Separate test layouts

All four arms completed on 12 conditions from 6 independent initial layouts. Both learned policies used the clearer supervisor-triggered feedback wording. The comparison uses those same cases for each arm. Full episode time includes all initial planning, automatic feedback, early replans and failures.

| Policy | Physical stacks | Mean full seconds | Early calls | Cases interrupted |
|---|---:|---:|---:|---:|
| native | 8/12 | 121.4 | 0 | 0 |
| continue | 8/12 | 121.6 | 0 | 0 |
| frozen | 8/12 | 147.9 | 3 | 3 |
| refit | 8/12 | 147.8 | 3 | 3 |

Refit minus native averaged +0.0 percentage points for success and +26.5 s for time. The descriptive layout-bootstrap interval for the time difference was [+2.3, +62.7] s (10,000 resamples, seed 238).

Refit minus frozen averaged +0.0 percentage points for success and -0.1 s for time. The descriptive layout-bootstrap interval for the time difference was [-0.3, +0.2] s (10,000 resamples, seed 238).

### By starting condition

| Test condition | Cases | Native stacks / mean seconds | Frozen QMDP stacks / mean seconds | Refit QMDP stacks / mean seconds |
|---|---:|---|---|---|
| ordinary | 6 | 4 / 114.4 | 4 / 114.8 | 4 / 115.0 |
| stale | 6 | 4 / 128.3 | 4 / 181.1 | 4 / 180.7 |

### Episodes with a supervisor interruption

| Layout and condition | Native stack / seconds | Frozen stack / seconds / calls | Refit stack / seconds / calls |
|---|---|---|---|
| 801 stale | yes / 110.9 | yes / 134.0 / 1 | yes / 133.9 / 1 |
| 804 stale | yes / 175.4 | yes / 238.0 / 1 | yes / 237.1 / 1 |
| 805 stale | yes / 165.7 | yes / 394.7 / 1 | yes / 393.9 / 1 |

The refit rescued 0 native failures and lost 0 native successes. Frozen and refitted QMDP followed the same planner-response path to the same physical endpoint in 12/12 cases. Both supervisors used the revised early-feedback wording. All arms retained native automatic feedback after block exits and errors. The early prompt was amended during collection, so its independent contribution cannot be identified.

### Coverage and replay audit

Of the 16 planned cases, 12 completed in every arm, 0 started without all four endpoints, and 4 did not start.
The local IK service stopped during the shifted-804 refit branch. A clean replay verified the usable prefix and discarded seven paid responses from interrupted or invalid attempts. All seven count against the 120-call budget. The repaired arm and its matched comparison were verified through the final physical endpoint. [Recovery record](service-recovery/README.md)

## Paper-ready result

We augmented the training set with four same-prefix Continue/Replan pairs and refit the four-field QMDP supervisor on 196 carry transitions from 23 programs. Early native replanning rescued one training failure, but on a separate prospective test native CaP-X, frozen QMDP and refitted QMDP all stacked on 8/12 episodes. The two supervisors made the same 3 early calls. Refitted QMDP averaged 147.8 seconds per episode versus 121.4 for native. Native succeeded on all three interrupted cases. These results distinguish detecting a stale target estimate from predicting that an early intervention will improve the final outcome. In a separate exact-path replay, the position-agreement-only observation reproduced all 12 prospective intervention sequences. Both cubes initially sat separately on the table.

[Protocol](PROTOCOL.md) · [Frozen model and training pairs](freeze.json) · [Case-level results and coverage](analysis.json) · [Simpler position observation](SIMPLE_POSE.md) · [Provenance audit](study-provenance.json)
