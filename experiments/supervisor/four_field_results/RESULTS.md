# Four observations for a learned CaP-X supervisor

A two-mode QMDP supervisor chose to interrupt four of 52 archived test cases. Its exact recorded action paths produced 34 physical stacks in 123.4 seconds per episode, compared with 33 in 124.7 seconds for native CaP-X. FIB made the same decisions. One rescue accounts for the success difference. The paired time estimate relative to native is −1.3 seconds, with a descriptive 95% layout-bootstrap interval of [−12.6, +13.0] seconds. These results support testing a selective learned supervisor on new programs. They do not establish a general speed advantage.

## What was trained

We used 55 paths and 147 eligible carry transitions from 13 independently generated training programs, with 118 Continue and 29 Replan transitions. Both representations use the same programs, native feedback mechanism, exact fork convention and physical stack label. They also share the same first versus later carry indicator. Evaluation uses six validation cases from three separate programs and 52 previously examined test cases from 26 other programs. The ordinary and shifted conditions on a layout share the initial Python. No live planner calls were made.

| Policy input | What the four-field observer can see at decision time |
|---|---|
| Next action | Move, open gripper, close gripper, or observe. All 147 eligible training decisions precede a lateral movement after a returned close. Pose queries run to completion without an intervention. |
| Previous action | Actual last tool and whether it returned. At training carries, 90 followed a perception call, 42 a gripper close, and 15 a move. This distinguishes a fresh read from the last physical motion. |
| Red cube state | A camera and gripper estimate. The camera supported “on table” 14 times and “likely held” 23 times. It was ambiguous 110 times. There were zero “likely stacked” training carries. A returned close alone does not establish a grasp. |
| Agreement with program | Compare the relevant cube's latest successful program pose read with its current RGB-D estimate. For a carry, also compare the projected red placement with the old and current green target. Of the 147 training states, 98 were aligned with an unchanged target, 28 missed an unchanged target, 11 aimed at the old target, two had another mismatch after movement, and eight were unknown. |

Fitted Q uses ridge regression and eight fitted Bellman updates. Its four-field representation shares coefficients across categories and includes the filtered mode belief. QMDP and FIB use the same two-mode transition, duration and factorized categorical observation model. QMDP assumes the next mode will be observed. FIB backs up over possible next observations. For all methods, the primary support filter permits a replan only when both actions have examples from at least two distinct training layouts for the phase and observation. Six of 26 distinct observed four-field/phase combinations met this criterion. These are learned action values plus a support check, without a rule instructing the robot to replan at a stale target. The richer representation also changes how parameters are shared, so a separate ablation would be needed to isolate individual features.

## Test results after validation selection

| Policy | Matched cases | Stacks on matches | Mean matched time (s) | Cases with an early replan / 52 | Total early calls |
|---|---:|---:|---:|---:|---:|
| Native CaP-X | 52 | 33 | 124.7 | 0 | 0 |
| Current observations, fitted Q / QMDP / FIB | 52 | 33 | 130.2 | 0 | 0 |
| Four fields, fitted Q | 46 | 30 | 120.0 | 10 | ≥10 |
| Four fields, QMDP | 52 | 34 | 123.4 | 4 | 4 |
| Four fields, FIB | 52 | 34 | 123.4 | 4 | 4 |

Counts include discretionary interventions. Every arm retains automatic native feedback at errors and block exits. Monitoring incurs elapsed time even on Continue. On the same 46 fitted-Q cases, the selected current-observation policy achieved 29 stacks in 127.8 s with zero calls. Four-field fitted Q achieved 30 in 120.0 s with four recorded calls there. Its six other cases all reach an early interruption whose complete action path is absent, leaving 30–36 possible successes over 52. Its full-cohort mean time and exact call count are unidentified.

The original 12-case, expanded 32-case and last eight-case test sets gave four-field QMDP and FIB respectively 8/12 (140.2 s, one call), 20/32 (125.4 s, three calls), and 6/8 (90.1 s, zero calls). Native achieved 8/12, 19/32 and 6/8. The result pools archival studies with different realized planner and host timings. Monitored Continue averaged 130.2 s over all cases, including a previously documented host delay in the original cohort. The learned policy saved 6.8 s per case against this control (layout-bootstrap interval [−14.6, −0.7] s for policy minus control). Recorded timings include original inference and execution. The overhead of running the new encoder and policy online has not been measured in these episodes.

## Did the observations help at the same reward?

The prespecified primary comparison used the original reward, stack success minus 0.1 times elapsed seconds divided by 138.29, and a zero replan margin. The table compares physical outcomes and time **on the intersection of exact action paths** for each old/new pair. First-call incidence can be determined on all 52 native paths even when the subsequent recovery branch is missing.

| Method | Cases interrupted, current → four | Jointly matched cases | Stacks, current → four | Mean full seconds, current → four | Early calls on jointly matched cases, current → four |
|---|---:|---:|---:|---:|---:|
| Fitted Q | 27 → 10 | 34 | 25 → 25 | 112.8 → 102.4 | 15 → 1 |
| QMDP | 27 → 24 | 25 | 23 → 23 | 74.5 → 67.4 | 4 → 1 |
| FIB | 30 → 24 | 28 | 25 → 26 | 73.0 → 75.0 | 9 → 4 |

With the four fields alone and a zero margin, QMDP and FIB still interrupt 24 cases. Requiring a predicted improvement greater than 0.025 reward units reduces that number to four. As a secondary check, applying **the identical 0.025 margin and original reward to both observation models** results in 26 → 4 interrupted cases for QMDP and 24 → 4 for FIB. For QMDP, the 39 jointly matched cases yield 28 → 28 stacks and 117.4 → 107.5 s. For FIB, the 41 jointly matched cases yield 28 → 29 stacks and 121.8 → 109.4 s. The stricter support check on the higher-dimensional observation contributes to selectivity.

Validation compared the original time cost, binary success only, a larger additive time cost, and discounted success (zero return for failure). It also compared margins, a one-call cap and pooled support. All selected policies matched monitored Continue on all six validation cases. The predetermined tie order picked additive 0.5 for all current-observation policies, original additive 0.1 for all four-field policies, and a 0.025 margin for four-field QMDP and FIB. Thirteen configurations tied for the best validation rank for each of those two methods. This archive gives little information for choosing a unique margin or reward.

## Where the change came from

| Shifted layout | Native outcome and seconds | Four-field QMDP/FIB outcome and seconds |
|---|---|---|
| 205 | Stack, 154.5 | Stack, 94.9 |
| 226 | Stack, 145.4 | Stack, 111.1 |
| 233 | Failure, 214.3 | Stack, 87.7 |
| 234 | Stack, 204.7 | Stack, 69.5 |

All four interventions occurred before the first carry, just after a gripper close. Red's grasp state was ambiguous, and the proposed placement aimed at the old green pose. QMDP assigned this observation a replan advantage of 0.0464. Its two-action evidence at that exact observation comes from just three independent training programs (42, 44 and 47). One training pair failed on both branches, one succeeded on both, and one was rescued. On shifted test 238 the stale-target feature also fired, but the prior move and likely-held red cube gave a different observation. This particular observation lacked two-layout support, and QMDP's advantage was negative. The learned policy continued and stacked. The earlier stale-target supervisor interrupted and lost the stack on that layout.

## Interpretation and next experiment

For the present class project, the result worth reporting is that compact observations plus a conservative action-value margin can recover a rare useful early intervention while continuing on 48/52 cases. QMDP and FIB have tied decisions on this archive. There is too little independent evidence to rank the two algorithms, to infer an online timing improvement, or to claim each of the four fields contributes. Every recorded intervention opportunity is a move, which makes the next-action field constant here.

For a stronger result, freeze the selected policy and test it against native and monitored Continue on independently generated programs, in both conditions, with randomized execution order for timing. For further training, prioritize same-prefix paired Continue/Replan experiments on fresh programs where the robot aims at an old target after a close and where it has already lifted the red cube. Include unchanged-target controls and repeat independent native-feedback draws at informative forks to measure how often intervention changes the outcome. A broader policy that interrupts before a gripper call would need paired branches at gripper checkpoints. More repetitions of the existing Continue trajectories alone would leave the missing alternative actions unresolved.

## Reproduction

Run `python -m experiments.supervisor.four_field_study` from the repository root in the project environment. Fits are deterministic. The paired bootstrap resamples 26 layouts with their two conditions together, 10,000 times with seed 238. The rerun verified the original observation model parameters against the frozen 13-layout refit within 1e-10. This run used Python 3.10, NumPy 1.26.4 and CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed`. Archived executions retain their original recorded provenance. All 54 supervisor regression tests passed, including the archive-prefix, recorder, and fitted-policy checks for the four fields.

[Prespecified protocol](PROTOCOL.md) · [Training transitions](training-fields.csv) · [Frozen choices and validation trials](freeze.json) · [All comparisons](comparison.csv) · [Per-case endpoints and paired subsets](evaluation.json) · [Paired uncertainty estimates](paired-estimates.json)
