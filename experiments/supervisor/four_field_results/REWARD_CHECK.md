# Does a different reward justify replacing four-field QMDP?

Keep the frozen four-field QMDP as the reference for the next live experiment. One recorded validation branch demonstrates room for improvement. Its decision state has paired action evidence on only one training layout. None of the five reward choices demonstrated better physical outcomes than the frozen choice on the six validation cases.

## Offline check

For each of 13 training programs, fit on the other 12 and score the held-out program in both ordinary and shifted conditions. The 26 resulting cases evaluate the training procedure. Separately refit on all 13 and score the original six validation cases. Every fit uses the same four fields, two-mode dynamics, eight-step QMDP backup, 0.025 advantage margin, exact phase/observation support rule and uncapped early calls. This varies only the reward at the operating margin of the frozen policy. Two matched draws sharing a program are dependent. New reward selection did not use any of the 52 previously examined test cases. The experiment made zero live calls.

The additive objectives pay one for a final stack and subtract λ times elapsed seconds divided by 138.29. The success-discount objectives give failure zero and discount a successful outcome exponentially with duration. The stronger discount halves the value of a success after 276.58 seconds. All times below include the recorded inference and execution on fully matched action paths.

| QMDP reward | Cross-fit cases interrupted / 26 | Cross-fit stacks / cases matched | Validation cases interrupted / 6 | Validation stacks / cases matched |
|---|---:|---:|---:|---:|
| Original additive, λ = 0.1 | 1 | 18/25 | 0 | 4/6 |
| Success only | 9 | 17/19 | 4 | 2/2 |
| Higher additive time cost, λ = 0.5 | 0 | 18/26 | 0 | 4/6 |
| Discounted success, λ = 0.1 | 4 | 18/22 | 4 | 2/3 |
| Discounted success, λ = ln(2)/2 | 0 | 18/26 | 0 | 4/6 |

Policies with different matched cases cannot be ranked by those raw success fractions. On the 19 cross-fit cases with recorded endpoints for all five rewards, every choice achieved 17 stacks. Mean full time was 90.9 s for the frozen reward and 92.0 s for success only. Success only made two early calls on these common cases. Both interventions preserved the native physical outcome. On validation, discounted success at λ = 0.1 lost a native stack on shifted 100. Its other three unmatched paths leave the full result unresolved. Success only has four missing validation endpoints. The two stronger time preferences both reproduced monitored Continue on all 26 cross-fit and six validation cases.

## What additional evidence would change the decision?

- **Stability of the observed benefit.** All four historical test calls of the frozen policy shared one first-carry observation. Holding out one training program at a time changed Replan to Continue in five of 13 refits, including each of the three programs with both actions at that observation. The support rule remained satisfied in every fold. The fitted advantage ranged from −0.072 to +0.129 with a 0.025 threshold.
- **A missed rescue.** On shifted validation 101, the frozen policy continued and native recovery failed. An archived policy with the same prefix interrupted on the third carry and stacked. The red cube appeared held, the previous action was a pose read, and the proposed placement agreed with the target. For that observation at a later carry, four training programs supplied Continue and only one supplied Replan. The learned advantage was +0.016 and the support rule requires two programs per action. The best recorded action sequence chosen with hindsight stacked on five of six validation cases, versus four for the frozen policy. Choosing a branch with knowledge of its outcome is an opportunity estimate on the archive.
- **Next live checkpoint.** Keep the existing policy and reward frozen. Collect paired branches from new CaP-X programs at the first-carry stale-target state, at repeated apparently aligned carries, and at comparable ordinary controls. Use the same program and physical prefix on both actions, record the remaining time and stack outcome, and repeat feedback draws at a subset. Reserve separate, unenriched programs for a prospective comparison against native and monitored Continue. These two samples answer different questions: the paired collection measures the value of intervening at a decision, and the prospective comparison measures the overall success/time tradeoff.

Run `python -m experiments.supervisor.reward_crosscheck` from the repository root in the project environment. The full-data fit reproduces the saved QMDP value table within 1e-10. [Per-case replay, missing branches, and fold sensitivities](reward-crosscheck.json) · [Original model and test results](RESULTS.md)
