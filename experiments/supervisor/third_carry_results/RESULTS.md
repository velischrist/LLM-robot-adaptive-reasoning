# Follow-up on a stale target or an aligned third carry

Training used 24 new submissions. The full round used 45 of the remaining 48. The paired learner used 10 intervention pairs, including 5 newly collected pairs. The separate fitted-Q and QMDP refit used 55 paths and 147 carry transitions (previously 48 paths and 128 transitions). All validation and test layouts stayed out of every fit.

| First event | Old training programs | Old ΔU | Updated training programs | Updated ΔU | Frozen action |
|---|---:|---:|---:|---:|---|
| stale_target | 5 | +0.404 | 5 | +0.404 | replan |
| third_aligned | 0 | — | 5 | -0.047 | continue |

## Newly collected training forks

Times below count only the remaining episode from the same pre-motion state. Both arms include all subsequent native feedback.

| Layout and condition | Event | Continue stack / s | Replan stack / s | ΔU |
|---|---|---:|---:|---:|
| 44 ordinary | third_aligned | yes / 4.8 | no / 150.1 | -1.105 |
| 45 ordinary | third_aligned | yes / 83.1 | yes / 184.3 | -0.073 |
| 52 stale | third_aligned | yes / 88.3 | yes / 127.2 | -0.028 |
| 48 ordinary | third_aligned | yes / 4.4 | yes / 54.2 | -0.036 |
| 49 ordinary | third_aligned | no / 87.8 | yes / 78.2 | +1.007 |

## Untouched test layouts

All means below use only cases completed by all four arms. Full episode time includes failures, initial planning, early calls and automatic feedback.

| Policy | Stacked / complete | Mean full seconds | Early calls |
|---|---:|---:|---:|
| native | 6/8 | 89.6 | 0 |
| continue | 6/8 | 90.1 | 0 |
| learner | 5/8 | 68.4 | 1 |
| rule | 5/8 | 68.7 | 1 |

| Layout/condition | Native | Learned | Camera rule |
|---|---|---|---|
| ordinary-236 | stacked, 22.1 s | stacked, 22.6 s | stacked, 22.6 s |
| stale-236 | stacked, 21.5 s | stacked, 22.6 s | stacked, 22.4 s |
| stale-237 | stacked, 32.7 s | stacked, 33.8 s | stacked, 33.6 s |
| ordinary-237 | stacked, 66.0 s | stacked, 67.1 s | stacked, 67.0 s |
| ordinary-238 | failed, 133.8 s | failed, 133.5 s | failed, 135.7 s |
| stale-238 | stacked, 231.4 s | failed, 56.7 s | failed, 56.2 s |
| stale-239 | stacked, 134.7 s | stacked, 135.0 s | stacked, 135.8 s |
| ordinary-239 | failed, 74.5 s | failed, 76.0 s | failed, 76.5 s |

## Supplemental Q refits

These are retrospective evaluations on the previously used archive. Trigger cases count the first policy disagreement with native. A full endpoint is known only when all actions match a recorded trajectory. Bounds are possible stack counts over the entire split, conditional on archived draws.

| Archive | Method | Trigger cases | Exact outcomes / total | Possible stacks |
|---|---|---:|---:|---:|
| validation | fitted_q | 4 | 4/6 | 3–5 |
| validation | qmdp | 4 | 4/6 | 3–5 |
| original_test | fitted_q | 4 | 12/12 | 8–8 |
| original_test | qmdp | 4 | 12/12 | 8–8 |
| expanded_test | fitted_q | 20 | 21/32 | 16–27 |
| expanded_test | qmdp | 20 | 21/32 | 16–27 |

## Do the conventional Q refits improve on the new cases?

The 12-program and 13-program fits use the same reward, margin and backup settings. This exact replay uses only new cases with a monitored Continue log and compares all methods on the same initial native draws.

| Training programs | Method | Trigger cases / available | Exact endpoints | Possible stacks |
|---:|---|---:|---:|---:|
| 12 | fitted_q | 3/8 | 5 | 4–7 |
| 12 | qmdp | 3/8 | 5 | 4–7 |
| 13 | fitted_q | 3/8 | 5 | 4–7 |
| 13 | qmdp | 3/8 | 5 | 4–7 |

## Interpretation for the write-up

On shifted 238, the planner returned fenced Python to remeasure green, place red and release it. Its reply omitted the required `REGENERATE` token. CaP-X parsed the reply as `finish` and stopped before the pending carry with the stack incomplete. [Raw planner reply](generations/stale-238-learner-turn-1-b12af4216af6b30446a65e99f3555dcfbcf2847ba5cb6ccd0e4a5eef900ce81b.json) Uninterrupted native CaP-X instead made four automatic feedback calls and eventually stacked. This single lost success accounts for the lower success rate and most of the shorter mean duration in the fresh test. The paired learner and the camera rule took the same actions on these eight episodes. The conventional Q refits have three missing counterfactual paths each on this test.

Descriptively, across all 52 disjoint held-out cases where the same fixed camera rule was evaluated, native stacked in 33 at 124.7 full seconds on average and the rule stacked in 33 at 114.9 seconds. It made 5 discretionary calls, rescuing 1 and losing 1 native success. Report each cohort separately for learned policies. Earlier host storage delays are included in these means.

[Uninterrupted native trajectory on 238](stale-238-native.json) · [Early FINISH trajectory](stale-238-learner.json) · [Pre-round data inventory](DATA.md)

[Protocol](PROTOCOL.md) · [Frozen paired policy, training evidence and updates](freeze.json) · [Coverage](analysis.json) · [Provider and replay audit](study-provenance.json)
