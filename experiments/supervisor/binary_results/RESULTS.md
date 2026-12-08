# Camera rule versus native CaP-X

Seconds cover the entire episode after reset, including initial planning, perception, motion, early Replans, and all automatic feedback. Success is the physical stack at the endpoint. Means include failures.

| Condition | Episodes per arm | Native stacked | Native mean s | Rule stacked | Rule mean s | Episodes interrupted |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 6 | 3/6 | 130.4 | 3/6 | 130.1 | 0 |
| Shifted | 6 | 2/6 | 146.2 | 2/6 | 159.1 | 2 |
| Overall | 12 | 5/12 | 138.3 | 5/12 | 144.6 | 2 |

Practical pilot criterion: **NO-GO**. 0 pairs diverged before an early Replan. The experiment used 6 native initial responses, 6 distinct initial programs, and 56 distinct model responses including feedback.

| Layout | Condition | Native outcome and total | Rule outcome and total | Early Replans | Native / rule automatic calls |
|---:|---|---|---|---:|---:|
| 34 | Ordinary | [failed, 105.2 s](ordinary-34-native.json) | [failed, 99.6 s](ordinary-34-rule.json) | 0 | 1 / 1 |
| 34 | Shifted | [failed, 213.9 s](stale-34-native.json) | [failed, 214.9 s](stale-34-rule.json) | 0 | 5 / 5 |
| 35 | Ordinary | [failed, 244.4 s](ordinary-35-native.json) | [failed, 243.7 s](ordinary-35-rule.json) | 0 | 6 / 6 |
| 35 | Shifted | [failed, 205.3 s](stale-35-native.json) | [failed, 232.6 s](stale-35-rule.json) | 1 | 4 / 5 |
| 36 | Ordinary | [stacked, 214.0 s](ordinary-36-native.json) | [stacked, 214.8 s](ordinary-36-rule.json) | 0 | 4 / 4 |
| 36 | Shifted | [failed, 161.0 s](stale-36-native.json) | [failed, 159.5 s](stale-36-rule.json) | 0 | 5 / 5 |
| 37 | Ordinary | [stacked, 40.9 s](ordinary-37-native.json) | [stacked, 43.0 s](ordinary-37-rule.json) | 0 | 1 / 1 |
| 37 | Shifted | [stacked, 109.8 s](stale-37-native.json) | [stacked, 110.5 s](stale-37-rule.json) | 0 | 3 / 3 |
| 38 | Ordinary | [stacked, 145.2 s](ordinary-38-native.json) | [stacked, 145.6 s](ordinary-38-rule.json) | 0 | 4 / 4 |
| 38 | Shifted | [stacked, 35.6 s](stale-38-native.json) | [stacked, 37.4 s](stale-38-rule.json) | 0 | 1 / 1 |
| 39 | Ordinary | [failed, 32.5 s](ordinary-39-native.json) | [failed, 34.2 s](ordinary-39-rule.json) | 0 | 1 / 1 |
| 39 | Shifted | [failed, 151.9 s](stale-39-native.json) | [failed, 199.9 s](stale-39-rule.json) | 1 | 4 / 4 |

## Physical checks during the interrupted episodes

| Shifted layout | Red grasped at interruption | Stacked immediately after release | Stacked after retreat | Stacked at endpoint |
|---:|---|---|---|---|
| 35 | True | True | False | False |
| 39 | False | True | False | False |

The offline replays verified the saved interruption and final simulator states and all model response IDs. These diagnostic measurements were available only to the evaluator. [Physical measurements](intervention-check.json)

[Frozen rule and pilot criteria](PROTOCOL.md) · [Paired records and timing breakdown](summary.json) · [Driver](../binary_comparison.py) · [Rule source](../camera_rule.py)

CaP-X 53e9966d7a8e2fa7494676772bccc35280f5c0ed with the project camera patch, robosuite 97292732ed909ac3ae116579fb768607034a4dbd. Native Gemini 3.1 Pro Preview settings. PCG64 layout seeds 34–39, disturbance direction seed layout minus one, grasp service seeded once with 1. Runs were serial, native first within each pair, with condition order alternating by layout. The native arm used upstream _run_single_trial; the rule ran online from reset with record_episode. Both charge original model and perception latency on exact prefix replay. Reproduce in the [simulator environment](../README.md) using python -m experiments.supervisor.binary_comparison --limit 84 and python -m experiments.supervisor.binary_summary.
