# Learning when to interrupt a CaP-X transport

Validation selected **Fitted Q-learning**. Across 12 held-out episodes, it stacked in 8/12 at 130.8 full seconds on average. Native CaP-X stacked in 8/12 at 121.3 seconds. The paired time difference was +9.4 [-1.1, +21.6] seconds. Fitted Q-learning had the best mean utility of the learned policies. All three pairwise learned-method utility intervals include zero. All policies succeeded on the same eight cases. With six independent test layouts and no discordant endpoints, the empirical success bootstrap has zero width. The data still allow success differences on new layouts or new planner draws.

The fixed camera rule interrupted one held-out episode. On shifted layout 205 the camera measured 5.9 cm of target movement. The proposed carry would place red 2.5 cm from the old green position and 8.3 cm from the new one. Both branches eventually stacked and the early call saved 59.7 full seconds. The rule's 3.9-second average saving has a layout-bootstrap interval compatible with a small loss. Validation also contains a third-carry recovery on shifted layout 101. Its absence from test rescues illustrates why an individual successful intervention and supervisor performance need separate estimates. [Shifted 205 native](stale-205-native.json) · [Shifted 205 rule](stale-205-rule.json) · [Shifted 101 fitted Q](stale-101-fitted_q.json)

## Supervisor and objective

The supervisor observes the pending tool call, gripper pose and camera estimates. After a successful return from the close command, the first lateral carry of at least 4 cm is eligible. A close can return even if the grasp missed. The observation records whether a rigid carry would put red within 3.5 cm of green, outside that tolerance, or whether a cube is occluded. The action history and first-versus-later carry distinguish different stages of the episode. Ground-truth cube poses, shift labels and future feedback are evaluator-only.

The reward gives one point for a final physical stack and charges 0.1 points per 138.29 seconds, including inference and failures. Both actions were sampled at the first qualifying transport in training, with additional forks when a Replan path reached a second transport. A two-mode hidden Markov model provided a common filtered belief for all methods. Fitted Q-learning estimated action values from the observed transitions using eight ridge-regularized Bellman updates. QMDP used the fitted transition model and assumed the next mode would be observed. FIB backed up values through the fitted observation model. All three defaulted to Continue when either action lacked support from two independent training layouts for the current phase and observation. [Formulation and related work](../../../IMPLEMENTATION_PLAN.md#prior-work-and-the-project-contribution) · [Learning implementation](../transport_learning.py)

The main comparison uses native red-on-green programs under ordinary and fixed-time shifted-target conditions. The supervisor can interrupt a pending lateral transport after a gripper close. All later block exits and errors receive native feedback. A trained policy can choose again at subsequent transports.

## Training branches

| Layout | Condition | Carry | Camera observation | Continue endpoint and remaining s | Replan endpoint and remaining s |
|---|---|---:|---|---|---|
| 40 | ordinary | 1 | projected miss <3.5 cm | stacked, 4.7 | failed, 137.2 |
| 40 | ordinary | 2 | projected miss <3.5 cm | failed, 54.1 | stacked, 186.5 |
| 41 | ordinary | 1 | projected miss <3.5 cm | stacked, 4.6 | stacked, 114.3 |
| 42 | ordinary | 1 | projected miss ≥3.5 cm | stacked, 4.3 | stacked, 52.9 |
| 43 | ordinary | 1 | projected miss <3.5 cm | failed, 185.2 | failed, 153.3 |
| 43 | ordinary | 2 | projected miss ≥3.5 cm | failed, 72.1 | failed, 88.1 |
| 40 | shifted | 1 | projected miss ≥3.5 cm | failed, 0.3 | failed, 45.9 |
| 41 | shifted | 1 | projected miss ≥3.5 cm | stacked, 96.8 | stacked, 93.6 |
| 42 | shifted | 1 | projected miss ≥3.5 cm | failed, 178.9 | failed, 334.1 |
| 42 | shifted | 2 | occluded | failed, 248.8 | failed, 189.9 |
| 43 | shifted | 1 | projected miss <3.5 cm | stacked, 5.1 | stacked, 163.7 |
| 43 | shifted | 2 | projected miss <3.5 cm | stacked, 127.2 | failed, 66.9 |

The hidden-state model uses two execution modes and three public observation symbols. The table below reports leave-one-training-layout-out negative log likelihood for the next observed symbol or terminal outcome. Smaller values indicate better predictive performance.

| Training layout held out | Transitions | Hidden-state model | Phase/action baseline |
|---|---:|---:|---:|
| 40 | 10 | 1.578 | 1.644 |
| 41 | 6 | 1.451 | 1.537 |
| 42 | 14 | 1.629 | 1.543 |
| 43 | 18 | 1.492 | 1.456 |

## Validation and held-out test

Validation selected **Fitted Q-learning** at λ = 0.1. The selected baseline was **Native CaP-X**. The test contains 6 independent layouts, each under both conditions. Utility is physical endpoint success minus 0.1 times full wall seconds divided by 138.29. The uncertainty intervals resample paired layouts (10,000 draws, seed 238).

| Policy | Mean validation utility |
|---|---:|
| Native CaP-X | 0.577 |
| Monitored Continue | 0.577 |
| Camera rule | 0.577 |
| Fitted Q-learning | 0.743 |
| QMDP | 0.563 |
| FIB | 0.569 |

| Policy | Test condition | Stacked | Mean seconds | Early / automatic calls per episode | Δ utility vs selected baseline [95% interval] |
|---|---|---:|---:|---:|---:|
| Native CaP-X | ordinary | 4/6 | 105.8 | 0.00 / 2.50 | +0.000 [+0.000, +0.000] |
| Monitored Continue | ordinary | 4/6 | 106.5 | 0.00 / 2.50 | -0.000 [-0.001, +0.000] |
| Camera rule | ordinary | 4/6 | 106.6 | 0.00 / 2.50 | -0.001 [-0.001, +0.000] |
| Fitted Q-learning | ordinary | 4/6 | 125.9 | 0.50 / 2.50 | -0.015 [-0.030, -0.001] |
| QMDP | ordinary | 4/6 | 176.1 | 1.00 / 2.67 | -0.051 [-0.135, -0.001] |
| FIB | ordinary | 4/6 | 222.3 | 0.50 / 2.50 | -0.084 [-0.235, -0.001] |
| Native CaP-X | shifted | 4/6 | 136.9 | 0.00 / 2.83 | +0.000 [+0.000, +0.000] |
| Monitored Continue | shifted | 4/6 | 183.9 | 0.00 / 2.83 | -0.034 [-0.100, -0.000] |
| Camera rule | shifted | 4/6 | 128.3 | 0.17 / 2.67 | +0.006 [-0.002, +0.021] |
| Fitted Q-learning | shifted | 4/6 | 135.6 | 0.17 / 2.50 | +0.001 [-0.001, +0.004] |
| QMDP | shifted | 4/6 | 150.2 | 0.67 / 2.17 | -0.010 [-0.043, +0.018] |
| FIB | shifted | 4/6 | 157.2 | 0.50 / 2.17 | -0.015 [-0.068, +0.021] |
| Native CaP-X | ordinary+shifted | 8/12 | 121.3 | 0.00 / 2.67 | +0.000 [+0.000, +0.000] |
| Monitored Continue | ordinary+shifted | 8/12 | 145.2 | 0.00 / 2.67 | -0.017 [-0.050, -0.000] |
| Camera rule | ordinary+shifted | 8/12 | 117.4 | 0.08 / 2.58 | +0.003 [-0.001, +0.010] |
| Fitted Q-learning | ordinary+shifted | 8/12 | 130.8 | 0.33 / 2.50 | -0.007 [-0.016, +0.001] |
| QMDP | ordinary+shifted | 8/12 | 163.2 | 0.83 / 2.42 | -0.030 [-0.075, +0.003] |
| FIB | ordinary+shifted | 8/12 | 189.7 | 0.50 / 2.33 | -0.049 [-0.151, +0.008] |

![Held-out policy success and time](held-out-tradeoff.png)

All decisions used public camera and gripper history. Both conditions and all policy arms used the same saved native initial program per layout. Prefix replays charge the original service latency. Success and task completion are scored at the native endpoint, including final feedback. Small samples and stochastic planner responses limit precision. The previous repeat on layout 34 reversed the original rescue. Both outcomes are retained in the [replication record](../paired_transport_results/RESULTS.md#independent-planner-draw-on-both-actions).


## Paired decisions and outcomes

Each effect subtracts the second policy from the first. Endpoint counts give the number of cases rescued, lost and tied. A matching path has the same pre-motion choices, native response tape and final physics state. Wall times can differ on matching paths. Success differences are fractions of episodes.

| Policies | Rescued / lost / tied | Matching paths / cases | Δ success [95%] | Δ seconds [95%] | Δ utility [95%] |
|---|---:|---:|---:|---:|---:|
| Monitored Continue vs Native CaP-X | 0 / 0 / 12 | 12/12 | +0.000 [+0.000, +0.000] | +23.8 [+0.5, +69.4] | -0.017 [-0.050, -0.000] |
| Camera rule vs Native CaP-X | 0 / 0 / 12 | 11/12 | +0.000 [+0.000, +0.000] | -3.9 [-14.3, +1.9] | +0.003 [-0.001, +0.010] |
| Fitted Q-learning vs Native CaP-X | 0 / 0 / 12 | 9/12 | +0.000 [+0.000, +0.000] | +9.4 [-1.1, +21.6] | -0.007 [-0.016, +0.001] |
| QMDP vs Native CaP-X | 0 / 0 / 12 | 7/12 | +0.000 [+0.000, +0.000] | +41.8 [-3.9, +104.2] | -0.030 [-0.075, +0.003] |
| FIB vs Native CaP-X | 0 / 0 / 12 | 7/12 | +0.000 [+0.000, +0.000] | +68.4 [-10.8, +208.2] | -0.049 [-0.151, +0.008] |
| Fitted Q-learning vs QMDP | 0 / 0 / 12 | 8/12 | +0.000 [+0.000, +0.000] | -32.4 [-92.1, +10.0] | +0.023 [-0.007, +0.067] |
| Fitted Q-learning vs FIB | 0 / 0 / 12 | 10/12 | +0.000 [+0.000, +0.000] | -59.0 [-192.0, +14.8] | +0.043 [-0.011, +0.139] |
| QMDP vs FIB | 0 / 0 / 12 | 10/12 | +0.000 [+0.000, +0.000] | -26.6 [-109.9, +30.2] | +0.019 [-0.022, +0.079] |

### First differing choices

Decision numbers count pending motion and gripper calls from the start of the episode. The native action at each is Continue. Each linked trace records the public observation at that decision.

| Layout | Condition | First policy vs second policy | Decision and pending tool | Choices | Camera observation |
|---:|---|---|---|---|---|
| 205 | shifted | Camera rule vs Native CaP-X | [4 · goto_pose](stale-205-rule.json) | replan / continue | projected miss ≥3.5 cm |
| 200 | ordinary | Fitted Q-learning vs Native CaP-X | [16 · goto_pose](ordinary-200-fitted_q.json) | replan / continue | projected miss <3.5 cm |
| 201 | ordinary | Fitted Q-learning vs Native CaP-X | [22 · goto_pose](ordinary-201-fitted_q.json) | replan / continue | projected miss <3.5 cm |
| 203 | shifted | Fitted Q-learning vs Native CaP-X | [18 · goto_pose](stale-203-fitted_q.json) | replan / continue | projected miss <3.5 cm |
| 200 | ordinary | QMDP vs Native CaP-X | [16 · goto_pose](ordinary-200-qmdp.json) | replan / continue | projected miss <3.5 cm |
| 200 | shifted | QMDP vs Native CaP-X | [22 · goto_pose](stale-200-qmdp.json) | replan / continue | projected miss <3.5 cm |
| 201 | ordinary | QMDP vs Native CaP-X | [22 · goto_pose](ordinary-201-qmdp.json) | replan / continue | projected miss <3.5 cm |
| 203 | shifted | QMDP vs Native CaP-X | [18 · goto_pose](stale-203-qmdp.json) | replan / continue | projected miss <3.5 cm |
| 205 | shifted | QMDP vs Native CaP-X | [4 · goto_pose](stale-205-qmdp.json) | replan / continue | projected miss ≥3.5 cm |
| 200 | ordinary | FIB vs Native CaP-X | [16 · goto_pose](ordinary-200-fib.json) | replan / continue | projected miss <3.5 cm |
| 200 | shifted | FIB vs Native CaP-X | [22 · goto_pose](stale-200-fib.json) | replan / continue | projected miss <3.5 cm |
| 201 | ordinary | FIB vs Native CaP-X | [22 · goto_pose](ordinary-201-fib.json) | replan / continue | projected miss <3.5 cm |
| 203 | shifted | FIB vs Native CaP-X | [18 · goto_pose](stale-203-fib.json) | replan / continue | projected miss <3.5 cm |
| 205 | shifted | FIB vs Native CaP-X | [4 · goto_pose](stale-205-fib.json) | replan / continue | projected miss ≥3.5 cm |
| 200 | ordinary | Fitted Q-learning vs QMDP | [17 · goto_pose](ordinary-200-fitted_q.json) | continue / replan | projected miss <3.5 cm |
| 200 | shifted | Fitted Q-learning vs QMDP | [22 · goto_pose](stale-200-fitted_q.json) | continue / replan | projected miss <3.5 cm |
| 203 | shifted | Fitted Q-learning vs QMDP | [23 · goto_pose](stale-203-fitted_q.json) | continue / replan | projected miss <3.5 cm |
| 205 | shifted | Fitted Q-learning vs QMDP | [4 · goto_pose](stale-205-fitted_q.json) | continue / replan | projected miss ≥3.5 cm |
| 200 | shifted | Fitted Q-learning vs FIB | [22 · goto_pose](stale-200-fitted_q.json) | continue / replan | projected miss <3.5 cm |
| 205 | shifted | Fitted Q-learning vs FIB | [4 · goto_pose](stale-205-fitted_q.json) | continue / replan | projected miss ≥3.5 cm |
| 200 | ordinary | QMDP vs FIB | [17 · goto_pose](ordinary-200-qmdp.json) | replan / continue | projected miss <3.5 cm |
| 203 | shifted | QMDP vs FIB | [23 · goto_pose](stale-203-qmdp.json) | replan / continue | projected miss <3.5 cm |

### Sensitivity to planner time and shift frequency

These are utility differences against native for the policies deployed at λ = 0.1. The columns vary the time penalty on their recorded outcomes. The two mixtures change the weight of the shifted condition within each layout. Each cell gives the mean paired difference and its layout-bootstrap interval.

| Policy | Shifted share | λ = 0 | λ = 0.1 | λ = 0.5 |
|---|---:|---:|---:|---:|
| Monitored Continue | 20% | +0.000 [+0.000, +0.000] | -0.007 [-0.020, -0.000] | -0.036 [-0.101, -0.002] |
| Monitored Continue | 50% | +0.000 [+0.000, +0.000] | -0.017 [-0.050, -0.000] | -0.086 [-0.251, -0.002] |
| Camera rule | 20% | +0.000 [+0.000, +0.000] | +0.001 [-0.001, +0.004] | +0.004 [-0.005, +0.019] |
| Camera rule | 50% | +0.000 [+0.000, +0.000] | +0.003 [-0.001, +0.010] | +0.014 [-0.007, +0.052] |
| Fitted Q-learning | 20% | +0.000 [+0.000, +0.000] | -0.011 [-0.024, -0.000] | -0.057 [-0.122, -0.001] |
| Fitted Q-learning | 50% | +0.000 [+0.000, +0.000] | -0.007 [-0.016, +0.001] | -0.034 [-0.078, +0.004] |
| QMDP | 20% | +0.000 [+0.000, +0.000] | -0.043 [-0.110, -0.001] | -0.213 [-0.550, -0.003] |
| QMDP | 50% | +0.000 [+0.000, +0.000] | -0.030 [-0.075, +0.003] | -0.151 [-0.377, +0.014] |
| FIB | 20% | +0.000 [+0.000, +0.000] | -0.070 [-0.201, +0.002] | -0.352 [-1.005, +0.012] |
| FIB | 50% | +0.000 [+0.000, +0.000] | -0.049 [-0.151, +0.008] | -0.247 [-0.753, +0.039] |

## Reproducing the analysis

Use the project and pinned CaP-X checkout on PYTHONPATH with the simulator environment. These commands read the archived responses and episodes. The audit checks the generated Python, provider response IDs, request digests and episode accounting.

```bash
python -m experiments.supervisor.transport_audit
python -m experiments.supervisor.transport_report
```

The validation selection records the frozen model SHA-256 as `38be9700a62d49e93b00ff0f8a3b45433afcdd942680c3f84b5fd7f0180a2c15`. The generation bank for training and held-out evaluation contains 164 reservations. The paired replication has a separate bank. The protocol records training allocation, stage ceilings and seed order.

[Study protocol](PROTOCOL.md) · [Simulator setup](../../../CAPX_GUIDE.md) · [Frozen selection](validation_selection.json) · [Model parameters](policies.json) · [Condition-level test intervals](test-summary.json) · [All paired cases and intervals](test-comparisons.json) · [Generation bank](generations/)

Ordinary and shifted trials share the same starting layout and initial program. The native grasp sampler can return different poses on a new draw even before the scheduled shift. Each policy comparison within a condition shares its reference prefix through the first different action. Between-condition differences include sampler variability.

[Matched simulator videos from the exploratory pilot](MEDIA.md) · [Training sources and screen](training_freeze.json) · [Study provenance](study-provenance.json)

## Where the episode time went

Every row uses the same completed layouts and both conditions. Planner time sums the original latency of the initial generation and every early and automatic feedback call. The rest includes perception, robot motion, supervision, interpreter startup and host I/O.

| Policy | Mean planner s | Mean remaining wall s | Largest remaining wall s (case) |
|---|---:|---:|---|
| Native CaP-X | 99.0 | 22.4 | 39.3 (shifted 200) |
| Monitored Continue | 99.0 | 46.2 | 314.5 (shifted 200) |
| Camera rule | 94.4 | 23.1 | 42.4 (shifted 203) |
| Fitted Q-learning | 105.9 | 24.8 | 44.4 (ordinary 201) |
| QMDP | 136.5 | 26.6 | 56.8 (ordinary 200) |
| FIB | 103.1 | 86.6 | 615.8 (ordinary 200) |

On ordinary layout 200 a supervised worker was observed waiting for NumPy bytecode on the network mount. The full wall-time scores include these delays.
