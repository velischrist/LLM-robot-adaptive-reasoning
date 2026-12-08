# Why did the learned supervisors interrupt?

The 12 prospective cases and their original scores remain the primary comparison. The following diagnostics were designed after those results were known. All model fits and paired evidence use the 23 training layouts. No new planner responses were generated.

## What QMDP predicted

At its first eligible carry on shifted test layouts 801, 804 and 805, refitted QMDP saw the same four fields: move, previous close returned normally, red-cube state unknown, pending move aims at an old target. This is the first carry in each program, so the prior belief and the posterior after seeing these fields are identical across the three. The model charged Replan for the elapsed time until subsequent carries or termination, including the initial early call and later automatic feedback.

| Eight-step model prediction at this decision | Continue now | Replan now |
|---|---:|---:|
| Probability mass reaching terminal success within the backup horizon | 0.610 | 0.755 |
| Expected accumulated seconds within the horizon | 97.3 | 117.4 |
| Action value | 0.539 | 0.671 |

These are QMDP model values with its assumed future state information and subsequent maximizing actions. They are not calibrated success probabilities for the individual physical layouts. The decomposition recursively accumulates success mass and duration using the maximizing continuation action from each frozen Bellman backup. Recombining them as success minus 0.1 times seconds divided by 138.29 reproduces the saved Q table. The model estimated a 0.146 success advantage and a 0.015 time penalty, giving a net advantage of 0.131 over the required 0.025 margin.

Five training layouts had an exact first-carry pair with this observation. Two native failures became successes, two succeeded on both branches, and one failed on both. Among the latter three, early feedback shortened one episode and lengthened two. For example, on 709 the failed Continue took 175.0 s and the successful Replan took 71.5 s remaining. On 702 both stacked, with 66.7 versus 182.6 s remaining. On 42 both failed, and early Replan added about 155 s. Their identical observation does not identify which future will occur. [Training evidence and per-case replays](intervention-diagnosis.json)

## Could charging more for time fix it?

We rebuilt the 70 training paths from the freeze manifest, reused the fitted transition and duration estimates, and recomputed the eight QMDP backups and fitted-Q regression targets for each penalty. The original weights reproduced the frozen QMDP values and fitted-Q coefficients. Every policy used the same four fields, 0.025 intervention margin and two-layout support condition. A case was scored only if all actions matched a recorded trajectory. Monitored Continue supplies the measured time on matching no-intervention paths.

| Method | Time weight | Cases triggering | Exact endpoints | Stacks on matches | Mean seconds on matches |
|---|---:|---:|---:|---:|---:|
| QMDP | 0.1 / 0.5 / 1.0 | 3 each | 12/12 | 8 | 147.8 |
| Fitted Q | 0.1 | 4 | 11/12 | 7 | 146.2 |
| Fitted Q | 0.5 / 1.0 | 3 each | 12/12 | 8 | 147.8 |

A separate conservative variant considered only first carries with matched training forks from at least two layouts. Within each observation it resampled the layout-average paired utility gains 50,000 times (seed 238), allowing an early call only if the fifth percentile of the mean gain exceeded zero and the learned policy also requested it. The five old-target pairs had a mean gain of +0.397 but a fifth percentile of −0.052. This is a sensitivity check on sparse data. No observation qualified. Both guarded methods therefore reproduced monitored Continue on all 12 cases (8 stacks, 121.6 s) and made zero calls on the older 52-case archive as well. This also suppresses useful interventions such as training layout 709.

## What the planner saw and did

On each of the three interrupted test layouts, native's first feedback came after a normal block exit, and Gemini returned a new block that queried the pose of green. On the early branches, 801 also queried green. On 804 and 805 the replacement instead copied the previous green coordinates from the console into the generated Python. The model explicitly cited possible occlusion in 804 and consistency with prior output in 805. These comments describe the generated program; the reason for the model's response latency was not logged.

We reconstructed both first-feedback payloads on each layout and verified them against their archived request hashes. Each had two messages and one image. The early payload contained 419 more text characters in every case. The server recorded elapsed response time but no token-use or provider timing breakdown.

| Shifted layout | Native text characters | Early text characters | Native first regeneration (s) | Early regeneration (s) |
|---|---:|---:|---:|---:|
| 801 | 5,356 | 5,775 | 61.8 | 61.4 |
| 804 | 5,477 | 5,896 | 20.8 | 83.0 |
| 805 | 5,707 | 6,126 | 37.9 | 94.7 |

The optional planner setting `include_target_evidence=True` adds a sentence explaining that the pending motion appears to aim at an earlier cube position and asks for a fresh target measurement, including obtaining a clear view if necessary. It uses only the public four-field observation. Cases with missing evidence or a different observed relationship receive no assertion of a mismatch. Automatic feedback follows the existing native prompt. On the three reconstructed interruptions, removing only the new hint recovered the exact archived request hash. Ten local tests passed. The effect on physical success and end-to-end time requires new planner responses. [Planner integration](../gemini.py) · [Routing test](../test_four_fields.py)

An informative next comparison would hold the verified interruption and initial program fixed and vary only the generic versus evidence-specific notice, with multiple draws for each. Score whether the first block remeasures the target, whether it places successfully, and full success and time through native termination. For policy learning, also keep same-prefix Continue controls and ordinary cases with a cheap native recovery. These measure the benefit of intervening conditional on a suspected mistake. [Prospective results](RESULTS.md) · [Timing audit](TIMING.md)

## Did the initial placement actually fail?

We replayed both branches of the three interrupted test layouts offline. Immediately before the first automatic feedback request, we verified its hash against the saved request and scored the stack using the simulator task predicate. On Continue this boundary follows the original block. On refit QMDP it follows the first replacement block. The monitored Continue and native arms shared all planner requests and terminal physics states. Full times below use the original native and refit runs. All six full episodes ended with a physical stack.

| Layout | Stacked after original block | Stacked after first replacement block | Native full seconds | QMDP full seconds |
|---|---|---|---:|---:|
| 801 | False | False | 110.9 | 133.9 |
| 804 | False | False | 175.4 | 237.1 |
| 805 | False | False | 165.7 | 393.9 |
