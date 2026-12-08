# What happened when CaP-X replanned before transport?

Two shifted-target training episodes were selected in advance. On layout 34 the camera placed red 9.6 cm horizontally from the hand after closing. On 38, the program read green's position after closing and the pending move projected red within 1.5 cm of green. Both forks occurred before the first post-close `goto_pose`, at decision index 3. Each row is one continuation through native termination. [Selection and source audit](../../../IMPLEMENTATION_PLAN.md#native-program-audit-and-task-choice)

| Layout and simulator step | Action | Physical stack at endpoint | Seconds from decision | Full charged episode seconds | Early / automatic feedback calls |
|---|---|---|---:|---:|---:|
| 34, step 104 | [Continue](stale-34-continue.json) | No, simulator horizon | 171.4 | 220.7 | 0 / 5 |
| 34, step 104 | [Replan](stale-34-replan.json) | Yes, planner finished | 91.1 | 133.1 | 1 / 2 |
| 38, step 105 | [Continue](stale-38-continue.json) | Yes, planner finished | 4.5 | 36.8 | 0 / 1 |
| 38, step 105 | [Replan](stale-38-replan.json) | Yes, planner finished | 26.2 | 58.7 | 1 / 1 |

An evaluator-only replay reproduced both fork digests. Robosuite's grasp predicate found **red grasped on both layouts**, including 34 despite the camera's 9.6 cm red–hand gap. The layout-34 result supports testing the value of intervention before transport. Labeling it an empty-hand rescue would be incorrect. The grasp measurements were taken after the trials and were unavailable to the planner. [Physical checks](grasp-check.json) · [Verification script](../paired_transport_check.py)

**Layout 34.** Replan rescued the episode and saved 80.4 s from the fork. The first replacement remeasured green and attempted placement using the prior grasp offset. It did not issue another grasp. The following automatic feedback turn generated a fresh grasp of red, remeasured green and placed red. The final feedback returned FINISH with the stack physically complete. Continue ran through five automatic feedback calls and reached the simulator horizon with the task unfinished. The observed benefit includes the later recovery. [Fresh planner responses](generations/)

**Layout 38.** Continue completed the original placement. Replan remeasured the cubes and generated another placement before finishing successfully. The extra intervention cost 21.8 s from the fork, including 18.8 s for the early planner response. [Original native program and episode](../binary_results/stale-38-native.json)

## Pairing and timing

The Continue replays used the archived native initial generation, perception samples and feedback turns, and matched each upstream endpoint physics digest. At the fork, both actions shared the initial program, executed prefix, simulation step, physics digest, pre-motion observation, current RGB frame hash and pending arguments. Both arms chose Continue at every later eligible call. Native feedback ran at block exits and errors. The experiment used five fresh Gemini responses, three on 34 and two on 38, including final confirmations. Both conditions used the same pinned client, camera patch and simulator settings as the original binary pilot. [Configuration and dependency revisions](../binary_results/RESULTS.md)

Full times start after reset and include original waits for replayed services plus current monitoring and execution. Measured execution and service warm-up make prefix wall times vary across runs even when physics and responses agree. The decision-to-end column compares the two choices after that shared prefix. The upstream native totals recorded during the original pilot were 213.9 s on 34 and 35.6 s on 38.

These two deliberately selected programs supply one positive and one costly intervention. Each Replan sampled one new continuation, so the results measure realized outcomes. Replicate response variability and repeat the observable selection on independent training programs before fitting or evaluating a supervisor.

## Reproduction

From the CaP-X checkout, use the [simulator runtime and services](../README.md#reproduce-the-demonstration), including checkpoint IK, local SAM3, Contact-GraspNet seeded once with 1 and the native OpenRouter client. The original seed-specific tapes and response bank reside in [binary_results](../binary_results/). The paired runner skips completed outputs. To reproduce in a scratch checkout, retain the two generation banks and tapes and use the following commands with the completed outcome JSONs absent from the scratch output directory. With both banks intact the zero budget enforces replay.

```bash
python -m experiments.supervisor.paired_transport --arm continue --limit 0
python -m experiments.supervisor.paired_transport --arm replan --limit 0
python -m experiments.supervisor.paired_transport_check
```

The measured live run used `--arm replan --limit 24` with an initially empty paired response bank. [Driver](../paired_transport.py)

## Independent planner draw on both actions

Each branch reused the exact initial program, physics, image, pending motion and pre-fork samples. Every post-fork planner response was drawn afresh, including automatic feedback on Continue. All later motion decisions used Continue. Seconds are measured from the selected decision through native termination.

| Layout | Action | First outcome | Independent repeat |
|---|---|---|---|
| 34 | Continue | failed, 171.4 s | [stacked, 56.1 s](stale-34-continue-draw-1.json) |
| 34 | Replan | stacked, 91.1 s | [failed, 228.0 s](stale-34-replan-draw-1.json) |
| 38 | Continue | stacked, 4.5 s | [stacked, 5.4 s](stale-38-continue-draw-1.json) |
| 38 | Replan | stacked, 26.2 s | [stacked, 33.7 s](stale-38-replan-draw-1.json) |

The repeat used 10 fresh responses across four continuations. On 34 both choices scored 1/2 across draws, and the ordering reversed on the second draw. On 38 both choices scored 2/2 and Continue was faster both times. These are two selected training layouts.
