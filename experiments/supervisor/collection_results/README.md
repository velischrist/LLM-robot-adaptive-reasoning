# Small training batch

## Results

Nine full episodes and six additional branches finished using 55 distinct Gemini responses. The nine episodes contain 141 decisions (138 Continue, two Quick Fix, one Replan) and 25 automatic native feedback turns, including final confirmations. The three early interventions came from two episodes on seed 10. Only one of the 141 decisions triggered the pilot warning rule. With each branch counted only from the fork, the batch has 212 training transitions (199 Continue, five Quick Fix, eight Replan).

| Condition | Final stacks | Mean full episode time, including failures |
|---|---:|---:|
| Ordinary | 3/3 | 52.7 s |
| One target shift | 2/3 | 92.2 s |
| Reverse | 1/3 | 218.1 s |

We replayed three pending releases after a repair. Each cell gives the final physical outcome and seconds from that decision to the endpoint, including all subsequent actions and automatic feedback. Continue is the original trajectory. Each alternative has one independent continuation from the same verified checkpoint. These are selected examples and the small batch does not estimate a win rate for each action.

| What the camera showed before release | Continue | Quick Fix | Replan |
|---|---|---|---|
| Ordinary, seed 10, decision 10. After native recovery red was 1.6 cm sideways from green. | [Stacked, 4.4 s](ordinary-10-continue.json) | [Stacked, 10.2 s](ordinary-10-continue-d10-quick_fix.json) | [Stacked, 8.8 s](ordinary-10-continue-d10-replan.json) |
| Shifted, seed 10, decision 8. After Quick Fix red was 3.5 cm sideways from green. | [Failed, 161.7 s](stale-10-rule.json) | [Failed, 156.8 s](stale-10-rule-d8-quick_fix.json) | [Stacked, 67.1 s](stale-10-rule-d8-replan.json) |
| Reverse, seed 12, decision 17. After native recovery red was 5.3 cm sideways from green and only 1.8 cm higher. | [Failed, 61.0 s](missed-12-rule.json) | [Failed, 74.2 s](missed-12-rule-d17-quick_fix.json) | [Failed, 150.9 s](missed-12-rule-d17-replan.json) |

On the shifted layout the initial grasp lifted neither cube. Quick Fix attempted another grasp. Before opening, the camera estimated a 3.5 cm horizontal gap between the cubes. A second Quick Fix eventually triggered three more supervisor Replans on empty-lift warnings and reached the simulation horizon. Immediate Replan opened the gripper, moved home, remeasured both cubes, grasped red again and finished with a confirmed stack.

Keep the two-cube task. For the next training batch, run fresh layouts and branch at a visibly missed lift or an approaching release, including aligned releases as controls. The matched outcomes give examples where Continue and Replan paid off. We still need more independent layouts and successful Quick Fix examples to learn when a local repair is worth its time.

## Collection protocol

The robot has one goal, place red on green and release it. Each row runs from a native CaP-X initial program to native FINISH, the simulator horizon (1,500 steps), or the native block limit. The evaluator scores the final physical stack. The supervisor can intervene again at the next eligible motion after any repair. Automatic feedback at block exit and crash remains part of every policy.

| Training layout seed | Ordinary stack | One target shift | Reverse stack |
|---|---|---|---|
| 10 | Continue | Rule | Explore |
| 11 | Rule | Explore | Continue |
| 12 | Explore | Continue | Rule |

Continue executes every pending motion. The rule uses the camera/gripper warnings from the [pilot](../opportunity_pilot.py) and a reported motion error. It uses Quick Fix on the first warning and Replan on subsequent warnings. Explore samples Continue, Quick Fix and Replan with probabilities 0.90/0.06/0.04 on quiet decisions and 0.20/0.40/0.40 on warnings. These are collection settings. Each trace records the probability of the action actually executed. Compare choices at matched decisions separately from the nine independently run episodes.

All three versions of each seed stay in training. For future held-out checks, reserve seeds 100–199 for validation and 200–299 for test. No held-out layouts are used here. Upstream placement is reset with PCG64(seed) and verified by physical state hashes on replay. The collection policy has its own RNG seeded by 100 × layout seed + condition index (ordinary 0, shifted 1, reverse 2).

Use the [previous pilot's simulator and camera configuration](../opportunity_results/README.md#timing-and-reproducibility), CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed`, robosuite `97292732ed909ac3ae116579fb768607034a4dbd`, the checkpoint IK service, SAM3 and Contact-GraspNet seeded once with 1. Run episodes serially in table order. Gemini 3.1 Pro Preview uses temperature 1 and a 20,480-token limit. The initial program and Replan use native CaP-X settings. Quick Fix explicitly requests low effort. Identical initial requests within a layout share a response and its measured latency. Model requests use one persistent reservation bank capped at 60.

Time starts with the post-reset sensor read. The decision-to-decision intervals plus time before the first decision equal the full episode time, including initial planning, robot motion, perception, later model calls, and native feedback. A branch uses the parent's measured time up to the fork and its own time thereafter for its comparable full-episode time. Simulator hashes are for replay checks only. The policy sees only the recorded public observation.

Run `python -m experiments.supervisor.collect --limit 60` in the CaP-X environment. A branch takes `--seed`, `--case` and `--decision` (zero-based). This compares the two alternatives to the recorded choice. Add `--action` for one arm. Replay uses the parent's program responses and public perception samples up to the branch and checks its state, call and observation at every decision. The downstream collection policy resumes after the chosen action. Run `python -m experiments.supervisor.collection_summary` to validate the completed traces and display counts and timings.

Each completed episode JSON contains the decisions under `trace.decisions`, the executed programs under `trace.plans`, and the exclusive time ledger under `trace.timing`. The final decision carries the physical success label. For training, use all decisions in a base episode and start each additional branch at its recorded `fork[0]` index. This counts the shared prefix once. Files ending in `-tape.json` are replay records of the same observations and sampled tool results.
