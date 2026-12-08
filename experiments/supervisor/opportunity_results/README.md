# Full-episode task-design pilot

The question is whether a supervisor can see a reason to interrupt while the robot can still change its next motion. Native CaP-X generated the initial program and made every block-level decision in nine training episodes. A passive observer recorded the camera and gripper immediately before each public motion or gripper command.

| Three layouts per condition | Native physical success | Succeeded on initial program | Episodes that regenerated | Warning before first regeneration | Warning before any regeneration | Warning before incorrect FINISH | Median native episode |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 2/3 | 2/3 | 1 | 0/1 | 1/1 | 0 | 40.7 s |
| Shifted target | 1/3 | 0/3 | 2 | 1/2 | 1/2 | 1 | 65.5 s |
| Reverse stack | 2/3 | 1/3 | 2 | 2/2 | 2/2 | 0 | 200.9 s |
| All | 5/9 | 3/9 | 5 | 3/5 | 4/5 | 1 | |

Across 177 pre-motion observations, the screens found a verified warning before **10 of 18 regeneration turns**. The first-pass geometric checks plus the lateral-transfer/release checks found warnings before the first regeneration in two episodes. Adding the task-progress check identified reverse layout 8, bringing that count to three. Green had been moved aside, the program requested a grasp on red, and the camera showed the gripper was again beside green. Other measurements were ambiguous. An apparent misaligned release on ordinary layout 8 failed the physical cross-check and the original program succeeded. Shifted layout 9 had no qualifying warning before its first regeneration. Near the release the two cube centers were horizontally aligned, but after release the stack did not hold.

There was a later kind of opportunity on shifted layout 9. Just before the final return-home command, the camera showed a separation of roughly 5 cm after the release. Crediting that diagnostic as well brings first-regeneration coverage to **4/5** and coverage before any regeneration to **5/5** episodes. At that point a planner would have to regrasp the cube. It could no longer adjust the original placement in hand.

## What counted as a catch

1. A rule using only observations available by that motion indicated a misplaced release, an empty lift, a close far from both cubes, or a cube left behind when the hand moved. Multiple warnings in one episode count once in the episode totals.
2. The evaluator checked the geometry against the simulator. The program had to end that block with the stack unfinished. A warning before a successful block does not qualify.
3. The next native response determines whether the warning preceded an actual regeneration or a premature finish. A warning after the first native regeneration can still prevent a later failed attempt. Those counts answer different questions.

These are retrospective training screens. The first screen was recorded during execution. After inspecting layout 7 we added checks for a lateral transfer and a red release beside green, since native programs can combine lifting and lowering in one public call. As a second look, we tested a phase-specific observation on the same layouts. After green was released away from red, a subsequent grasp near green could indicate the hand was about to pick up the wrong cube. We checked the public grasp target and the physical positions separately. None of the screens uses the condition name or the injected displacement. [Thresholds and evaluator checks](../opportunity_audit.py)

## Shifted layout 8, from the initial program to the first feedback turn

The native planner spent 27.8 seconds generating the initial code. Ordinary and shifted runs shared the exact response. The code opened the gripper, estimated both cube poses, sampled a grasp on red and closed. By the time the placement was pending, the camera estimated green at (0.416, −0.126) m in horizontal robot coordinates. The program still aimed the hand at (0.434, −0.072) m, approximately 5.7 cm away. A hand target alone can include a deliberate grasp offset.

Immediately before the fingers opened, the camera estimated that red and green were **4.6 cm apart horizontally**. The independent physical check measured **6.1 cm**. The stack was still recoverable in the sense that the hand was holding red and the release had not executed. The baseline opened the gripper and returned home. The program ended 0.45 seconds after the warning. Native CaP-X spent 34.8 seconds on the first regeneration, eventually regenerated four times and exhausted the simulator limit without a stack. The episode took 346.7 seconds including the shared initial plan. [Captioned replay through the release](stale-8-prefix.mp4) · [Decision frames](stale-8-frames/) · [Complete native episode](stale-8.json)

The two intervention runs verified the exact physical state, public call arguments and camera-estimated positions through that release. Each received one fresh planner answer. Direct recovery was measured through physical success or the next unfinished program exit.

| Action at the pending release | Observation | Model wait | Time from decision |
|---|---|---:|---:|
| Continue | Original block ended unfinished in 0.45 s. Native feedback and retries then ran to the simulator limit. | 277.4 s over four later calls | 310.4 s to native termination |
| Quick Fix | Re-estimated the grasp on the cube already in hand. Replacement ended unfinished. | 9.5 s | 21.9 s to unfinished exit |
| Replan | Reused the initial grasp offset and orientation, remeasured green and released red successfully. | 70.2 s | 73.8 s to a verified stack |

These are a matched example and two different stopping rules. The short-branch experiment ends before another automatic feedback turn. The full native baseline includes every later call. A final full-episode comparison should record time to physical success and time to the planner's terminal decision for both policies, charging any final confirmation consistently. [Quick Fix](branch-stale-8-4-quick_fix.json) · [Replan](branch-stale-8-4-replan.json)

## Can the same two cubes support two decisions?

We tested a variation on reverse stack. The first commanded close silently leaves the fingers open. Once green has moved aside and red is in transit, green shifts 6 cm. Each layout starts with its original native program and exactly the same sampled perception and physical state through the first close. Later perception runs live. The model sees the outcome through its usual sensors. Only the evaluator sees the event record. [Disturbance implementation](../recovery_variation.py)

| Three matched layouts | First programs that stacked | Reached late shift within first program | Verified off-target release after late shift |
|---|---:|---:|---:|
| Continue through the missed close | 0/3 | 0/3 | 0/3 |
| Diagnostic repeat of the close before the hand moved | 0/3 | 2/3 | 2/3 |

These six first-program probes used saved initial answers and zero new model calls. The camera screen confirmed a missed grasp on one of the three unassisted first programs. The diagnostic retry was scripted using the evaluator's knowledge of the injected miss. It tested whether resolving the first problem could expose the second. Both layouts that reached the late shift then presented a visible bad release. [Six probe traces and warnings](stress_audit.json)

On layout 7 we also tried a policy that called Replan on the first visible failed grasp and could call Quick Fix on a later off-target red placement. The first Replan came before a transport motion at step 104, after the hand moved without green. Both physical disturbances occurred. The stack succeeded **123.4 s after the intervention**. The policy issued one early Replan. Two unfinished program exits invoked native feedback automatically. Model waits were 51.8, 25.1 and 12.6 s. Quick Fix never triggered on this path. This verifies recovery through a sequence of real planning turns. The experiment has yet to demonstrate that a combination of early Quick Fix and early Replan beats either action alone. [Decisions, programs and evaluator events](branch-compound-7-3-mixed.json)

**Recommendation.** Keep the two-cube goal and the ordinary, shifted and reverse conditions. Retain the two-disturbance variation in training as a targeted test. For the next small batch, branch the *same* held-red placement and failed-green-grasp states into Continue, Quick Fix and Replan. Run each to a common full-episode endpoint, including mandatory feedback after an unfinished exit. Sample more than one planner response per state. Compare success and total time before choosing the training mixture or declaring any action optimal. Keep clean first-program successes in the batch so an unnecessary interruption carries a measurable cost.

## Timing and reproducibility

Use the simulator setup and service versions in the [preceding native comparison](../native_results/README.md#reproduce). The upstream CaP-X revision is `53e9966d7a8e2fa7494676772bccc35280f5c0ed`. The driver uses its native single-trial routine and task YAML, with the fresh-camera patch, checkpoint IK, SAM3 and Contact-GraspNet. The grasp service was seeded once with 1. Layouts use the upstream placement sampler with PCG64 seeds 7, 8 and 9. Native conditions ran serially in seed order, ordinary, shift, then reverse. Ordinary and shifted layouts shared the same initial request and answer. Later perception samples can differ across conditions. No validation or test layouts were used.

The API bank counts a reservation before every new submission, caps this pilot at 36 and verifies request digests before replay. The model was Gemini 3.1 Pro Preview. Native CaP-X supplied its default effort setting. Exact shift vectors were confined to the evaluator. Each native run had a 1,500-control-step simulator limit and the upstream block limit. Charged wall time includes reset, inference, perception, simulation and observer overhead. Reused answers incur their measured original HTTP latency in comparisons. Reverse layout 8 resumed after the process stopped while awaiting feedback. All three archived blocks reproduced their physical states, tool arguments and final cube coordinates, and the resumed feedback request matched the interrupted request digest. The orphaned submission counts against the allowance. Its unobserved wait is excluded from that episode's reconstructed time.

Use `python -m experiments.supervisor.opportunity_audit` to recompute the [per-episode audit](audit.json) without inference. The [native runner](../opportunity_pilot.py), [verified branch replay](../opportunity_branch.py) and [follow-up protocol](../opportunity_followup.py) contain the experiment settings. Running a fresh pilot requires a fresh results directory and model allowance. The saved [generation records](generations/) include response IDs, request digests and measured waits.

All 36 authorized submissions are accounted for. There are 35 distinct saved replies and one interrupted submission with no recoverable reply. The nine full episodes used 31 reservations including that interruption. The two shifted-layout branches and the three planning turns on the disturbed reverse layout used the remaining five. The proxy omits billing metadata from responses.
