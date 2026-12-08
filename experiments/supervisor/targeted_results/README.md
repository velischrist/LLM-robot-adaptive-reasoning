# Targeted training batch

## Watch the latest batch

- [Missed lift, Quick Fix](videos/stale-13-rule.mp4). The local repair tries a fresh grasp. The episode finishes with the stack incomplete.
- [Same missed lift, native Replan](videos/stale-13-rule-d4-replan.mp4). The supervisor catches a second empty lift and uses Replan again. The final stack succeeds.
- [Aligned release followed by a failed retreat](videos/missed-15-rule.mp4). Red rests on green after the fingers open and falls during the move home.
- [Off-center release, Quick Fix](videos/missed-14-rule-d9-quick_fix.mp4). At the matched release, the local continuation opens the gripper and moves home with the cubes about 4.8 cm apart horizontally.

These are full-episode simulator replays. Captions identify the choices and briefly pause at planning turns. Playback omits the original inference waits. The [video recorder](../videos/record_targeted.py) reads saved replies by request hash and verifies the decision and perception records and final outcome against each original episode.

## What the planners received

This section describes the prompts that generated the saved trajectories. The [updated three-way comparison](../feedback_checkpoint/index.html) shows the revised prompts at the same missed lift.

At the matched missed lift on layout 13, both reconstructed requests matched their archived hashes. Quick Fix and Replan received the same current RGB image. Both also received the same initial image. The SHA-256 prefixes of the encoded image URLs were `a43c2e63340d5afd` (current) and `d9ed45edac42bfe7` (initial).

Native CaP-X makes a private copy of the reset prompt before appending the initial camera image. Later block feedback starts from the task prompt in a new observation. In this batch, the collector appended the initial image to the environment's shared task prompt, so it persisted alongside the current image on later turns. Replan still called the upstream feedback handler with the submitted source and current block's console output. An early interruption also identified the line and unexecuted tool. Quick Fix received the current program, cancelled call and arguments, executed motions and outcomes, gripper pose and camera-derived supervisor measurements. Its handoff omitted the block's console output and interruption line. These differences matter when comparing to a native baseline.

## Results

Six source episodes and eight alternative continuations finished with 47 distinct model responses. The source episodes stacked in 2/6 runs. Shifted layouts stacked in 1/3 and averaged 109.1 s from the initial observation. Reverse layouts stacked in 1/3 and averaged 128.7 s. Both means include failures.

Each row below starts with the same verified physical state, program and supervisor observation across all three actions. The values measure seconds from that decision to the common endpoint, including further interventions and automatic native feedback. One continuation was sampled per action per checkpoint.

| What the supervisor saw before opening the gripper | Continue | Quick Fix | Native Replan |
|---|---|---|---|
| Shifted layout 13, missed lift | [Failed, 125.9 s](stale-13-rule-d4-continue.json) | [Failed, 22.8 s](stale-13-rule.json) | [Stacked, 77.8 s](stale-13-rule-d4-replan.json) |
| Reverse layout 14, centers 4.8 cm apart horizontally | [Failed, 119.9 s](missed-14-rule.json) | [Failed, 118.6 s](missed-14-rule-d9-quick_fix.json) | [Failed, 196.0 s](missed-14-rule-d9-replan.json) |
| Reverse layout 15, centers 0.5 cm apart horizontally | [Failed, 3.8 s](missed-15-rule.json) | [Failed, 11.9 s](missed-15-rule-d8-quick_fix.json) | [Failed, 15.3 s](missed-15-rule-d8-replan.json) |
| Shifted layout 14, centers 1.1 cm apart horizontally | [Stacked, 4.1 s](stale-14-rule.json) | [Stacked, 10.4 s](stale-14-rule-d3-quick_fix.json) | [Stacked, 13.6 s](stale-14-rule-d3-replan.json) |

Across these four selected checkpoints, Continue stacked in 1/4 continuations, Quick Fix in 1/4 and Replan in 2/4. The two failure categories appeared on only one layout each. The two aligned releases provide controls on different layouts. The batch cannot establish a general success rate for the three actions.

On the missed lift, the first Replan made another attempt. The gripper again rose while neither cube followed. The supervisor observed that at decision 9, interrupted a second time with Replan, and finished with a confirmed stack. The competing immediate Quick Fix tried a fresh grasp and eventually received FINISH with the stack incomplete. At the 4.8 cm offset, Quick Fix returned only `open_gripper()` and `home_pose()`. It attempted no position correction.

On reverse layout 15, every choice executed the same two motions, open then home. A zero-call replay of the Continue arm reproduced its ten decision observations, sampled tool results and model responses. Immediately after opening, the physical evaluator confirmed the stack. During the move home, the cubes separated. At the endpoint their centers were 4.6 cm apart horizontally and at the same height. CaP-X returned FINISH. The failure happened during retreat. These [evaluator-only measurements](aligned-release-check.json) were excluded from the supervisor observations and model requests.

Counting each shared prefix once gives 210 additional training transitions, with 198 Continue, six Quick Fix and six Replan. Together with the [first training batch](../collection_results/README.md), there are 422 transitions on six training layout seeds (397 Continue, 11 Quick Fix, 14 Replan). The supervisor has not been fitted. For a first offline fit, keep layout groups intact and compare to Continue and the simple rule on separate validation layouts. Evaluate Quick Fix as a candidate action even though these matched full episodes have yet to demonstrate a success-and-time advantage for it.

## Setup

The experiment uses the [same two-cube task, simulator, model settings and endpoint](../collection_results/README.md#collection-protocol). We use training seeds 13, 14 and 15, with one shifted-target and one reverse-stack episode per seed. The simple rule continues by default, tries Quick Fix on its first warning and calls native Replan on subsequent warnings. A program exit or crash automatically asks native CaP-X for feedback. The rule continues to supervise after a branch.

## How checkpoints are selected

The selector uses only observations available before a pending motion. It looks for three situations.

- **Missed lift.** Since the last observed gripper close, the gripper rose more than 6 cm while neither visible cube rose 2.5 cm. The next call is a move or an open.
- **Off-target placement.** The existing warning detects a low planned move away from green while red appears held. Alternatively, the gripper is about to open, both cubes are visible, and their horizontal center separation is at least 3.5 cm.
- **Aligned release.** The gripper is about to open, both cubes are visible, and their horizontal center separation is at most 2 cm.

For both release categories, red must be 2–10 cm above green and horizontally within 4 cm of the gripper. These are camera-based screens. Each label describes what can be seen at the decision, independent of how the episode eventually ends.

Selection takes an initial checkpoint in each available category, then a second from a different seed when possible. Within a category it favors the least represented seed, then the earliest simulator step. The three actions share the initial plan, executed prefix, physical state and observation at the fork. The parent episode supplies one outcome. The other two actions run with fresh model answers and subsequent perception samples. A selected checkpoint receives one continuation per action.

## Reproducibility

Use the [simulator environment](../README.md) with the fresh-camera patch, checkpoint IK, SAM3 and Contact-GraspNet seeded once with 1. Run serially on CaP-X `53e9966d7a8e2fa7494676772bccc35280f5c0ed` and robosuite `97292732ed909ac3ae116579fb768607034a4dbd`. Both episodes for a seed are training data. The reserved validation and test ranges remain unused. The persistent bank limits this batch to 60 calls total.

Run `python -m experiments.supervisor.targeted parents --limit 60`, then `python -m experiments.supervisor.targeted branches --limit 60`. The latter writes [the selection manifest](selection.json). Run `python -m experiments.supervisor.collection_summary --targeted` to validate the completed episodes, shared prefixes, action counts, final physical rewards and timing. For training, use each parent once and only the suffix starting at the fork for each alternative. Full-episode time includes initial planning. Time from a checkpoint includes the chosen action, execution and any subsequent planning through the endpoint.
