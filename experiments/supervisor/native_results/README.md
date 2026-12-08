# Quick Fix and native CaP-X Replan

This Step 5 comparison uses four new training layouts, generated with the upstream placement sampler and PCG64 seeds 3–6. Each layout supplies a shifted-placement checkpoint and a missed reverse-stack grasp. Each action gets two independently generated responses per checkpoint. The saved program and simulator history are identical up to the intervention. Layouts 1–2 from the earlier adapter pilot are outside this sample.

## Watch the replays

[Open the video gallery](videos/index.html) and choose a checkpoint, layout and attempt. Each clip starts with the shared approach and lift, pauses at the supervisor decision, and plays the saved Quick Fix on the left and native Replan on the right. Model waits are skipped. The wait and total times in the captions come from the original trials.

| Layout | Shifted placement | Missed grasp |
|---|---|---|
| 3 | [Attempt 1](videos/stale-3-attempt-1.mp4) · [Attempt 2](videos/stale-3-attempt-2.mp4) | [Attempt 1](videos/missed-3-attempt-1.mp4) · [Attempt 2](videos/missed-3-attempt-2.mp4) |
| 4 | [Attempt 1](videos/stale-4-attempt-1.mp4) · [Attempt 2](videos/stale-4-attempt-2.mp4) | [Attempt 1](videos/missed-4-attempt-1.mp4) · [Attempt 2](videos/missed-4-attempt-2.mp4) |
| 5 | [Attempt 1](videos/stale-5-attempt-1.mp4) · [Attempt 2](videos/stale-5-attempt-2.mp4) | [Attempt 1](videos/missed-5-attempt-1.mp4) · [Attempt 2](videos/missed-5-attempt-2.mp4) |
| 6 | [Attempt 1](videos/stale-6-attempt-1.mp4) · [Attempt 2](videos/stale-6-attempt-2.mp4) | [Attempt 1](videos/missed-6-attempt-1.mp4) · [Attempt 2](videos/missed-6-attempt-2.mp4) |

The original trials saved the model replies, checkpoint states, outcomes and timings. To film them, run `python -m experiments.supervisor.videos.record_native_pairs` in the same simulator environment with the local perception and IK services. Use a freshly seeded grasp service and the original trial order. The recorder verifies the checkpoint, request and response identifiers and refuses new model calls. The final caption describes the filmed result. [Replay records](videos/replays.json) · [Recorder](../videos/record_native_pairs.py)

## Results

The 32 authorized submissions yielded 32 distinct responses and 32 verified physical outcomes. All times are arithmetic means in seconds across the eight attempts in each row, including failures. Layout counts give successes out of two in seed order 3, 4, 5, 6.

| Checkpoint | Action | Success | By layout | Model time | Total from decision |
|---|---|---:|---|---:|---:|
| Shifted placement | Quick Fix | 7/8 | 2, 2, 1, 2 | 6.6 s | 11.0 s |
| Shifted placement | Native Replan | 8/8 | 2, 2, 2, 2 | 21.8 s | 24.4 s |
| Missed grasp | Quick Fix | 2/8 | 0, 0, 1, 1 | 10.9 s | 20.2 s |
| Missed grasp | Native Replan | 5/8 | 1, 2, 0, 2 | 72.6 s | 84.4 s |

The shifted Quick Fix failure tried to unpack `get_object_pose` into two values. All nine missed-grasp failures ended the generated program with the stack unfinished. The longest single model call was 150.9 s and produced a successful native Replan on missed-grasp layout 3. [Failed local repair](generations/stale-5-quick_fix-1.json) · [Successful restacking program](generations/missed-3-replan-1.json)

With one reward unit per stack, Replan gained 0.125 success probability for 13.40 extra seconds on shifted placements and 0.375 for 64.15 extra seconds on missed grasps. Under the pilot's single-intervention horizon, Quick Fix wins the shifted comparison for a time penalty above 0.00933 reward units per second. Replan wins the missed-grasp comparison below 0.00585. These ranges do not overlap. The estimated rankings use four training layouts and two draws per action per layout. Subsequent interventions can change the eventual cost of an unfinished program.

## What each action receives

Quick Fix requests a self-contained local repair from Gemini at low effort. Its input includes the previous code, pending arguments, executed motions, current gripper measurement, supervisor observation and current RGB image.

Replan calls the same `capx.envs.trial._handle_multi_turn_step` used by the headless CaP-X runner. The upstream function renders the image, builds the feedback prompt, calls its model client and parses the reply. Its inputs are the native task and tool instructions, submitted Python blocks, current-block stdout and stderr, and current RGB image. At a pre-motion interruption, stderr identifies the source line and the call that did not execute. The block's module variables survive into regenerated Python. The model can also return FINISH.

Both use Gemini 3.1 Pro Preview, temperature 1.0, and a 20,480-token limit. The pinned native Gemini client omits the reasoning-effort field. These trials compare complete planning methods with different inputs and instructions.

## Protocol and evidence

Each checkpoint occurs just after the lift. The shifted fixture verifies that red rose at least 10 cm and the pending placement is at least 4.5 cm from green. The missed-grasp fixture verifies that green remained above red and rose at most 2 cm. Every branch checks the saved initial and checkpoint physics digests, step count, program, resolved pending call and completed call history. Offline verification checks that native regeneration can use the original `quat` variable. Both requests must contain the same encoded current RGB frame. The simulator logs the exact disturbance separately.

Timing starts at the decision after the shared scripted prefix. It includes the model request, program perception, robot motion, supervisor checks and runner overhead. All subsequent motions receive Continue. Physical success requires a released red-on-green stack. The first unfinished exit, premature FINISH or simulator limit of 1,500 control steps ends an unsuccessful branch. There is no episode wall-time cutoff. Means include failures.

## Reproduce

Use the [simulator environment](../README.md) with the fresh-camera patch, checkpoint IK service, SAM3 and Contact-GraspNet seeded once with Python, NumPy and torch seed 1. The native feedback code is from CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed`. The two model calls at a given repeat run in alternating order across repetitions, conditions and layouts. Simulator branches are run serially.

Run `python -m experiments.supervisor.native_pilot verify DIRECTORY` to recreate and compare the offline requests. The `live` phase uses the verified request fingerprints, reserves each generation before sending, and reuses a saved reply on retry. A fresh live study uses up to 32 paid submissions. Use its own empty directory for independent samples. The `summary` phase validates the response IDs, checkpoint matches and timing charges from the saved data without querying the model. [Runner](../native_pilot.py) · [Checkpoints](checkpoints/) · [Request fingerprints](requests/) · [Model replies and inference durations](generations/) · [Outcomes](outcomes/)
