# Continue, Quick Fix and Replan on saved checkpoints

The shifted-placement checkpoint pauses just before the arm carries the held red cube toward the green cube's old position, 6 cm from its new position. The missed-grasp checkpoint pauses during reverse stacking. The gripper has lifted after closing 9 cm off target, with green still sitting on red. Both use the saved [Step 5 training fixtures](../pilot_results/). Each condition has two layouts with three attempts per action per layout.

Continue resumes the interrupted Python frame. Quick Fix asks Gemini for the smallest local repair to the remaining code at low effort. Replan uses CaP-X's visual-feedback prompt builder and native `REGENERATE` / `FINISH` parser in a pre-motion adapter that explicitly requests medium effort. Both planners see the same fresh image, structured supervisor observation, interrupted program, pending arguments, measured gripper pose and executed motions. Neither receives the evaluator's success flag. Success requires the simulator to register a released red-on-green stack.

The timer starts at the decision, after reconstructing the common prefix. It includes the measured model request once, perception calls, robot actions and local execution overhead. All later pending calls receive Continue. Each trial ends at physical success, first unfinished program exit, native FINISH, or the simulator's 1,500-control-step limit. There is no wall deadline. The initial scripted prefix precedes the timer. The [generation records](generations/) contain individual response IDs, raw replies, efforts, prompt digests and request latencies.

OpenRouter reported **$0.605608** for the 24 generations, including $0.218706 for Quick Fix and $0.386902 for Replan. [Per-request charges](billing.json)

## Results

Each timing column is a median in seconds. Total time includes failures. Successful time uses only completed stacks. The layout column gives success counts out of three on layouts 1 and 2, respectively.

| Checkpoint | Action | Success | By layout | Model time | Total time | Successful time |
|---|---|---:|---|---:|---:|---:|
| Shifted placement | Continue | 0/6 | 0, 0 | 0.0 | 0.6 | — |
| Shifted placement | Quick Fix | 6/6 | 3, 3 | 8.4 | 13.2 | 13.2 |
| Shifted placement | Replan | 3/6 | 1, 2 | 13.6 | 23.4 | 16.2 |
| Missed grasp | Continue | 0/6 | 0, 0 | 0.0 | 2.2 | — |
| Missed grasp | Quick Fix | 2/6 | 1, 1 | 13.9 | 25.7 | 22.9 |
| Missed grasp | Replan | 3/6 | 2, 1 | 30.8 | 38.0 | 45.6 |

On the shift, all three failed Replans requested a fresh grasp pose for the red cube while it was already held. The grasp sampler returned an empty set of candidates. [One failed Replan](generations/stale-1-0-replan.json) · [Paired successful Quick Fix](generations/stale-1-0-quick_fix.json)

On the miss, two Replan responses on layout 2 supplied Python but omitted the required `REGENERATE` marker. The native parser treated each as finished, so neither program executed. One other Replan ran to an unfinished exit. Four Quick Fix programs also ran to an unfinished exit. The successful Quick Fix and Replan trials demonstrate physical recovery with both actions. This comparison covers two engineered training layouts. [Unexecuted response](generations/missed-2-0-replan.json) · [Successful Replan](generations/missed-2-2-replan.json) · [Successful Quick Fix](generations/missed-1-2-quick_fix.json)

For the project's expected reward, use mean time over successes and failures. Recomputing from all six rows per action, shifted-placement mean remaining times were 0.57 s for Continue, 13.73 s for Quick Fix and 24.53 s for Replan. Missed-grasp means were 2.20 s, 24.58 s and 38.26 s, respectively. Quick Fix beat Replan on both measures for the shift. For the miss, Replan gained one success in six and took an extra 13.68 s on average. Its estimated reward exceeds Quick Fix's if the penalty per second is below 0.0122 in units of one successful stack. This threshold describes the archived one-intervention sample, collected before native task-prompt alignment. Repeated supervisor decisions can change both eventual success and time.

## Audit of the Replan baseline

The 24 saved requests matched their recorded prompt hashes. Quick Fix and Replan received identical camera pixels and checkpoint data in each of the four comparisons. The scores measure one intervention with each action package. They combine the effects of the instructions, reasoning effort and response handling.

The fixture constructed the task from its Python class defaults. The native multiturn YAML supplies a different task instruction. In particular, the fixture's shifted-placement prompt specifically told both planners to reuse the grasp quaternion from `sample_grasp_pose`. The grasp in the saved prefix used a literal rotation. That rotation was available in the motion history. Each failed Replan discarded the sampler's position result and used only its rotation. The YAML omits this extra placement rule, although the shared tool documentation still discusses grasp orientation.

The adapter also starts a fresh Python frame after interruption. Native CaP-X preserves Python variables between blocks and includes real console output. Our adapter sends the interrupted source and executed motions. It supplies empty stdout and explicitly requests medium reasoning effort. The pinned native Gemini client omits the effort field. Our measured Replan is an adaptation of that feedback turn. A direct native-equivalence check should compare the outbound request and available execution state before collecting more samples.

Five diagnostic replays used the original response IDs and verified the checkpoint state and prompt hash again. For the three shifted-placement failures, replacing only the red-cube grasp lookup with the orientation from the preceding lift produced **three successful stacks in three replays**. For the two missed-grasp format failures, adding only the missing `REGENERATE` marker allowed both programs to execute. **Both ended with the stack unfinished** in one replay each. The grasp service was freshly seeded and can produce different proposals on other runs. These are targeted changes to saved replies. The policy scores above use the original replies. To reproduce the five checks under the same service setup, run `"$CAPX_PYTHON" -m experiments.supervisor.audit_replan`. [Replay code](../audit_replan.py)

## Reproduce

Use the [local environment and CaP-X revisions](../README.md) with the [fresh-camera patch](../capx-camera.patch). For these archived states, launch IK with `"$CAPX_PYTHON" -m experiments.supervisor.checkpoint_ik`. This fixes the upstream numerical solver's term order to the order recorded in the original Step 5 IK logs. Launch SAM3 and seed the Contact-GraspNet process once with Python, NumPy and torch seed 1. Camera and physics checks must match for each branch. Grasp proposals can vary across service runs.

The four JSON files here contain one row per trial. From the CaP-X working directory, verify the recorded counts, states, response IDs and timing charges with:

```bash
archive=/workspace/LLM-robot-adaptive-reasoning/experiments/supervisor/action_results
"$CAPX_PYTHON" -m experiments.supervisor.action_pilot summary "$archive"
```

For a new local replay, use an empty output directory, copy the saved generations and run both phases in the recorded order. Requests to Gemini are unnecessary for replay.

```bash
replay_dir=$(mktemp -d)
cp -r "$archive/generations" "$replay_dir/"
"$CAPX_PYTHON" -m experiments.supervisor.action_pilot continue "$replay_dir" --archived-prompt
"$CAPX_PYTHON" -m experiments.supervisor.action_pilot run "$replay_dir" --archived-prompt
"$CAPX_PYTHON" -m experiments.supervisor.action_pilot summary "$replay_dir"
```

The original collection used the `prepare` and `sample` phases with a common `--scratch` directory. Two concurrent requests sampled Gemini 3.1 Pro Preview with temperature 1 and a 20,480-token limit. Twelve low and twelve medium calls were independently reserved, with automatic proxy retries disabled. The model service and local simulation overlapped. Replaying a saved response verifies its prompt digest and charges its original latency.
