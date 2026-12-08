# Replan and native feedback at the shifted placement

This capture documents the earlier Replan adapter. The current supervisor calls the upstream feedback handler directly. See the [supervisor implementation](../README.md).

Layout 1, control step 128. The gripper has lifted red and the pending placement still points to green's old position. We intercepted both HTTP request bodies locally before transmission. The capture made zero model calls. [Read the requests side by side](requests-side-by-side.html) · [Replan JSON](replan.json) · [Native JSON](native.json) · [Readable request diff](request.diff) · [Shared camera frame](checkpoint.png)

| At the decision | Supervisor Replan | Native CaP-X feedback |
|---|---|---|
| Task and API instructions | Native shifted-stack YAML plus the Franka tool descriptions | Identical text, including the system message |
| Camera and requested output | One current 512 × 512 RGB image. Return `REGENERATE` with Python or `FINISH`. | Identical PNG bytes and response instructions |
| Why feedback happens | Interrupt before the second `goto_pose` in the loop. Its placement arguments have already been evaluated. | End of a Python block. To compare the exact state, we ended the block after the first loop iteration, the lift. |
| Execution history | Full interrupted program, explicitly cancelled call, all four resolved motions and their outcomes | Source of the executed block, including its loop and the added `break` |
| Current scene in text | Camera estimates and changes in red, green and the gripper. Green's estimated XY is (0.6171, −0.0331) m in the robot base frame. Pending XY is (0.6513, 0.0092) m. | The executed source contains the old placement coordinates. The current scene comes from the image. |
| Console | Empty stdout and stderr | Empty stdout and stderr |
| Python environment for the answer | New Python frame, with the cancelled program's variables discarded | The block's variables, including `quat`, remain available |
| Model settings in the HTTP body | Gemini 3.1 Pro Preview, temperature 1.0, maximum 20,480 tokens, explicit medium reasoning effort | Same model, temperature and token limit. The native client omits the effort field. |

The simulator writes the exact movement directly to a per-episode evaluator file. Both independent replays produced the same [experiment log](experiment-log.json). We checked both outgoing requests for the event fields, log path field, and exact numeric before/after positions and displacement components. All were absent. Both planners can see the moved cube. Replan can also compare its camera estimate with the planned target.

The capture used the pinned CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed`. The two independent replays matched the [archived fixture](../pilot_results/stale-1.json) at physics SHA-256 `321f67b1bc91f7092007892414df5769331d099c080127c92a285f8824aa2bf5`. The shared PNG SHA-256 is `fe6e52a9fe2029c22a7aa5508cd75229980d6349e63bb73157fcf008929b9b1e`. The native path used its YAML loader, headless fixture simulator mode, real block execution, feedback handler and Gemini client. The diff expands the supervisor JSON for readability and represents the shared image by its hash. The JSON files preserve both complete request bodies.

## Watch

- [The shared checkpoint, 4 seconds](shifted-checkpoint.mp4). The robot grasps red, green shifts, and the clip freezes at the frame both planners saw.
- [Quick Fix and Replan side by side, 5 seconds](../videos/shifted-placement-pair.mp4). These are replays of the **pre-alignment** Step 5 programs on the same checkpoint, layout 1, repeat 0. Quick Fix releases red on green. Replan's grasp lookup fails before it commands another motion. Both response IDs, checkpoint hashes and outcomes matched the original trials.
- [Missed grasp and recoveries, 59 seconds](../videos/missed-grasp-replanning.mp4). This earlier Fast/Deep pilot shows the first miss, then the saved Deep program with fresh perception at 0:40. The clips show motion and omit inference waits.

## Reproduce the capture

Start the checkpoint IK service using the [recorded environment](../action_results/README.md#reproduce). From a working directory containing the CaP-X package, run `"$CAPX_PYTHON" -m experiments.supervisor.compare_requests /tmp/request-comparison`. For the archived two-program video, also start SAM3 and the seeded grasp service, then run `"$CAPX_PYTHON" -m experiments.supervisor.videos.record_shifted_pair`. [Capture code](../compare_requests.py) · [Video replay code](../videos/record_shifted_pair.py)
