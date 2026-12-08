# Pre-motion supervisor checkpoint

The supervisor pauses after Python evaluates the arguments to `goto_pose`, `home_pose`, `open_gripper`, or `close_gripper`. Continue dispatches the call and returns its result to the waiting program. This preserves local variables, branches, and loop position. In full episodes the runner invokes native feedback when a block ends or crashes while the episode is active, including when a physical stack is present. The recorder logs an `automatic_replan` plan and its latency. Supervisor decision rows correspond to eligible pending calls.

Quick Fix starts a fresh Python frame and asks for a minimal repair at low effort. Replan calls the upstream `capx.envs.trial._handle_multi_turn_step` on the paused simulator. CaP-X renders the scene, builds its feedback messages, queries the model with its native settings and parses the decision. On regeneration, module variables remain available, the interrupted call stays cancelled and the next block runs under the motion hook. A native FINISH ends the branch. Physical success comes from the simulator.

Use `environment(case, seed)` from `pilot.py` to construct a cube fixture with the native multiturn task instructions and feedback template, then use `record_episode(env, initial_plan, policy)` for the integrated planner. [Compare the three current requests](feedback_checkpoint/index.html) or [inspect the automatic completion check](feedback_checkpoint/automatic-finish.json). The [earlier adapter comparison](request_comparison/README.md) includes the historical payloads and videos. The earlier Step 3–5 demonstrations below use the historical action definitions.

The entry point is `run_supervised(env, program, decide, replan)` in [hook.py](hook.py). Supply an already-reset cube environment, initial Python, a decision callback, and a replacement planner. Call it from a Python module with a guarded `if __name__ == "__main__"` entry point because the runner spawns a Python process. Perception tools run against the same simulator as the motion tools. The native block-level runner is also available for baseline comparisons.

## Reproduce the demonstration

In the CaP-X checkout, set the following in both terminals. The recorded run used the restored pilot environment on this host. A working CaP-X `.venv/bin/python` can also run the checkpoint.

```bash
cd /workspace/cap-x
CAPX_PYTHON=/tmp/capx-baseline-venv/bin/python
export PYTHONPATH="/workspace/LLM-robot-adaptive-reasoning:/workspace/cap-x"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export LD_LIBRARY_PATH="/tmp/capx-egl/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu
```

In the first terminal, start the local IK service. In the second, run the checkpoint.

```bash
# Terminal 1
"$CAPX_PYTHON" -m capx.serving.launch_pyroki_server

# Terminal 2
"$CAPX_PYTHON" -m experiments.supervisor.checkpoint --trace /tmp/step3-trace.json
"$CAPX_PYTHON" -m unittest -v experiments.supervisor.test_hook
```

## What the assertions check

The [recorded call trace](checkpoint_trace.json) contains the arguments and physical state digest at each dispatch, as well as the cancelled and replacement targets.

1. The native CaP-X `env.step` and forced-continue runs start from matching settled states. A two-iteration loop lifts red and moves it to the placement target. Independent taps at the actual Franka control functions compare all calls, resolved arguments, dispatch steps, and state digests. Both runs must finish with a released stack and matching final physics digests.
2. The disturbance moves green 6 cm after three simulation seconds. A scripted supervisor intercepts the placement aimed at the cached position. The trace must omit that call, show the corrected placement dispatched from the interruption state, and show that the release again required a decision. The simulator must report success.
3. Focused tests cover automatic feedback after an unfinished exit or uncaught error, its timing, and cancellation inside a `try/finally`.

For this mechanical check, fixed Python uses simulator-measured cube centers to supply reproducible grasp and placement targets. The replacement is scripted. State digests include simulation time, joint and cube positions and velocities, warm-start accelerations, controls, and CaP-X joint and gripper commands. These fixtures and digests belong to the demonstration. The inputs for learning will be defined in Step 4.

The upstream placement sampler uses its regular distribution. The fixture restores its PCG64 state (seed 1) before each reset, checks the resulting state, and resets the tool's IK cache. Disturbance seed is 0. The comparison uses simulation steps and state, with no inference latency measurement. The recorded environment used CaP-X `53e9966d7a8e2fa7494676772bccc35280f5c0ed`, robosuite `97292732ed909ac3ae116579fb768607034a4dbd`, Python 3.10.22, MuJoCo 3.5.0, NumPy 1.26.4, and JAX 0.4.29.

## Live Gemini replanning

Both plans completed the released stack from the interrupted placement at control step 128. Fast took 8.53 s to return its program and went directly to the new placement. Deep took 34.88 s and commanded an extra lift before the same placement. Both programs measured green and red with `get_object_pose`. Their placement target was 1.15 cm from green's horizontal center in the simulator. The next supervised call was the release for fast and the placement for deep. [Fast program](live_results/fast.json) · [Fast replay](live_results/fast_replay.json) · [Deep program](live_results/deep.json) · [Deep replay](live_results/deep_replay.json)

[gemini.py](gemini.py) supplies `replacement_planner(env._full_prompt)` as the fourth argument to `run_supervised`. The same adapter's `generate(initial_messages)` requests medium effort for an initial program. The native CaP-X launcher still uses its upstream client. To check the actual JSON leaving the CaP-X proxy for all three efforts without a paid request, run `"$CAPX_PYTHON" -m unittest -v experiments.supervisor.test_gemini`.

The live checkpoint starts with the same scripted grasp and lift as the mechanical replay. For each effort, it captures the pending call, old program, history, camera image, and gripper measurement at the stale placement. It compares the physics-state digest and the hash of the complete messages, including the PNG, before submitting the second request. The recorded generation time is wall time from starting the local proxy request to receiving the full response, including network and provider waits.

Use the two-terminal setup above for IK and the simulator. The replay also uses the native CaP-X SAM3 and Contact-GraspNet services on ports 8114 and 8115. Start them in separate terminals with `"$CAPX_PYTHON" -m capx.serving.launch_sam3_server` and `"$CAPX_PYTHON" -m capx.serving.launch_contact_graspnet_server`.

To replay saved answers without inference, run the following from the CaP-X checkout. The command reconstructs each original request, verifies its hash and the simulator state, and executes the saved Python. The evaluator records each motion before dispatch and checks the native stacking success condition.

```bash
mkdir -p /tmp/step3-saved-answers
cp /workspace/LLM-robot-adaptive-reasoning/experiments/supervisor/live_results/{fast,deep}.json /tmp/step3-saved-answers/
"$CAPX_PYTHON" -m experiments.supervisor.live_replay replay /tmp/step3-saved-answers
```

To generate a new pair of answers, start the [CaP-X OpenRouter proxy](../../CAPX_GUIDE.md) on port 8110 and use `generate` with a fresh output directory. This makes two paid model requests. Each generated answer is saved before replay so a simulator retry can reuse it. Results are one pair on a single layout.

## Step 4 trajectory

The [ordinary-stack walkthrough](step4_trace.json) reached success after six continue decisions. The policy saw the resolved pending call, fresh red and green RGB-D position estimates, finger-center pose and normalized finger opening, previous call and outcome, previous choice, and changes since the preceding decision. The decision callback receives only this record. The example uses a fixed continue policy for pending calls.

XYZ positions are in metres in the robot base frame. Gripper orientation is the measured robosuite grip-site orientation in WXYZ order. Opening is first-finger travel divided by 0.04 m. Cube positions are estimates from visible surfaces. The estimator selects the largest connected color component with at least 16 valid depth pixels per cube, projects its points through the camera calibration, and takes the midpoint of the 5th and 95th percentiles on each base-frame axis. A missed detection retains the last valid position and its age in wall seconds. Before the first detection the estimate and age are null. A displacement requires visibility in both consecutive observations. Gripper calls mask the unused pose arguments. See [observation.py](observation.py).

The first decision was ready at 48.363 charged seconds. Six transitions then took 0.304, 0.503, 0.303, 0.212, 0.409, and 0.276 s, rounded. Before the lift, the finger opening had decreased from 0.990 to 0.594. At the following placement decision, red had risen 14.5 cm and the gripper 14.6 cm while green's estimated height stayed steady. The evaluator registered success after release.

The measured replay took 9.299109 s. The initial Python came from the first generation of the December 4 disturbed-stack pilot on a different starting layout. Its measured 41.07 s request was charged once, giving 50.369109 s total. The original CLI selected medium effort, but that client omitted the field from the outgoing Gemini request. This example made no model requests. The source program, original generation log location, and settings are in the trace.

`timing.events` partitions the charged clock from the first observation request after reset to the first terminal check. Raw timestamps are integer nanoseconds. Each event belongs to one category. Robot time includes IK waits and blocking simulator control. Runner time includes Python, process startup, IPC, evaluator checks, and bookkeeping. Initialization before reset and cleanup after the terminal check are outside the clock. Each transition starts when its observation is ready and ends when the next observation is ready or the episode terminates. `next_observation_index` addresses the zero-based decision array; null means terminal. `predecision_ns` accounts for the complete prefix before choice zero. Category totals and prefix plus transition durations both equal the charged total exactly. See [trajectory.py](trajectory.py).

To reproduce, use the CaP-X environment and local IK and SAM3 services described above. For this run Contact-GraspNet's first request used a service started with the following command. The IK and SAM3 services had already processed a preliminary run, so compilation and service warm-up can affect repeat timings.

```bash
"$CAPX_PYTHON" -c 'import numpy as np, random, torch; from capx.serving.launch_contact_graspnet_server import main; random.seed(1); np.random.seed(1); torch.manual_seed(1); main()'
# In the simulator terminal, from the CaP-X checkout
"$CAPX_PYTHON" -m experiments.supervisor.walkthrough --output /tmp/step4_trace.json
"$CAPX_PYTHON" -m unittest -v experiments.supervisor.test_trajectory
```

The run used the dependency versions above, Contact-GraspNet `da3dcfb2f53e43b186083ee4a9d1e232f73efc98`, SAM3 `6fe87d64a5beb9084923d7a9e002741178635b09`, and the ordinary upstream layout sampler with PCG64 reset to seed 1. This is a development layout. The comparative pilot and split assignment are later checkpoints.

## Step 5 matched replanning pilot

See the [Step 5 results and reproduction commands](STEP5.md) for the comparison across ordinary, stale, already-corrected, and missed-grasp checkpoints.
