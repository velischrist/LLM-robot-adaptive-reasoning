# When should the robot think again?

Can a supervisor improve stacking success or save total time by interrupting a running robot program for a native CaP-X Replan?

## One goal, two conditions

A simulated Franka arm must place red on green and release it. Both conditions use the same CaP-X Python, camera tools and motion calls.

| Condition | Setup | Decision we want to study |
|---|---|---|
| Ordinary stack | Both cubes start on the table. | Can a good program finish without extra planner calls? |
| Moved target | Use the same starting layout. Move green horizontally by 6 cm once, at 3 simulation seconds after settling. | Does the pending placement still point to the old target, or has the program already corrected it? |

The displacement is a position edit. Simulation time pauses during inference. Vary its direction across layouts. Give each condition equal weight in the main comparison and report results separately. Spill wiping is a possible later test of whether the supervisor can leave a useful loop running. [Cube disturbance](experiments/cube_disturbance/README.md) · [Restacking](experiments/restacking/README.md)

## When the supervisor acts

Native CaP-X asks the model for feedback after a Python block. Our proposed hook pauses **just before a public motion or gripper call runs**, after Python evaluates its arguments. This also works for a call inside a loop. Perception, arithmetic, and branches run normally. The boundary resembles the approach, tool action, and exit stages used in industrial palletizing. [Universal Robots manual](https://www.universal-robots.com/manuals/EN/HTML/SW5_23/Content/prod-usr-man/software/PolyScope/content/Template/new_pallet_en.htm)

| Choice | What happens |
|---|---|
| **Continue** | Execute the pending call. The same Python program resumes with its variables and loop position. No planner call. |
| **Replan** | Interrupt before dispatch and call CaP-X's native feedback handler. It captures the current image, queries Gemini with the task's feedback prompt and parses the reply. A regeneration can reuse the interrupted program's module variables. The pinned native Gemini client leaves reasoning effort unspecified. |

Native Replan sees the task, submitted code, one current image, the current block's console output and a notice identifying the cancelled call and its line. The first replacement motion runs, then supervision resumes. [Captured requests](experiments/supervisor/feedback_checkpoint/index.html)

In full episodes, a normal block exit (including a physical stack) or an uncaught Python error automatically invokes native CaP-X feedback while the episode is active. FINISH stops execution. REGENERATE supplies another block. The simulator scores the physical stack at the endpoint. On regeneration, the first proposed motion is eligible for supervision because there was no pending motion at exit. Log the feedback turn and its elapsed time. The interval belongs to the preceding supervisor transition, or to the predecision time if no supervisor decision has occurred.

Use the same native initial response within each layout and repeat, including its original inference time in each arm. Gemini 3.1 Pro Preview uses the pinned native client settings, temperature 1.0 and a 20,480-token limit.

## What the supervisor knows

This is a POMDP. The true state includes the physical scene, contacts, running program, and any pending disturbance. The supervisor gets a short numeric summary of what it has seen, called `z`.

| Input | What goes into it |
|---|---|
| Pending call | Tool category plus its resolved arguments. For `goto_pose`, use XYZ, orientation, and approach height. Mark unused fields for gripper calls. Two moves to different targets must look different. |
| Scene | Camera-estimated cube positions, visibility and age of each estimate, gripper position, orientation, and opening. Express positions in the robot base frame. |
| Short history | Previous robot call and arguments, its reported outcome, previous supervisor choice, and changes in cube and gripper positions since the previous checkpoint. Mark missing measurements as unknown. |

For example, if red and the gripper rose together during a lift, that is evidence that the grasp held. A gripper command returning normally is weaker evidence. Only the evaluator uses true cube poses, contact state, disturbance settings, and the success flag. The supervisor has no remaining-time or call-budget input.

Compare fitted Q-learning, QMDP and FIB on the same native-program transitions and public observation history. The model-based methods share one learned transition and observation model. For each choice, estimate future success reward minus time cost. [Training and ablation protocol](IMPLEMENTATION_PLAN.md#3-compare-three-cs238-supervisors-on-the-same-trajectories) Give +1 once on physical success at the endpoint and charge `λ × Δt / t_ref` for the seconds each transition takes. Use undiscounted returns and fix the reference duration from the training pilot. The simulator horizon and native block limit bound stuck trials.

## What we compare

- **Native CaP-X** is the existing block-level reference.
- **Simple rule** continues by default and invokes native Replan before a move that appears to carry red towards green's old position. The camera rule uses public measurements. [Pilot protocol](experiments/supervisor/binary_results/PROTOCOL.md)
- **Learned supervisor** gets the same observations and actions as the fixed policies. Train at several time penalties to compare success against speed.

## Earlier three-action pilots

1. Force continue and replay a known program, including a loop. Check its calls, arguments, and result against uninterrupted execution. Then intercept a placement and verify that the old call never runs and the replacement starts from the same robot state.
2. Save training checkpoints from ordinary motion, a stale placement, a corrected placement and a missed grasp during restacking. Restore the robot and pending program for each comparison. For the revised action test, try all three choices at the stale placement and missed grasp. Continue subsequent calls to measure each intervention through success or first program exit, with the simulator step limit in force.
3. Compare success and remaining wall time. Check whether a local repair is sufficient and when a full replan earns its additional latency.

Before Step 6, test the proposed tradeoff on matched training layouts with the aligned task prompt. Verify the same initial state, executed prefix, checkpoint state, pending call and current image for Quick Fix and Replan. A held cube with a stale destination tests a small correction. A missed grasp during reverse stacking tests a recovery that can require changing the remaining sequence. For each condition, report paired success differences and mean remaining wall time including failures. Replan earns its extra time over Quick Fix when its gain in success probability exceeds `(λ / t_ref) × extra mean seconds`. Compare Continue under the same reward. A separate effort-only comparison would hold the prompt, evidence and response handling fixed.

## How we measure

Split saved layouts into train, validation, and test before tuning. Keep ordinary and disturbed versions of each layout together. Use upstream random placement, save settled states, and verify replay. A trial ID alone does not reproduce placement. Pair policies within each condition on starting state, disturbance settings, and initial program. Record revisions, settings, seeds, and repeated runs in interleaved policy order.

Measure time from reset completion through the native endpoint, including final feedback even when the cubes stack earlier. Include initial planning, perception, model waits, supervisor decisions and robot execution once each. Charge a reused initial response its measured generation time. On held-out layouts, plot success rate against mean total episode time including failures. Show paired 95% intervals by resampling layouts, planner-call counts and time breakdowns. Compare frozen policies with the best baseline selected on validation for each time penalty.
