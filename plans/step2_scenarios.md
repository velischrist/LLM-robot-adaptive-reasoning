# Step 2: Additional simulation scenarios

Goal: prepare three scenarios for studying when a supervisor should continue, replan quickly, or reason more deeply. Stay within CaP-X + Robosuite with the simulated Franka; supervisor implementation belongs to Step 3.

Read `AGENTS.md`, `IMPLEMENTATION_PLAN.md`, `CAPX_GUIDE.md`, and `PROGRESS.md` before starting. CaP-X is at `/workspace/cap-x`.

**Work one scenario at a time. Explain each step and its purpose, validate it with a small demonstration, and review the result with the user before advancing.** Keep implementation choices flexible and reuse existing tasks and APIs wherever possible.

1. **Restacking (existing).** Run CaP-X’s two-cube restacking task: green starts on red; place red on green. Start with `env_configs/cube_restack/franka_robosuite_cube_restack_multiturn_vf.yaml`. Validate initialization, success detection, and an LLM rollout; inspect failures and recovery opportunities together.
2. **Nut assembly (existing).** Run the existing square-nut insertion task using `env_configs/nut_assembly/franka_robosuite_nut_assembly_multiturn_vf.yaml`. Validate the task and inspect whether failures are recoverable through replanning or primarily caused by control precision.
3. **Buffered cube rearrangement (custom).** Build a task with four colored cubes, four matching target regions, and one temporary buffer. Begin with occupied, mismatched targets that require an ordered sequence of moves. Reuse cube perception and manipulation APIs. Validate initialization, occupancy/success checks, and a complete solution before adding complexity. Then review a recoverable disturbance that can invalidate the remaining sequence; stacked initial arrangements are optional.

For each scenario, save a runnable YAML and any necessary Python adapter or custom environment under `experiments/`; reuse upstream implementations rather than duplicating them. Save a demo, exact run command, configuration, seeds, dependency revisions, and outcomes, and update `PROGRESS.md`.

Include undisturbed execution and review which disturbance variants are useful. Keep disturbance rules reproducible and independent of supervisor choices; record their timing convention and inference latency separately. Reserve separate training, validation, and test seeds/configurations before tuning. Treat benefits of fast versus deep planning as hypotheses for later evaluation.

Step 2 is complete when all three scenarios have been demonstrated and reviewed, with reproducible commands and documented limitations. Do not advance to Step 3 without that review.
