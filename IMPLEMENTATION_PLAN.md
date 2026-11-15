# Implementation plan

Build a supervisor that learns when to **continue**, **think fast**, or **think deeply**, maximizing task success while accounting for planning and execution time.

Scope: **CaP-X + Robosuite, simulated Franka manipulation**, starting with cube stacking and adding 2–3 more scenarios chosen in Step 2. Real-robot deployment is an optional extension after the core study.

Work through one numbered step at a time. At each checkpoint, explain the design, run a small demonstration, and review the result together before proceeding.

1. **Run the CaP-X baseline.** Confirm access to a Linux/CUDA machine, choose an LLM/API budget, and pin the CaP-X revision. Install only the Robosuite simulator family and reproduce one Franka cube-stacking episode using an existing configuration. **Checkpoint:** a saved rollout and reproducible run command.

   **Completed follow-up: test a cube disturbance.** Move the green cube once by 6 cm after 3 simulation seconds, independently of the policy. Run CaP-X with multi-turn visual feedback. **Checkpoint:** observe failure without replanning and recovery with one regeneration.

2. **Create additional simulation scenarios.** Brainstorm and choose 2–3 more scenarios to test. Implement each with a Python file and a YAML configuration, following the existing disturbed-cube example. Work on one scenario at a time. **Checkpoint:** demonstrate each scenario and review it together.

3. **Define the supervisor interface.** Expose checkpoints between robot primitives in CaP-X's generated programs; verify that execution can pause and resume. `continue` executes the next queued step; `fast` and `deep` regenerate the remaining plan with different reasoning budgets. Disable `continue` when no executable step remains. Use the same initial planning procedure for every policy. **Checkpoint:** manually exercise all three choices in cube stacking.

4. **Define observations, reward, and logging.** Begin with compact features: subtask, queued action, estimated object/gripper poses, grasp status, recent failures, observation confidence, and elapsed time. Maintain estimates and confidence from observation history as an approximate belief; keep simulator ground truth out of policy inputs. Log observations, decisions, durations, outcomes, and next observations. **Checkpoint:** inspect one complete trajectory together.

5. **Establish baselines.** Implement always-fast, always-deep, continue-when-possible, alternating fast/deep, and a simple error-threshold router. Measure actual planner latency and robot execution duration; include supervisor overhead and use one timing convention across policies. **Checkpoint:** a small success/time comparison before learning.

6. **Collect training trajectories.** Use the scenarios selected in Step 2, including normal execution and the agreed disturbance/recovery cases. Collect exploratory trajectories that cover all valid supervisor actions. Separate training, validation, and test seeds/configurations before tuning; use a small training pilot to estimate the rollout budget. **Checkpoint:** verify action coverage, representative failures, and separation of the data splits.

7. **Learn the supervisor.** Train a small neural Q-function with three outputs using replay, a target network, valid-action masking, and exploration. Use finite episodes and reward `r = success_on_this_transition - λ × Δt / t_ref`, with undiscounted returns (`γ = 1`) to match the proposal. Freeze `t_ref` from the baseline pilot; tune on validation episodes. **Checkpoint:** verify reward accounting and compare learned choices with the baselines.

8. **Evaluate the tradeoff.** Train policies for several λ values. Compare frozen policies on identical held-out scenario seeds, with repeated runs and uncertainty intervals. Plot success versus mean total episode time, including failed trials; report utility, planner-call counts, and time breakdowns. **Checkpoint:** determine whether learning improves the observed Pareto frontier and inspect failures.

9. **Package the project.** Produce reproducible experiment commands, plots, a short demo, and the course report with limitations and AI disclosure. Only then consider additional tasks beyond the selected scenarios, richer visual observations, or intervention during motion.

Framework: [CaP-X](https://github.com/capgym/cap-x), using its Robosuite cube-stacking configuration as the starting point.
