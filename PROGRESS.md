# Progress

- **CaP-X baseline.** Reproduced successful Franka cube stacking with one generated program; saved the rollout and run command.
- **Baseline setup.** CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed`; local reset fix seeds cube placement. Seed-1 rollout saved under CaP-X's `outputs/google_gemini-3.1-pro-preview/baseline_step1_seeded/`.
- **Cube disturbance.** Added a seeded, policy-independent 6 cm displacement of the green cube at 3 simulation seconds; verified it in a standalone video demo.
- **Multi-turn recovery.** Ran static and disturbed cube stacking with visual feedback. The static trial succeeded without regeneration; the disturbed trial recovered with one regeneration. The disturbed single-generation trial failed.

- **Plan revised: scenarios before supervision.** Step 2 is to brainstorm and create 2–3 additional scenarios, each with a Python file and YAML configuration following the disturbed-cube example. Scenario choices are recorded below. Supervisor-interface work is now Step 3; the superseded `STEP2_PLAN.md` was removed.

- **Step 2 brainstorming.** Shortlisted dependency-aware cube restacking, constrained rearrangement with a temporary buffer, and multi-object sorting with recoverable disturbances. These are proposals, not selected scenarios; pilot whether fast and deep planning actually differ before committing. The installed CaP-X checkout already provides a two-cube restacking environment.

- **Scenario preference clarified.** Prioritize existing CaP-X tasks. Verified local implementations/configurations for two-cube restacking, nut assembly, and spill wiping. Three-cube towers, buffer rearrangement, sorting, and added disturbances require custom work. LIBERO integration exists but has separate dependencies and has not been validated in our setup.

- **Step 2 scenarios selected.** Use existing two-cube restacking and nut assembly, then build four-cube rearrangement with one temporary buffer. The short handoff plan is in `plans/step2_scenarios.md`; no new scenarios have been run yet.

Next: follow `plans/step2_scenarios.md`, starting with an existing restacking demonstration; explain, validate, and review each checkpoint before advancing.
