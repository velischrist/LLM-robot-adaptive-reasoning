# Progress

- **CaP-X baseline.** Reproduced successful Franka cube stacking with one generated program; saved the rollout and run command.
- **Baseline setup.** CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed`; local reset fix seeds cube placement. Seed-1 rollout saved under CaP-X's `outputs/google_gemini-3.1-pro-preview/baseline_step1_seeded/`.
- **Cube disturbance.** Added a seeded, policy-independent 6 cm displacement of the green cube at 3 simulation seconds; verified it in a standalone video demo.
- **Multi-turn recovery.** Ran static and disturbed cube stacking with visual feedback. The static trial succeeded without regeneration; the disturbed trial recovered with one regeneration. The disturbed single-generation trial failed.

Next: define the supervisor interface (Step 2).
