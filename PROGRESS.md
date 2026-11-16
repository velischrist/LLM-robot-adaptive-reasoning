# Progress

- Use upstream CaP-X tasks and YAMLs directly, without added placement seeding.
- Cube stacking succeeded; rollout and run commands saved.
- Added a 6 cm green-cube displacement at 3 simulation seconds. Multi-turn planning recovered; single-generation execution failed.
- Selected long-horizon tasks: existing spill wiping, LIBERO drawer insertion and closure, and LIBERO microwave loading and closure.
- Restacking demonstration succeeded with two regenerations.
- Nut assembly multi-turn pilot ran with upstream CaP-X and Molmo perception; failed after two regenerations and reached the episode limit. Run instructions are in `experiments/nut_assembly/README.md`.
- Spill wiping succeeded with one regeneration after a perception-service timeout. Run command is in `experiments/spill_wipe/README.md`.
- LIBERO drawer pilot ran with the existing single-camera perception option; failed after three regenerations and reached the episode limit. Bowl grasping did not succeed. Run commands are in `experiments/drawer/README.md`.

Next: Steps 1 and 2 are completed. Move on to Step 3. First, create a plan for the interface and fast/deep configurations before implementing them.
