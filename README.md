# Learning When to Replan in LLM-Controlled Robot Manipulation

A simulated Franka arm picks up a red cube to stack it on a green one. If green moves during pickup, the program may still carry red toward the old position. This Stanford CS238 project studies whether a supervisor can recognize that situation and call the CaP-X planner before the arm moves. The supervisor uses the pending motion, camera observations, and recent gripper actions. CaP-X also provides its usual feedback after a program block ends or raises an error.

[Final paper (PDF)](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Overleaf package](paper/neurips-2026-overleaf.zip)

## Results

Six layouts each contributed one ordinary stack and one stack with a 6 cm target shift. Success means red was still stacked on green at the endpoint. Mean time includes failures, the initial plan, and all subsequent planner waits.

| Policy | Physical stacks | Mean episode time | Early replans |
| --- | ---: | ---: | ---: |
| Native CaP-X | 8/12 | 121.4 s | 0 |
| QMDP | 8/12 | 111.7 s | 3 |
| FIB | 8/12 | 111.7 s | 3 |
| Fitted Q-learning | 7/12 | 116.7 s | 4 |

QMDP and FIB interrupted the same three shifted carries. Their mean saving was 9.6 seconds per episode. The paired 95% layout-bootstrap interval ranged from 21.9 seconds faster to 1.8 seconds slower. The team refined the recovery instructions on the three interrupted cases, so the paper reports a retrospective comparison. In the earlier prospective test, refitted QMDP also stacked 8/12 and averaged 147.8 seconds. [Paper results and remeasurement](experiments/supervisor/handoff_ablation_results/RESULTS.md#physical-remeasurement-of-the-other-nine-cases) · [Prospective test](experiments/supervisor/final_qmdp_results/RESULTS.md)

## Reproduce the paper table

From the repository root, using the Python environment for the pinned CaP-X checkout, run the following command. It matches each policy's decisions to recorded episodes and writes the 36 method-by-case records and their summary to the remeasured analysis file. It uses saved planner responses and makes no service calls.

```bash
python -m experiments.supervisor.handoff_ablation --remeasured
```

[Environment and camera patch](CAPX_GUIDE.md) · [Dependency revisions](experiments/supervisor/final_qmdp_results/study-provenance.json) · [Frozen training model](experiments/supervisor/final_qmdp_results/freeze.json) · [Evaluation protocol](experiments/supervisor/handoff_ablation_results/PROTOCOL.md) · [Remeasured analysis](experiments/supervisor/handoff_ablation_results/remeasured-analysis.json)

## Explore the project

- The [study design](EXPERIMENT_DESIGN.md) describes the task, observations, actions, and timing convention. The [supervisor demonstration](experiments/supervisor/README.md) shows where a running Python program can be interrupted.
- The [three interrupted carries](experiments/supervisor/carry_handoff_results/RESULTS.md) show how the revised recovery instructions changed the robot's actions. The [nine uninterrupted cases](experiments/supervisor/handoff_ablation_results/remeasured/summary.json) record the physical replay checks.
- The [project history](docs/project-history.md) links the exploratory Quick Fix and restacking studies, earlier evaluation cohorts, and their recorded trajectories.
