# Before the placement move

One attempt per action per eligible layout. Success is the physical stack at the native endpoint. Mean seconds start when the checkpoint observation is ready and include failed attempts, all remaining motion, perception, inference and automatic feedback.

| Condition | Initial choice | Stacked | Mean seconds | Mean automatic feedback seconds | Automatic feedback turns |
|---|---|---:|---:|---:|---:|
| Ordinary | Continue | 3/3 | 20.1 | 16.4 | 4 |
| Ordinary | Quick Fix | 0/3 | 114.9 | 75.5 | 8 |
| Ordinary | Replan | 2/3 | 87.9 | 39.9 | 6 |
| Shifted | Continue | 1/3 | 124.6 | 100.2 | 12 |
| Shifted | Quick Fix | 2/3 | 128.0 | 88.4 | 10 |
| Shifted | Replan | 3/3 | 70.5 | 17.6 | 5 |

## Individual continuations

| Layout | Condition | Continue | Quick Fix | Replan |
|---|---|---|---|---|
| 8 | Ordinary | [Stacked, 7.0 s](ordinary-8-continue-d3-continue.json) | [Failed, 189.2 s](ordinary-8-continue-d3-quick_fix.json) | [Failed, 179.2 s](ordinary-8-continue-d3-replan.json) |
| 8 | Shifted | [Stacked, 124.4 s](stale-8-continue-d3-continue.json) | [Failed, 247.7 s](stale-8-continue-d3-quick_fix.json) | [Stacked, 107.9 s](stale-8-continue-d3-replan.json) |
| 29 | Ordinary | [Stacked, 5.8 s](ordinary-29-continue-d3-continue.json) | [Failed, 24.3 s](ordinary-29-continue-d3-quick_fix.json) | [Stacked, 45.7 s](ordinary-29-continue-d3-replan.json) |
| 29 | Shifted | [Failed, 190.6 s](stale-29-continue-d3-continue.json) | [Stacked, 73.5 s](stale-29-continue-d3-quick_fix.json) | [Stacked, 61.1 s](stale-29-continue-d3-replan.json) |
| 32 | Ordinary | [Stacked, 47.4 s](ordinary-32-continue-d3-continue.json) | [Failed, 131.1 s](ordinary-32-continue-d3-quick_fix.json) | [Stacked, 38.7 s](ordinary-32-continue-d3-replan.json) |
| 32 | Shifted | [Failed, 58.7 s](stale-32-continue-d3-continue.json) | [Stacked, 62.6 s](stale-32-continue-d3-quick_fix.json) | [Stacked, 42.5 s](stale-32-continue-d3-replan.json) |

## What was held constant

All trials use the same unedited [native initial program](../opportunity_results/stale-8.json) originally generated for training layout 8. It measures both cubes, samples a grasp on red, closes the fingers and computes the placement from the cached green position and grasp offset. Each ordinary/shifted pair shares the layout, pre-shift perception samples and pending movement. Training seed 8 reuses its archived prefix measurements. Subsequent layouts have fresh measurements. At decision 3 the hand still holds red. The three actions within a condition match in simulator state and supervisor observation. All later pending calls use Continue. Native feedback follows block exits and errors until FINISH, the block limit or the simulator horizon.

Before requesting any model responses we screened layout 8 followed by training seeds from 28 upwards. Both conditions must have a physical grasp, visible green before and after the close, and at least 4 cm of horizontal hand travel pending. Camera-estimated green displacement and projected placement error must be at most 2 and 2.5 cm for the control, respectively, and each at least 3.5 cm for the shift. The evaluator projects the held cube's XY position using the commanded hand translation. These checks select layouts and are never sent to the planners. This estimates recovery conditional on a held cube and a cached placement target.

Screened 6 layout pairs, used 3 and obtained 57 new model responses. [Screening record](selection.json) · [Trial measurements](summary.json) · [Experiment driver](../early_placement.py) · [Simulator and model setup](../targeted_results/README.md#setup)

## Reproduction

Use CaP-X revision `53e9966d7a8e2fa7494676772bccc35280f5c0ed` with the project camera patch, robosuite revision `97292732ed909ac3ae116579fb768607034a4dbd`, the checkpoint IK service, SAM3, and Contact-GraspNet seeded once with 1. Run serially from the CaP-X checkout. Quick Fix uses low effort and Replan uses the native client defaults. Initial code and prefix replay are outside the reported clock. The selection, generation bank and per-trial tapes are saved so that the original sampled grasps and model responses can be inspected.

```bash
python -m experiments.supervisor.early_placement screen
python -m experiments.supervisor.early_placement run --limit 72
python -m experiments.supervisor.early_placement summary
```
