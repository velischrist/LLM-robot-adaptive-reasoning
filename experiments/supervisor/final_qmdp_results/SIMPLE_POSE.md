# Does QMDP need the placement projection?

The secondary offline policy replaces only the fourth field with matches, changed or unknown. It compares the last successful program read of the target cube with the current RGB-D estimate in the robot base frame. A horizontal gap of at least 3.5 cm counts as changed. Neither the pending motion's destination nor the projected position of red enters this field. At the eligible carries the target is green. The three other fields, support gate, reward and 0.025 margin are identical. Both models used the same 70 paths from 23 training programs and 196 transitions.

| Cohort | QMDP representation | Cases matched / total | Stacks on matches | Mean matched seconds | Cases interrupted | Early calls on matches |
|---|---|---:|---:|---:|---:|---:|
| validation | with projection | 6/6 | 4 | 123.9 | 0 | 0 |
| validation | pose agreement only | 6/6 | 4 | 123.9 | 0 | 0 |
| original_test | with projection | 12/12 | 8 | 140.2 | 1 | 1 |
| original_test | pose agreement only | 12/12 | 8 | 140.2 | 1 | 1 |
| expanded_test | with projection | 32/32 | 20 | 125.4 | 3 | 3 |
| expanded_test | pose agreement only | 32/32 | 20 | 125.4 | 3 | 3 |
| third_test | with projection | 8/8 | 6 | 90.1 | 0 | 0 |
| third_test | pose agreement only | 8/8 | 6 | 90.1 | 0 | 0 |
| fresh_common_cases | with projection | 12/12 | 8 | 147.9 | 3 | 3 |
| fresh_common_cases | pose agreement only | 12/12 | 8 | 147.9 | 3 | 3 |

The recorded intervention sequence is identical for the two encoders in 52 of 52 cases on previously examined tests. Times in this table are exact-path replay estimates on the first matching monitored arm. The prospective table reports the separately timed live arms, including their online overhead.

The recorded intervention sequence is identical for the two encoders in 12 of 12 cases on the fresh common test cases. Times in this table are exact-path replay estimates on the first matching monitored arm. The prospective table reports the separately timed live arms, including their online overhead.

The native green pose API took a median 1.36 seconds over 41 successful calls in fresh native training trajectories. We found 61 training carries with visible green and a native pose query at the identical simulator step and physical digest. 2 comparisons crossed the 3.5 cm threshold on that unchanged state. This measures estimator disagreement at those observed checkpoints. A same-API supervisor would require a separate native pose measurement at each decision and its latency would enter episode time.

[Frozen simple model](simple-pose-model.json) · [Pose measurement audit](pose-sensor-audit.json) · [Fresh replay](simple-pose-fresh.json) · [Prospective live comparison](RESULTS.md)
