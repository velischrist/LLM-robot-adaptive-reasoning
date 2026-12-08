# Close-triggered shift · discovery training batch

**First-carry screen: insufficient coverage.** The mean candidate ΔU across distinct programs was +0.081.

The batch reserved 60 fresh planner calls. 60 returned an archived response in 2018.7 cumulative service seconds. Full episode times include audit snapshots, initial planning and all feedback. Service latency is charged at its original value on replay.

Native endpoints are available for 6/8 scheduled layout-conditions. 6/6 completed native episodes reached a returned close. 5/6 completed monitored controls reached a first eligible carry, 5/5 of those saw both cubes and 3/5 obtained a valid green pose after close before that carry. Of those post-close readings, 0 updated a valid pre-close measurement. 3/3 completed shifted native episodes moved the target by at least 3.5 cm.

| Layout | Condition | Collection | Native endpoint and full s | Audit s | Close / first transport step | Shift cm | Green read between close and transport |
|---:|---|---|---|---:|---|---:|---|
| 60 | ordinary | control complete | stacked, 119.3 | 0.2 | 189 / 209 | 0.0 | yes |
| 60 | shifted | control complete | stacked, 177.8 | 0.2 | 189 / 209 | 6.0 | yes |
| 61 | ordinary | control complete | stacked, 169.8 | 0.2 | 186 / 207 | 0.0 | yes |
| 61 | shifted | control complete | failed, 86.4 | 0.1 | 186 / — | 6.0 | — |
| 62 | ordinary | control complete | failed, 296.0 | 0.3 | 109 / 109 | 0.0 | no |
| 62 | shifted | control complete | failed, 318.0 | 0.3 | 109 / 109 | 6.0 | no |
| 63 | ordinary | unseen | — | — | — / — | — | — |
| 63 | shifted | unseen | — | — | — / — | — | — |

Among the identifiable planned pairs, 9 are complete, 1 partial and 1 unseen. Later forks require an observed second carry on the first-Replan branch. Missing controls leave eligibility unknown.

| Layout | Condition | Carry | Draw | Decision¹ | Cue | Continue endpoint, remaining s | Replan endpoint, remaining s | ΔU |
|---:|---|---:|---:|---:|---|---|---|---:|
| 60 | ordinary | 1 | 1 | 5 | aligned | stacked, 78.6 | stacked, 72.9 | +0.004 |
| 60 | ordinary | 1 | 2 | 5 | aligned | stacked, 34.6 | stacked, 120.2 | -0.062 |
| 60 | shifted | 1 | 1 | 5 | aligned | stacked, 137.8 | stacked, 127.9 | +0.007 |
| 60 | shifted | 2 | 1 | 12 | projected miss | stacked, 53.2 | failed, 280.1 | -1.164 |
| 61 | ordinary | 1 | 1 | 5 | aligned | stacked, 122.1 | stacked, 81.6 | +0.029 |
| 61 | ordinary | 2 | 1 | 12 | aligned | stacked, 5.1 | stacked, 47.4 | -0.031 |
| 62 | ordinary | 1 | 1 | 4 | aligned | failed, 259.2 | failed, 205.0 | +0.039 |
| 62 | ordinary | 2 | 1 | 22 | aligned | failed, 104.8 | stacked, 78.5 | +1.019 |
| 62 | shifted | 1 | 1 | 4 | projected miss | failed, 280.8 | failed, 168.5 | +0.081 |
| 62 | shifted | 2 | 1 | 10 | projected miss | failed, 122.3 | — | partial |
| 62 | shifted | 1 | 2 | 4 | projected miss | — | — | unseen |

¹ One-based pre-motion decision number. Each complete pair shares the decision index, resolved pending command, physical state, image and observed cue. The JSON archive retains these witnesses, full times and automatic and early call counts for both branches.

The candidate class favored Replan on 1/1 distinct programs. The aligned controls favored Continue on 1/3 distinct programs. Occluded and second-carry decisions appear above as separate observations. ΔU is Replan minus Continue in terminal success minus 0.1 times the remaining-time difference divided by 138.29. The screen averages draws within forks, then conditions within each distinct native program, then programs equally.

| Initial program (layouts) | Aligned ΔU | Projected miss ΔU | Occluded ΔU |
|---|---:|---:|---:|
| `0fd530d185a4` (61) | +0.029 | — | — |
| `195661ed032b` (60) | -0.011 | — | — |
| `39fbfa233e6b` (62) | +0.039 | +0.081 | — |

Independent repeat pairs completed for 1/2 identified first candidate/control forks. Unfinished and unseen pairs contribute no outcome estimate. These are conditional training-fork comparisons on the close-triggered task. Learned-policy improvement requires independent replication and held-out full episodes.

[Preregistered sampling and criterion](../sequential_results/TASK_VARIANT.md) · [Raw summary](discovery-summary.json)
