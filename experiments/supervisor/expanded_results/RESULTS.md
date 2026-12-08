# Expanded independent supervisor test

On 32 paired test cases across 16 new native programs, the stale-target supervisor stacked in 20/32 at 125.3 full seconds on average. Native CaP-X stacked in 19/32 at 134.7 seconds. The paired time change was -9.4 seconds (95% layout-bootstrap interval -21.2 to -0.4). There were 3 early calls, 1 rescue and 0 lost native successes. The fitted actions reproduced the hand-specified prior on all four events.

On shifted layout 233, CaP-X read green's position before closing on red and later used that saved position to compute its placement. At decision four the camera estimated green had shifted 5.9 cm. The pending carry projected red 2.1 cm from the old target and 7.6 cm from the new one. Native ended without a stack at 214.3 s. Early native feedback ended with a stack at 87.7 s. The other two early calls preserved success and reduced episode time. [Native program and timing](stale-233-native.json) · [Early replan and physical endpoint](stale-233-revised.json)

The revised policy was frozen after 100 new training reservations. The prospective test scheduled 16 new layouts and 32 cases per policy. Both conditions on a given layout use the same initial CaP-X program. The primary comparison includes only layouts with both conditions complete for the policy and native. The machine-readable analysis reports all coverage.

| Policy | Stacked / paired cases | Mean full seconds | Early calls | Rescues / losses vs native | Δ seconds [95%] | Δ utility [95%] |
|---|---:|---:|---:|---:|---:|---:|
| Native CaP-X | 19/32 | 134.7 | 0 | 0 / 0 | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| Monitored Continue | 19/32 | 134.6 | 0 | 0 / 0 | -0.062 [-0.413, +0.258] | +0.000 [-0.000, +0.000] |
| Revised supervisor | 20/32 | 125.3 | 3 | 1 / 0 | -9.374 [-21.180, -0.364] | +0.038 [+0.000, +0.109] |
| Failure-risk supervisor (0.80) | 19/32 | 134.7 | 0 | 0 / 0 | +0.042 [-0.331, +0.402] | -0.000 [-0.000, +0.000] |
| Training-calibrated failure risk | 19/32 | 136.7 | 0 | 0 / 0 | +1.998 [+1.630, +2.334] | -0.001 [-0.002, -0.001] |
| Original fitted Q-learning | 20/32 | 154.3 | 13 | 2 / 1 | +19.631 [+4.587, +36.407] | +0.017 [-0.082, +0.118] |
| Fixed camera rule | 20/32 | 125.5 | 3 | 1 / 0 | -9.173 [-20.970, -0.121] | +0.038 [+0.000, +0.108] |

Positive time differences mean longer episodes. Intervals use 10,000 paired layout resamples. The utility awards one point for a final physical stack and subtracts 0.1 points per 138.29 full seconds. Each policy's mean time includes failures, feedback and initial planning.

## What training changed

| First observable event | Distinct programs | Mean Replan advantage | Prior | Frozen action | Supported by training |
|---|---:|---:|---|---|---|
| stale target | 5 | +0.404 | replan | replan | yes |
| retry aligned | 2 | -0.561 | continue | continue | no |
| retry miss | 3 | -0.373 | continue | continue | yes |
| retry occluded | 1 | -0.960 | continue | continue | no |

The fitted actions coincide with the prespecified prior for every event. Any held-out benefit of this revision is also achievable with those hand-specified actions.

The policy makes at most one discretionary decision. It uses its prior action for event types with insufficient paired evidence. A repeated carry is a public execution-history signal. Its occurrence does not establish that the previous grasp or placement failed.

## Revised-policy interventions

| Layout and condition | Event | Decision | Native endpoint / s | Revised endpoint / s |
|---|---|---:|---|---|
| [226 stale ](stale-226-revised.json) | stale_target | 4 | stacked, 145.4 | stacked, 111.1 |
| [233 stale ](stale-233-revised.json) | stale_target | 4 | failed, 214.3 | stacked, 87.7 |
| [234 stale ](stale-234-revised.json) | stale_target | 4 | stacked, 204.7 | stacked, 69.5 |

## Opportunities on the native trajectory

| First observable event | Held-out cases | Native failures |
|---|---:|---:|
| stale target | 3 | 1 |
| retry aligned | 14 | 8 |
| retry miss | 5 | 2 |
| retry occluded | 1 | 1 |
| no event | 9 | 1 |

The event definition reached 12 native failures in 32 paired cases. This bounds the number of possible additional stacks from this intervention schedule, even with perfect action selection. Whether Replan can actually rescue each eligible failure depends on the replacement program.

## Direct comparisons on shared layouts

| Revised supervisor versus | Paired cases | Rescues / losses | Δ seconds [95%] | Δ utility [95%] |
|---|---:|---:|---:|---:|
| Monitored Continue | 32 | 1 / 0 | -9.312 [-21.094, -0.173] | +0.038 [+0.000, +0.108] |
| Original fitted Q-learning | 32 | 2 / 2 | -29.005 [-45.874, -12.551] | +0.021 [-0.104, +0.147] |
| Fixed camera rule | 32 | 0 / 0 | -0.202 [-0.375, -0.025] | +0.000 [+0.000, +0.000] |

The generation bank contains 252 reservations and 252 archived responses. Primary test case completion was 32/32. See the [frozen protocol](PROTOCOL.md), [training pairs and policy](freeze.json), [paired analysis and coverage](analysis.json), and [original comparison](../sequential_results/RESULTS.md).

The [direct failure-prediction results](FAILURE_RESULTS.md) measure early alarms before native block exits. The [paired timing figure](held-out-tradeoff.png) shows the whole-episode changes and all three interventions. The [provenance audit](study-provenance.json) verifies the archived generations, matched controls and timing arithmetic.
