# Matched continuations with the updated prompts

[Watch the 15 verified replays](videos/index.html). Each video starts with the shared episode prefix and pauses at the matched choice. Use the recorded seconds below for elapsed time including inference.

Seconds run from the selected decision to the native endpoint, including failures, all later interventions, robot execution, perception and automatic feedback. Success is the simulator's physical stack score at that endpoint.

| Checkpoint | First action | Successful | Mean seconds | Attempts in seconds (physical result) | Automatic feedback turns per attempt |
|---|---|---:|---:|---|---|
| Missed lift | Continue | 1/1 | 88.4 | [88.4 (stacked)](stale-13-rule-d4-continue-r1.json) | 3 |
| Missed lift | Quick Fix | 2/2 | 118.9 | [93.4 (stacked)](stale-13-rule-d4-quick_fix-r1.json), [144.5 (stacked)](stale-13-rule-d4-quick_fix-r2.json) | 2, 2 |
| Missed lift | Replan | 1/2 | 113.7 | [191.2 (failed)](stale-13-rule-d4-replan-r1.json), [36.1 (stacked)](stale-13-rule-d4-replan-r2.json) | 2, 1 |
| Off-target release | Continue | 1/1 | 90.2 | [90.2 (stacked)](missed-14-rule-d9-continue-r1.json) | 3 |
| Off-target release | Quick Fix | 1/2 | 109.0 | [83.7 (stacked)](missed-14-rule-d9-quick_fix-r1.json), [134.2 (failed)](missed-14-rule-d9-quick_fix-r2.json) | 3, 3 |
| Off-target release | Replan | 1/2 | 69.5 | [55.4 (failed)](missed-14-rule-d9-replan-r1.json), [83.6 (stacked)](missed-14-rule-d9-replan-r2.json) | 0, 3 |
| Aligned release | Continue | 1/1 | 12.3 | [12.3 (stacked)](stale-14-rule-d3-continue-r1.json) | 1 |
| Aligned release | Quick Fix | 2/2 | 16.4 | [18.0 (stacked)](stale-14-rule-d3-quick_fix-r1.json), [14.7 (stacked)](stale-14-rule-d3-quick_fix-r2.json) | 1, 1 |
| Aligned release | Replan | 2/2 | 13.8 | [13.5 (stacked)](stale-14-rule-d3-replan-r1.json), [14.1 (stacked)](stale-14-rule-d3-replan-r2.json) | 1, 1 |

## Protocol

Training checkpoints were shifted layout 13, decision 4 (missed lift), reverse layout 14, decision 9 (off-target release), and shifted layout 14, decision 3 (aligned release). Each continuation verifies the saved physical state, pending motion, and supervisor observation. Earlier programs and perception samples are replayed up to the decision. Both repeats of each repair received the same first request and independently sampled a reply. After the selected action, all arms use the same simple rule and updated prompts. Native feedback follows block exits and errors. Continue can incur later planning time. Shared initial planning and all other pre-checkpoint time are excluded.

The 15 continuations used 42 distinct new model responses. One Continue and two independent samples per repair at each checkpoint give descriptive counts only. See the [trial-level timings and feedback counts](summary.json), [collection script](../updated_matched.py), and [simulator and model settings](../targeted_results/README.md#setup).
