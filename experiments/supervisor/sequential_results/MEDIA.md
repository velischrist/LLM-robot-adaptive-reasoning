# One missed lift, two different Replan outcomes

Use these three simulator replays to illustrate planner variability. In an exploratory shifted-target training run on layout 13, one native CaP-X program reached decision 4 with the gripper about to open after a missed lift. The clips show the same execution up to that decision. Both Replan attempts received the same first feedback request and drew separate responses. Each branch then used the pilot’s common continuation rule, with automatic feedback on block exits and errors. [Pilot protocol and complete gallery](../updated_matched_results/README.md)

| Action at the checkpoint | Physical endpoint | Seconds from decision | Shared prefix + measured remaining seconds | Recorded evidence |
|---|---|---:|---:|---|
| Continue | Stacked | 88.4 | 131.2 | [Replay](../updated_matched_results/videos/stale-13-rule-d4-continue-r1.mp4) · [Trial](../updated_matched_results/stale-13-rule-d4-continue-r1.json) |
| Replan, draw 1 | Timed out with stack incomplete | 191.2 | 234.0 | [Replay](../updated_matched_results/videos/stale-13-rule-d4-replan-r1.mp4) · [Trial](../updated_matched_results/stale-13-rule-d4-replan-r1.json) |
| Replan, draw 2 | Stacked | 36.1 | 78.9 | [Replay](../updated_matched_results/videos/stale-13-rule-d4-replan-r2.mp4) · [Trial](../updated_matched_results/stale-13-rule-d4-replan-r2.json) |

Start the clips together and pause at “Matched checkpoint.” Playback skips inference waits. The remaining-time column includes those waits and later feedback. The next column adds the original shared prefix of 42.8 s, following the pilot’s `comparable_total_s` convention. Replan draw 2 saved 52.3 s over Continue. Draw 1 took 102.8 s longer and ended with the stack incomplete. These three clips illustrate one selected decision under the earlier pilot prompts. The later binary study tested a different decision, before lateral transport, and recorded full charged episode times from reset. [Binary transport measurements and repeats](../paired_transport_results/RESULTS.md)

For an offline check, read `trace.plans[0]`, `start` and `trace.decisions[4].observation` from the three linked trial files. These match across all three. Read `trace.success`, `trace.status`, `from_decision_s` and `comparable_total_s` for the table entries. The renderer checks each replay against its saved service tape, physical success and termination status. [Replay checks](../videos/record_targeted.py) · [Gallery builder](../videos/record_updated.py)
