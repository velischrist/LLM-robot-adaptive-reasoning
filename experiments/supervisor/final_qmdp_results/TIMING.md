# What did an early Replan cost?

Native and supervised feedback both used the pinned CaP-X multi-turn handler and Google Gemini 3.1 Pro Preview through OpenRouter. The request settings used temperature 1.0, a 20,480-token limit and no explicit Gemini reasoning effort. An early request reports which pending motion the supervisor stopped and asks the planner to reassess. Automatic feedback runs when a program block exits or errors. A regenerated block can itself lead to further feedback. Each policy shared its layout’s initial response and was charged its original latency. [Planner integration](../gemini.py) · [Study protocol](PROTOCOL.md)

## Prospective test

The 12 paired cases came from six independent layouts. Both native and refitted QMDP stacked on the same eight cases. QMDP interrupted shifted 801, 804 and 805. Native succeeded on all three. Full episode time averaged 121.38 s for native and 147.84 s for QMDP. Monitored Always Continue reproduced native’s outcomes and averaged 121.64 s. [Full results](RESULTS.md)

| Feedback decision across all 12 cases | Native calls | Native mean seconds per call | Refitted QMDP calls | QMDP mean seconds per call |
|---|---:|---:|---:|---:|
| Initial program | 12 | 26.0 | 12 | 26.0 |
| Automatic feedback parsed as FINISH | 10 | 10.4 | 10 | 10.5 |
| Automatic feedback parsed as REGENERATE | 23 | 34.3 | 24 | 35.3 |
| Supervisor-triggered feedback parsed as REGENERATE | 0 | — | 3 | 79.7 |

The three early calls took 61.4, 83.0 and 94.7 s. On average per episode, the 26.46 s difference comprised 19.93 s of early planner calls, 4.91 s of extra automatic planner waits and 1.62 s of other elapsed time. The last category includes changes in execution as well as local monitoring. On shifted 805 alone a downstream automatic response took 136.2 s. The three early calls were made on different inputs from the automatic calls, so the latency comparison is descriptive.

## Timing with local supervision removed

We reran all 12 refitted-QMDP paths from cached model and perception records, requiring identical action choices, planner records and terminal physics digests. The replay measured the initial camera observation, each supervisor observation, the local decision callback (including experiment bookkeeping) and the cached planner-view lookup. These averaged 0.225 s per episode in total. Subtracting these measurements from the original full times gives an estimated 147.61 s for QMDP versus 121.38 s native, a 26.24 s difference. This estimate uses local costs from a replay, which can vary with host load. A separate policy-only benchmark reproduced all 240 choices from saved observations and took 0.13 ms per episode (median of 101 complete passes, excluding policy construction).

The planner logs alone also settle the direction of the comparison. The supervised arm spent 125.21 s per episode in Gemini waits, already more than native’s 121.38 s for the entire episode. Even an accounting exercise that removes the full latency of the three early Gemini calls while retaining their downstream behavior gives 127.91 s for QMDP. That scenario assumes instantaneous code generation. [Case-level replay timings](timing-replay.json)

## Shifted layout 238

The original native episode stacked in 231.40 s after three code regenerations and a final FINISH. A monitored Continue replay shared the same planner turns and terminal physics state. From decision index 4 (simulator step 156), the original monitored transitions bracket the final successful block boundary at 193.88–194.43 s. The lower bound sums charged transitions from index 4 up to the final home motion. The upper bound sums through the endpoint and subtracts the 2.96 s final FINISH response. The final confirmation executed no further motion. We used the original transition records because a new full Continue replay drifted from the archived physics digest at decision 11. [Native episode](../third_carry_results/stale-238-native.json) · [Timed Continue transitions](../third_carry_results/stale-238-continue.json)

Three revised-prompt replays started from the identical verified carry, matched the archived requests and reached the recorded successful stack and simulator step on each branch. We timed from the pending carry to the first successful regenerated block boundary, charging original Gemini and perception waits plus replayed local execution. The three times were 61.85, 49.81 and 56.05 s (mean 55.90 s). The estimated saving to this physical milestone was about 138 s on this selected case. The three branches stopped before automatic feedback, so their native full-episode termination times are unknown. The archived original-wording early intervention ended at 56.7 s with no stack. All new timing analyses used zero fresh planner calls. [Prompt diagnostic](../prompt_238_results/RESULTS.md)
