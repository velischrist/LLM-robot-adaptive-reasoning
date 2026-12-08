# Matched full episodes from two recovery decisions

Each arm starts from a decision in a saved native CaP-X program. The intervention selects one pending call. All subsequent supervisor choices are Continue. CaP-X receives automatic feedback after program completion or an uncaught error, including a final check when a stack appears complete.

## Full-episode outcomes

All 18 episodes reached a terminal state. Each row gives the mean over three attempts, including failures. The feedback column counts time in automatic native model requests and is already included in the decision-to-terminal column.

| Checkpoint | First action | Terminal stacks / observed | Mean decision to terminal | Mean automatic feedback | Estimated mean from episode start |
|---|---|---:|---:|---:|---:|
| Off-target release | Continue | 1/3 | 140.5 s | 114.2 s | 176.7 s |
| Off-target release | Quick Fix | 1/3 | 160.9 s | 113.8 s | 197.1 s |
| Off-target release | Replan | 2/3 | 143.2 s | 101.9 s | 179.4 s |
| Missed grasp | Continue | 0/3 | 129.8 s | 97.5 s | 242.9 s |
| Missed grasp | Quick Fix | 0/3 | 158.9 s | 107.8 s | 272.0 s |
| Missed grasp | Replan | 1/3 | 183.8 s | 79.3 s | 296.9 s |

On the off-target release, all three Quick Fix programs queried cube poses again. Two asked for a fresh grasp on the red cube already in hand. The other requested a visual pose estimate for the gripper. The initial Quick Fix requests took 9–13 s. None had completed a stack at its first block exit. Replan gained one terminal success over Continue for 2.7 additional seconds on average in this small sample. Quick Fix tied Continue and took 20.4 additional seconds.

On the missed grasp, Replan had the only terminal success and cost 54.0 s more per attempt on average than Continue. Quick Fix took 29.1 s longer than Continue with the same terminal success count. Across both checkpoints, all five eventual successes required automatic native feedback. Each checkpoint represents one physical layout, with variation from new planner responses and post-decision perception samples.

The physical stack check was briefly positive in five episodes that ultimately failed. The existing [trajectory recorder](../trajectory.py) uses the hook's first-success stopping convention. Using that convention for the supervisor and native termination for the baseline would materially change the comparison. The matched runs use final physical state for every arm. One successful Replan was still stacked when the simulator horizon ended. [Individual trials, terminal reasons and times](summary.json)

**Collection decision.** Keep the two-cube benchmark. Before bulk collection, align terminal rewards and clocks in the trajectory recorder with the matched evaluation. Then collect a small balanced batch across fresh training layouts, including clean trajectories, early target shifts while red is in transit, and missed grasps. Branch matched states to measure all three choices. The earlier post-lift study found direct Quick Fix recoveries on 7/8 shifted placements. The late release is a materially different intervention point. Evidence across layouts and decision points should determine the mixture before scaling up. [Earlier checkpoint comparison](../native_results/README.md#results)

## Checkpoints and protocol

| Training checkpoint | Shared pending call | Setup |
|---|---|---|
| Off-target release | Open gripper, shifted layout 8, decision index 4 | The hand holds red beside green. The camera estimated a 4.6 cm horizontal gap. The target shift has already occurred. |
| Missed green grasp | Transport, reverse layout 7, decision index 3 | The fingers stayed open on the first close. The hand lifted without green. The saved environment can also move green later if the robot clears green and transports red. |

The [source episodes](../opportunity_results/README.md) include native initial code and the stored public perception results through each decision. Before dispatch, the runner verifies every preceding motion's simulation step, physics fingerprint and supervisor observation, including the resolved pending call. A separate offline Continue replay reproduced all four native feedback request hashes, recorded responses and the final outcome on shifted layout 8.

Three new attempts per action use fresh model answers and fresh public perception after the shared checkpoint. Initial programs are shared within a checkpoint. Continue executes the paused call. Quick Fix asks for a local repair at low effort. Replan invokes the upstream CaP-X feedback handler before dispatch. The planner can return FINISH on an incomplete stack or regenerate even after a stack is physically complete. Every arm receives the same stopping rule, with the original 1,500-control-step horizon, the native program-block limit and no episode wall-time cutoff. Success is the physical red-on-green stack at the terminal state.

At 72 calls, the third missed-grasp Quick Fix and Replan trials paused at their next required feedback turns, at simulator steps 1,055 and 524 respectively. Resumption replayed their saved responses and perception outputs, verified prior response IDs and simulator steps, and carried forward elapsed time through the spending stop. Two further feedback calls for Quick Fix and four for Replan finished the trials. Both reached the 1,500-step horizon with the stack incomplete, after 202.0 s and 229.9 s respectively from the original decision. The bank contains 78 distinct replies for the complete comparison.

Time from decision includes every model request, program perception, robot motion, repeated planning and final confirmation. The runner also records the first physically successful public motion. Whole-episode estimates add the same saved prefix to all arms of a checkpoint. That prefix is 36.2 s for release, including a 27.8 s initial plan. For the missed grasp it is approximately 113.1 s, including a 105.8 s initial plan. The latter uses the matched native time through the first close and the recorded stress-probe interval from that close to the observed empty lift. Reported checkpoint times require no prefix estimate.

Model waits can overlap across trials. A single worker at a time uses the simulator and robot-perception services. Each trial excludes only its time waiting for that shared simulation slot, and includes its observed model latency. The trial logs preserve queue time separately. The grasp service was seeded once with 1. Its post-decision samples are saved for replay. Gemini 3.1 Pro Preview uses the prior study's proxy, temperature 1 and 20,480-token limit. Native CaP-X supplies its default effort setting. The training layouts, dependency revision and camera configuration match the [pilot](../opportunity_results/README.md#timing-and-reproducibility).

Run the [comparison](../matched_episode.py) with the simulator setup from the preceding pilot. Modes `verify` and `archive` use no model calls. The three `live --repeat N --limit 72` batches shared one reservation bank. The final `live --repeat 3 --limit 80` run skipped completed episodes and resumed the two unfinished trials. Run `python -m experiments.supervisor.matched_episode_summary` to validate response IDs, checkpoint matching, timing and denominators from the saved episodes and regenerate the summary offline.
