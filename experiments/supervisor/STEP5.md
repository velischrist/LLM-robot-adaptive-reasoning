# Step 5 · When does replanning pay?

## What was paired

The pilot used two training layouts, PCG64 seeds 1 and 2, from the upstream placement sampler. Seed 1 was also used for development. Each layout supplied four checkpoints.

| Checkpoint | Pending motion and evidence available to the supervisor |
|---|---|
| Ordinary placement | Red rose with the gripper. The pending target was within 0.6 cm of the camera estimate of green horizontally. |
| Stale placement | Green moved 6 cm after three simulation seconds. The pending placement still aimed 5.4 cm from the current camera estimate. |
| Already corrected | Green underwent the same shift. The running Python called `get_object_pose("green cube")` before placement. The horizontal discrepancy in the supervisor's observation was 0.5–0.7 cm. |
| Missed reverse-stack grasp | The fixture offset the first grasp by 9 cm. The gripper rose about 14.5 cm, while both cube height estimates changed by less than 0.1 cm. The pending call would transfer an empty gripper. |

The fixed program prefixes used evaluator poses to construct repeatable decisions. Only sensor measurements, pending arguments, and short history reached the routing rule. The fixtures contain the full program, executed calls, resolved pending arguments, control step, reset and intervention physics digests, and a rendered-prompt hash. Every branch rebuilt the suspended Python frame by replaying the prefix and checking those values. The six independently sampled replacements at each checkpoint also had to match one common live prompt, including its camera frame and measured finger-center pose.

Each checkpoint supplied three continue runs, three independent low-effort responses, and three independent high-effort responses. The planner used Gemini 3.1 Pro Preview through CaP-X, temperature 1 and a 20,480-token limit. Action order rotated across repeats. After the first choice, every branch continued each pending motion and requested low effort if the program exited unfinished. Each generation's observed request latency was charged once, even when the response had been saved before simulator replay. The remaining clock started when the checkpoint was ready for a choice. The simulator retained its 1,500-control-step limit and each branch had a 90-second wall deadline. Blocking calls could overrun it. A branch that needed a new request after the spending limit was reached has an unknown final outcome. Its elapsed time is a lower bound.

The whole-episode comparison used a single fresh medium-effort initial plan on shifted training layout 1. Its 11.31 s measured generation time was charged to all seven policies. Each reset had the same state digest. Policies shared grasp samples at identical physical states, with the original sampling time charged. The wall deadline for this comparison started at the first observation. Local simulator workers and model requests overlapped during the pilot, so the recorded timings include service contention. A separate local comparison on ordinary and shifted layouts ran the archived Step 4 plan to success or the next model request. Those partial runs are in `baselines-*.json`.

## Matched placement decisions

| First choice | Ordinary, direct successes | Stale, direct successes | Already corrected, direct successes |
|---|---:|---:|---:|
| Continue | 6/6 | 0/6 | 6/6 |
| Fast | 6/6 | 5/6 | 6/6 |
| Deep | 6/6 | 6/6 | 6/6 |

A direct success means the initial choice completed the task before any follow-up request. Every branch in this table has a known first-program outcome. The one fast response that missed the stale placement copied the old target coordinates into its replacement. Its paired deep response remeasured green and succeeded. Across the two training layouts, this was one additional direct success for deep at a cost of roughly nine extra median seconds on the stale placement. Six independent samples per effort leave substantial uncertainty about the size of that difference. [Fast program](pilot_results/generations/stale-2-2-low.json) · [Paired deep program](pilot_results/generations/stale-2-2-high.json)

## Final outcomes and remaining time

Each cell covers all six original branches and gives three counts in order: **success / timeout / outcome unknown**, followed by median remaining wall seconds for branches that reached success or timeout. Twelve of 72 branches needed more inference when the budget ran out. Their final times are unknown. The [summary command](#reproduce-the-comparisons) also returns arithmetic means and the number of each outcome.

| Checkpoint | Continue | Fast | Deep |
|---|---:|---:|---:|
| Ordinary | 6 / 0 / 0 · 0.6 s | 6 / 0 / 0 · 12.7 s | 6 / 0 / 0 · 25.1 s |
| Stale | 0 / 3 / 3 · 73.2 s | 5 / 0 / 1 · 10.6 s | 6 / 0 / 0 · 20.0 s |
| Already corrected | 6 / 0 / 0 · 0.6 s | 6 / 0 / 0 · 11.2 s | 6 / 0 / 0 · 22.3 s |
| Missed reverse grasp | 0 / 2 / 4 · 68.1 s | 0 / 2 / 4 · 75.0 s | 0 / 6 / 0 · 100.0 s |

The provisional rule chose continue for all four ordinary or already-corrected checkpoints and fast for all four stale or missed-grasp checkpoints. The placement decisions give a concrete target for learning. The missed grasps show that detecting the problem and having a planner able to recover from it are separate requirements. For the next data-collection checkpoint, reserve layouts by split and sample naturally occurring missed grasps. Record whether any action can complete the recovery.

## Whole-episode policy comparison

| Policy | Outcome | Total wall seconds | Model requests after the shared initial plan |
|---|---|---:|---:|
| Native CaP-X block-level feedback | Timeout | 104.5 | 4 |
| Continue whenever a motion is pending | Timeout | 90.6 | 4 |
| Observation-based rule | Success | 40.7 | 1 |
| Remeasure green before placement | Success | 25.0 | 0 |
| Always fast | Timeout | 90.6 | 6 |
| Always deep | Timeout | 94.8 | 3 |
| Alternate fast and deep | Timeout | 90.7 | 5 |

On this layout the rule continued through the grasp and lift, requested fast when the placement was stale, then continued through release. The script handled this known disturbance with one extra perception call. The native runner made decisions at program boundaries. Its last blocking request carried it past the deadline. The panel has one initial program and one layout. It cannot establish a policy ranking across layouts. [Paired records](pilot_results/live-policy-panel.json)

## What happened to the late deep plans?

All six high-effort missed-grasp responses arrived after the 90-second deadline. Generation alone took 94.3–149.8 s, with a median of 99.9 s. For comparison, the six low-effort responses for those exact prompts took 11.9–20.4 s, with a median of 14.0 s. In a separate replay, every saved deep response had time to execute its complete program under a 240-second deadline. All six programs ended with the reverse stack unfinished. This checks one generated program per attempt. It leaves open whether subsequent feedback or a different hard checkpoint could make deeper planning worthwhile. [Six extended replays](pilot_results/missed-deep-extended.json)

### Video diagnosis on layout 1

The [one-minute simulator replay](videos/missed-grasp-replanning.mp4) shows the original miss, the first saved fast response at 0:06, the paired deep response at 0:24, and that same deep program with fresh perception at 0:40. The motion footage omits model waits. The starting physics digest, pending program and planner prompt matched the saved Step 5 checkpoint. Post-intervention grasp samples were drawn anew. [Short clip of the miss](videos/missed-grasp.gif)

Fast attempted to pick the bottom red cube while green was still on it. Deep successfully moved green aside, then queried its position again. CaP-X's headless control loop skips updating the cached camera frames between motions. Both public perception tools read those frames. The planner and supervisor received fresh views at the checkpoint, but during program execution the pose tool returned a location 17.0 cm horizontally from green after unstacking.

For the diagnostic rerun we refreshed the simulator observations before each public pose or grasp lookup. With the identical deep Python, the post-move location error was 0.94 cm, and the simulator registered success after release. The original generation took 94.3 s on its own, exceeding the pilot's 90-second allowance. The diagnostic demonstrates physical recoverability on one run with an extended deadline. Before collecting learning trajectories, fix and test camera freshness across experiment runners and repeat the saved-program comparison under both timing conventions. [Measured positions and outcomes](videos/missed-grasp-replay.json)

### Camera fix and 90-second replay

The [CaP-X camera patch](capx-camera.patch) makes both Franka perception tools refresh robosuite's observations before reading the camera. It applies to native CaP-X and the supervisor through the same public functions. In a headless check, green moved 8 cm before each lookup. The segmentation input matched a direct current render for both tools, and the depth matched to within one micrometre. The pose and sampled grasp were respectively 1.14 cm and 0.34 cm horizontally from green's center. [Camera check](fresh_results/camera-check.json)

The offline replay uses both training layouts and the same three response pairs per condition. It reconstructs the original program prefix, verifies the physical checkpoint and planner prompt, and charges each response its original generation time. For the already-corrected placement, prefix reconstruction uses the original sensor behavior until the choice so that all saved programs start with their original pending arguments. All subsequent program perception uses fresh frames. Contact-GraspNet draws new grasp samples. A follow-up may execute only if the archived response matches the new prompt exactly.

| Direct completions within 90 seconds | Fast before → after | Deep before → after |
|---|---:|---:|
| Ordinary placement | 6/6 → 6/6 | 6/6 → 5/6 |
| Stale placement | 5/6 → 5/6 | 6/6 → 6/6 |
| Already-corrected placement | 6/6 → 6/6 | 6/6 → 6/6 |
| Missed reverse-stack grasp | 0/6 → 3/6 | 0/6 → 0/6 |
| **All four checkpoints** | **17/24 → 20/24** | **18/24 → 17/24** |

All three newly successful Fast recoveries occurred on layout 2. They took 23.66, 27.56, and 28.71 seconds from the supervisor decision, including generation. All six missed-grasp Deep responses took 94.3–149.8 seconds to generate, so the clock expired before any replacement motion. The ordinary Deep program that newly needed feedback sampled a grasp on the held red cube. Fresh grasp samples as well as fresh pixels can affect individual outcomes. These results cover two training layouts.

Across all 48 pairs of before/after outcomes, direct completions rose from 35 to 37. The replay ended with 37 successes, six timeouts during generation, and five unfinished programs requiring a new model response. Those five eventual outcomes are unknown. No new Gemini calls were made. [Paired counts and time to first outcome](fresh_results/comparison.json) · [Missed-grasp run records](fresh_results/missed.json)

To reproduce, apply the patch as described in the [CaP-X guide](../../CAPX_GUIDE.md) and start the three local simulation and perception services described in the [setup guide](README.md). From a working directory containing the CaP-X package, run:

```bash
archive=/workspace/LLM-robot-adaptive-reasoning/experiments/supervisor/pilot_results
replay_dir=$(mktemp -d)
"$CAPX_PYTHON" -m experiments.supervisor.check_camera "$replay_dir/camera-check.json"
"$CAPX_PYTHON" -m experiments.supervisor.replay_fresh "$archive" "$replay_dir"
```

## Fresh-camera replay without a wall-time cutoff

Only six of the 48 fresh-camera branches had stopped at the wall deadline. All six were Deep responses for missed reverse-stack grasps, and generation alone had exceeded 90 s in each. We replayed those six from their matched checkpoints with the original response IDs and inference latencies, fresh camera lookups and newly sampled grasps. The simulator retained its 1,500-control-step limit. The other 42 branches had already reached success or requested feedback within 44.4 s, so we retained their outcomes and timings. No new Gemini calls were made.

| Missed-grasp checkpoint | Fast direct successes | Deep direct successes |
|---|---:|---:|
| Layout 1 | 0/3 | 2/3 |
| Layout 2 | 3/3 | 2/3 |
| **Both layouts** | **3/6** | **4/6** |

Across all six attempts per effort, median time from decision to success or first unfinished program exit was 27.0 s for Fast and 114.2 s for Deep, including generation. The four successful Deep recoveries took 113.1–137.0 s. Across all four checkpoint types, Fast completed 20/24 directly and Deep completed 21/24 directly. The seven other branches needed new feedback, leaving their eventual outcomes unknown. Three repeats per layout capture limited planner and grasp variability. [Six uncapped Deep records](uncapped_results/missed.json) · [Retained fresh-camera records](fresh_results/)

To repeat the six affected runs using the same local setup and archive described above:

```bash
uncapped_dir=$(mktemp -d)
"$CAPX_PYTHON" -m experiments.supervisor.replay_fresh "$archive" "$uncapped_dir" --case missed --action deep --no-wall-deadline
```

## Billing

The 96 new Gemini responses cost **$2.409318** in total. Forty-eight were primary checkpoint responses, with 24 each at low and high effort. The other 48 covered the whole-episode policies and low-effort follow-ups. The earlier Step 3 pair is excluded. The provider ledger contains one cost per unique response ID. [Verified charges](pilot_results/billing.json)

## Reproduce the comparisons

The [setup guide](README.md) lists the simulator and perception-service revisions and environment. Use the same CaP-X checkout and local IK, SAM3 and grasp services. Run the following summary from the project root using standard Python. It reads recorded data and verifies all 72 branches, primary prompt hashes, response IDs, timing charges, and policy-panel pairing.

```bash
python -m experiments.supervisor.pilot_summary experiments/supervisor/pilot_results
```

The original pilot used CaP-X revision `53e9966` before the camera patch. To run that procedure with new generations, use a new results directory, the CaP-X Python environment, and the local proxy on port 8110 with upstream retries disabled. Keep the 48 primary samples and all other calls in the same results directory and reservation ledger. Run from a directory where `capx` resolves to the CaP-X source package. Prefix generation uses the native camera tools.

```bash
results_dir=$(mktemp -d)
prompt_dir=$(mktemp -d)
"$CAPX_PYTHON" -m experiments.supervisor.pilot "$results_dir"
"$CAPX_PYTHON" -m experiments.supervisor.pilot_live prepare "$results_dir" --scratch "$prompt_dir"
"$CAPX_PYTHON" -m experiments.supervisor.pilot_live sample "$results_dir" --scratch "$prompt_dir" --limit 96
"$CAPX_PYTHON" -m experiments.supervisor.pilot_live run "$results_dir" --scratch "$prompt_dir" --limit 96
"$CAPX_PYTHON" -m experiments.supervisor.pilot_panel "$results_dir" --limit 96
"$CAPX_PYTHON" -m experiments.supervisor.pilot_live late-deep "$results_dir" --scratch "$prompt_dir" --limit 0
```

The sample, matched-branch, and whole-episode workers overlapped in the recorded run. Workers reserve submissions before sending them. Execution order affects which follow-up calls receive the remaining budget. The late-deep diagnostic replays the six existing missed-grasp responses with a 240-second deadline, ending at success, simulator timeout, or first program exit. It makes no model requests. The [saved generations](pilot_results/generations/) contain the generated programs, efforts, prompt hashes, response IDs, and measured request durations.
