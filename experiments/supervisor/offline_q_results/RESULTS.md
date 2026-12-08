# How conservative should an early Replan be?

The frozen fitted Q policy made 13 early calls in 10 of the 32 expanded test cases. It rescued two native failures and lost one native success. A one-call cap retains both recorded rescues and reduces the number of early calls to 10 on these native draws. Three cases require an unrecorded continuation. A larger Q margin alone discards useful rescues along with unnecessary calls. All results below come from local files containing genuine CaP-X trajectories.

## Reward and training

The original training used 20 paths, 48 eligible carry transitions and four independent native programs (layouts 40–43). The gripper must have returned from a close command and the pending horizontal motion must be at least 4 cm. The observation symbol says whether the projected placement is within 3.5 cm of green, outside it, or occluded. The algorithm also knows whether this is the first or a later carry. Simulator success is used to score outcomes.

1. Fit a two-mode hidden Markov model to the ordered observations, actions and physical endpoints using 60 forward-backward iterations with smoothed counts. The model represents transitions into another mode, terminal failure, or terminal success. At decision time the filter uses only observations and previous actions.
2. **Fitted Q iteration.** Construct a feature vector from the belief in mode 1, the first/later indicator, their interaction and an intercept. Fit a separate linear value function for Continue and Replan by ridge regression. At each of eight passes the target is the observed interval reward plus the largest supported next-action value. Terminal transitions have no next value.
3. **QMDP.** Use the same learned transition probabilities and estimated durations. Make eight model-based backups, assuming the next nonterminal mode will be observed when choosing the next action. At deployment average each action's mode-specific values under the current filtered belief. This assumption can overvalue a future opportunity to act when the next camera observation is ambiguous.
4. **Action.** Both policies default to Continue unless both actions have training support from at least two layouts for that phase and symbol. Otherwise choose Replan when its expected value exceeds Continue by more than the chosen margin. An optional one-call cap applies only to discretionary calls. Automatic native feedback still runs normally. A veto updates the belief using the action actually taken.

The original interval reward is terminal stack credit (1 for success, 0 otherwise) minus λ times the elapsed seconds divided by 138.29. The full episode score includes initial planning too. At λ = 0.1, a 100-second failure scores −0.0723 and a 100-second success scores 0.9277. As a training example on ordinary layout 40, continuing the first carry produced a physical stack in 4.7 remaining seconds, worth about +0.997. Early Replan failed in 137.2 remaining seconds, worth about −0.099. The sign of this comparison survives giving failure exactly zero. [Training forks](../sequential_results/RESULTS.md)

We tested additive λ of 0, 0.1 and 0.5. Zero gives pure binary task reward. We also fit an alternative with return equal to the success indicator times exp(−λ × elapsed seconds / 138.29), using λ of 0.1 and 0.5. Every failure then earns exactly zero and faster successes earn more. Fitted Q multiplies each interval target by its observed time discount. The model-based backup approximates this discount using the fitted mean interval duration for each phase, mode and action. All evaluations report physical success and full time separately. [Training and action selection](../transport_learning.py)

## Expanded cohort

“Calls” below counts discretionary replans on the recorded native draws. A single-call cap makes that count knowable even when the subsequent outcome is missing. Success ranges assign failure or success to every missing endpoint. They describe missing branches on this cohort and are distinct from statistical confidence intervals.

| Policy | Early calls | Matched endpoints | Stacks over 32 | Mean seconds on matched cases |
|---|---:|---:|---:|---:|
| Native CaP-X, measured | 0 | 32 | 19 | 134.7 |
| Original fitted Q, measured | 13 | 32 | 20 | 154.3 |
| Fitted Q, cap 1 | 10 | 29 | 20–23 | 139.0 |
| Fitted Q, cap 1, margin 0.007 | 2 | 31 | 19–20 | 139.2 |
| Fitted Q, cap 1, margin 0.010 | 0 | 32 | 19 | 134.6 |
| Stale-target cue or fitted Q, cap 1 | 13 | 29 | 21–24 | 128.8 |
| Stale-target cue or fitted Q, cap 1, margin 0.007 on Q only | 5 | 31 | 20–21 | 129.7 |
| Stale-target supervisor, measured | 3 | 32 | 20 | 125.3 |

Each time for an offline variant is a proxy from the matching archived monitored trajectory. For partial rows, time averages apply only to the identified subset. For example, the five-call hybrid saved 4.6 s versus native on the same 31 identified cases. Their total time already implies a full-cohort mean of at least 125.6 s even if the remaining case took zero time. The three-call camera supervisor has the best demonstrated full-cohort time at 20 stacks.

The uncensored Q advantages explain the limit of adjusting a threshold. The first Q intervention was at the third carry in all ten interrupted cases. Ordinary 229, which was rescued, had an advantage of +0.0062, essentially the same as several episodes with no success gain. Shifted 224, another rescue, and ordinary 230, a loss under the full policy, both had +0.0074. A threshold cannot distinguish those two first interventions. The ordinary 230 outcome under a one-call cap is unknown, since the original Q policy intervened a second time. The other missing capped outcomes are shifted 221 and shifted 231. The five-call hybrid has only ordinary 230 missing. [Every logged Q intervention](original-call-audit.csv)

## Reward, model and selection checks

- Pure binary fitted Q proposed a first intervention in 19/32 cases, compared with 10/32 for the original policy. Only 13 complete binary-policy action paths matched, so its overall success and mean time remain unidentified. Discounted-success fitted Q at λ = 0.1 also proposed a first intervention in 19/32. The additive λ = 0.5 model stayed silent on all 32 for both algorithms.
- For original additive QMDP at λ = 0.1, increasing the margin from 0 to 0.025 to 0.05 reduced the number of episodes with a first call from 20 to 8 to 0. Complete outcome coverage was 20, 27 and 32 respectively. Counting an initial trigger does not require the subsequent planner response.
- We selected from the coarse grid of five reward settings, margins of 0, 0.025, 0.05, 0.1 and 0.2, and an unlimited or one-call cap. Eligibility required all six original validation cases to match. We ranked by most stacks, then fewest calls, then least archived time, with configuration order breaking exact ties. Fitted Q retained its original settings. QMDP selected discounted success at λ = 0.1 and margin 0.05. Both selected policies matched the same recorded paths on the 32-case cohort, making 13 early calls with 20 successes. The six validation cases came from only three programs. Two fitted-Q and four QMDP configurations tied at the best rank within their methods.
- Refitting on all 12 available fixed-time training layouts gave 48 paths and 128 fitted transitions. Shared prefix transitions on a new probe were used for filtering and skipped in fitting before the intervention. With the original reward and zero margin, both algorithms then proposed a first Replan in 20/32 cases. The archive identifies 18 complete fitted-Q outcomes and 21 QMDP outcomes. More data with the same observation representation did not make the models more selective.

## Interpretation and reproducibility

The coarse-grid choices used validation only. The finer margin check and camera/Q combinations were examined after seeing the existing test outcomes, so they are exploratory. Each candidate is replayed against the public carry symbols and camera observations for every available monitored arm. We require every discretionary action to match through termination. First-call incidence follows the archived native Continue trajectory up to its first disagreement with the candidate. A matching physical endpoint is conditional on the archived planner draws. Whole-episode time comes from the matching source arm and can vary with host load. Comparable reported live baselines use their actual measurements. The original additive fits were reproduced against all frozen model parameters, and all logged fitted-Q, QMDP and FIB choices on their original evaluation arms were reproduced exactly. The frozen policies and archived trials are unchanged.

Run `python -m experiments.supervisor.offline_q_sweep` from the repository root in the project's NumPy environment. It uses no model service, robot simulator or external requests. The [full sweep](sweep.csv) lists every configuration, support count, unknown case, outcome range and paired time difference. The [selection record](selection.json) identifies the archived sources used for each validation-selected policy.

The next discriminating comparison for a selective Q policy is ordinary 230 after its first Replan, continuing through the point where its original policy called again. This single missing branch would resolve the five-call hybrid's success and full time on this cohort. To improve the learned decision itself, give Q explicit evidence of whether the current command still targets a previously measured green position. Estimate intervention advantage from both actions at the same state and validate on independent layouts and planner draws.
