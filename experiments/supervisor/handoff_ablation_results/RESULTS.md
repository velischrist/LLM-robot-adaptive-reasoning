# Three trained supervisors with the revised CaP-X replanner

The project fit three policies on 70 paths from 23 training layouts, comprising 196 fitted carry transitions. QMDP and FIB use different approximate POMDP backups on the fitted two-mode transition and observation model. Fitted Q uses action-value regression. The comparison uses the existing training freeze, original four observations, validation-selected settings, and the same revised shared prompt for every method. Each decision was replayed through the complete recorded trajectory. One genuinely new fitted-Q branch was necessary to cover all 12 conditions from six initial layouts. [Training freeze](../final_qmdp_results/freeze.json) · [Protocol](PROTOCOL.md) · [Runnable comparison](../handoff_ablation.py)

| Policy | Physical stacks | Mean full episode time | Early replans |
|---|---:|---:|---:|
| Native CaP-X | 8/12 | 121.4 s | 0 |
| QMDP | 8/12 | 112.3 s | 3 |
| FIB | 8/12 | 112.3 s | 3 |
| Fitted Q-learning | 7/12 | 117.1 s | 4 |

For the comparison table, each solver is charged the measured full time of its exact recorded action path, including perception, robot execution, monitoring, the initial plan and all subsequent planner inference. Identical policies on a case reuse the same draw and measured runtime, so the QMDP/FIB tie describes action-equivalent policies and does not measure small differences in CPU latency between their implementations. Each episode reached a terminal endpoint. Times include the failures. No revised prompt or test trajectory entered the policy fit. The shared recovery prompt was developed using three cases from this evaluation set. [All 36 method-by-case records](analysis.json)

QMDP and FIB selected the same complete sequence on all 12 conditions. Both intervened on shifted 801, 804 and 805. Across these three, the shared prompt took 112.6 s versus 150.7 s for native with 3/3 stacks for both; early feedback was faster on two. Across all 12, the observed mean saving was 9.1 s (7.5%). The descriptive layout-bootstrap interval for supervised minus native time was −21.4 to +2.3 s. The sample contains only six independent initial layouts, each tried in ordinary and shifted conditions. The interval does not account for prompt selection. [Three-case physical diagnosis](../carry_handoff_results/RESULTS.md)

Fitted Q chose one additional interruption on ordinary 802 at the fourth carry (simulation step 1305), where the destination appeared consistent. Native and QMDP finished the stack in about 167 s. Fitted Q reached the simulation horizon unstacked in 225.3 s after one early recovery generation and one automatic feedback generation. On a consistent target the shared planner gives the general interruption instruction; its stale-target-specific advice is conditional on the observation. Two new billable submissions completed this branch. The other eleven cases exactly matched saved revised-policy paths. [Ordinary 802 episode](ordinary-802-fitted_q.json)

The original prospective test, which preceded this prompt development, found the same 8/12 success for native and QMDP, with mean times of 121.4 s for native and 147.8 s for the original QMDP system. The revised comparison supports a retrospective time improvement on these layouts. An independent speed claim requires freezing the revised system before opening new layouts. [Prospective results](../final_qmdp_results/RESULTS.md)

## Physical remeasurement of the other nine cases

At the user's request, we re-executed the nine conditions where QMDP continued throughout. The revised shared planner was enabled and the frozen QMDP actually ran at each decision. Native responses and perception were replayed on verified prefixes, with historical inference latency charged and current local runtime measured. All nine reproduced the native response sequence and exact terminal simulator-state fingerprint. Five stacked and four failed. Mean time on these nine was 111.45 s versus 111.60 s for their native controls. No case triggered the revised instruction and no fresh submissions were needed. This repeat tests physical reproducibility with the same planner draws. [Nine endpoints and measured geometry](remeasured/summary.json) · [Simulator runner](../remeasure_handoff.py)

Combining these nine fresh timings with the three previously measured shared-handoff interventions gives the following 12-case comparison. The simulator timings shift slightly from the first table; every decision and physical outcome is identical. FIB and fitted Q again were scored only on complete matching action paths. [Full remeasured analysis](remeasured-analysis.json)

| Policy | Physical stacks | Mean full time | Early replans |
|---|---:|---:|---:|
| Native CaP-X, recorded controls | 8/12 | 121.4 s | 0 |
| QMDP with revised handoff | 8/12 | 111.7 s | 3 |
| FIB with revised handoff | 8/12 | 111.7 s | 3 |
| Fitted Q with revised handoff | 7/12 | 116.7 s | 4 |

The remeasured paired QMDP time saving was 9.6 s per episode (7.9%). The descriptive layout-bootstrap interval for QMDP minus native was −21.9 to +1.8 s. The previous revised-path comparison gave a 9.1 s saving with the same decisions.

### The four shared failures

Each case asked the same simulated Franka to stack red on green. “Shifted” means the support cube was moved during execution. At termination, in each of the four cases the gripper was empty and red's center was 2.0 cm above the tabletop, at table height. QMDP always continued. For the two code-only responses, the native parser requires the REGENERATE marker to dispatch Python; it classified the response as finish. These records establish why execution stopped, and the final displacement is measured directly in the simulator.

| Condition | Horizontal distance between cube centers at termination | Recorded execution |
|---|---:|---|
| Ordinary 801 | 12.1 cm | After the initial block, Gemini returned replacement Python without REGENERATE. The runner stopped and the code was never executed. |
| Shifted 802 | 5.1 cm | After the initial block, Gemini again returned replacement Python without REGENERATE. The runner stopped before the proposed repair. |
| Ordinary 803 | 4.9 cm | Native executed two recovery blocks. Gemini explicitly returned FINISH while the cubes remained unstacked. |
| Shifted 803 | 4.7 cm | Gemini issued five native recovery generations. The episode reached its 1,500-step simulation limit with red on the table. |

These observations do not establish that executing the two skipped responses, or forcing an earlier intervention in any of the four, would have recovered the stack. Both would change the evaluated system. Native's machine-readable decision and each planner reply can be inspected in the [original experiment archive](../final_qmdp_results).
