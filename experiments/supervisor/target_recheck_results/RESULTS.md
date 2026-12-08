# Does telling CaP-X why the supervisor interrupted improve recovery?

Three previously inspected shifted layouts shared the same public QMDP observation. We tested the target-recheck hint at the original interruption, leaving the timing of the intervention fixed. Each early request matched its archived hash after removing only the new instruction. Native CaP-X and the original generic early responses are historical matched controls. All new code for the robot came from Gemini 3.1 Pro Preview. [Protocol](PROTOCOL.md) · [Experiment runner](../target_recheck.py)

## One target-recheck draw per layout

The new instruction asked Gemini to remeasure the target before computing the move, obtaining a clear view if needed. All three replacement programs executed a new green-cube pose query. Full times include the shared initial planner call, subsequent native feedback, execution and failed episodes.

| Shifted layout | Native endpoint / seconds | Generic early endpoint / seconds | Target-recheck endpoint / seconds | Stack after first revised block |
|---|---|---|---|---|
| 801 | Stack / 110.9 | Stack / 133.9 | Stack / 259.1 | No |
| 804 | Stack / 175.4 | Stack / 237.1 | Stack / 110.0 | Yes |
| 805 | Stack / 165.7 | Stack / 393.9 | Failed / 207.9 | No |
| All three | 3/3 / 150.7 mean | 3/3 / 255.0 mean | 2/3 / 192.4 mean | 1/3 |

Native and generic early feedback each produced 0/3 stacks at the first scored block boundary. The 801 and 805 target-recheck episodes reached the simulator horizon, scored directly by the physical stack test. Only 801 was stacked at that endpoint. On 804, Gemini carried the grasped red cube to the home pose to clear the camera view, remeasured green, placed red and released it. The next native feedback confirmed completion. This saved 65.4 s relative to native on this checkpoint. The aggregate target-only result was slower and less successful than native. [Original matched controls](../final_qmdp_results/INTERVENTIONS.md) · [801](stale-801-recheck.json) · [804](stale-804-recheck.json) · [805](stale-805-recheck.json)

## Three physical outcomes behind the same observation

- **801:** The close command returned normally. The simulator’s gripper-contact test was false at interruption and at release in the first revised block. Red stayed near table height. The program refreshed green and carried an empty gripper toward it. Native’s first post-miss recovery remeasured both cubes and attempted a new grasp. [Physical trace](stale-801-recheck-physical.json)
- **804:** Red was grasped at interruption. The old generic replacement copied its obsolete green pose. The target-recheck replacement obtained a fresh measurement, and the stack survived release and withdrawal. [Physical trace](stale-804-recheck-physical.json)
- **805:** Red was grasped, and remeasuring green produced an aligned placement. After the gripper opened, the physical stack test passed and the cube centers were 0.54 cm apart horizontally. During the direct home motion they moved 6.11 cm apart and the stack test failed. In a separate offline simulator control, we replayed the same program and perception to the same release state and kept the existing arm and open-gripper commands for the same 47 simulator steps. The stack stayed intact on 47/47 steps and remained 0.54 cm apart. This isolates the effect of the home motion at this release state. The hold was a mechanical diagnostic and contributes no policy episode to the reported results. [Matched hold/home control](release-stability-805.json) · [Control runner](../release_stability.py)

## Exploratory possession and withdrawal prompt

After examining the above episodes, we tested the same combined instruction on 801 and 805, both of which had the public red-cube state “unknown” after a returned close. It asked for a short lift to check possession, reacquisition if needed, a fresh target pose, and a vertical withdrawal or block exit after release. Privileged simulator contact and stack labels were used solely for scoring.

| Layout | First revised block | Full episode | Observed behavior |
|---|---|---|---|
| 801 | Unstacked | Stacked / 142.3 s | Lifted and measured red, then proceeded without testing whether it had risen or attempting another grasp. Subsequent native feedback recovered. |
| 805 | Stacked | Stacked / 123.1 s | Lifted, checked red, remeasured green, placed it and withdrew vertically. The stack survived and native feedback returned FINISH. |

These two exploratory runs were selected after observing failures. The result on 805 was 42.6 s faster than its native run. Each comparison uses a single stochastic planner draw, and the successful 804 and 805 results used different wording. [801 follow-up](stale-801-grasp-recheck.json) · [805 follow-up](stale-805-grasp-recheck.json)

## Explicit conditional on 801

With the last authorized call, we required an executable if/else comparing red’s measured height before and after the lift. The measured height changed by less than 1 mm, so the generated code took the missed-grasp branch, reopened the gripper, remeasured red, sampled another grasp, closed and lifted. The simulator confirmed red was grasped and its center was 16.4 cm above the table at block exit. The program handed control back for native feedback before placement. This is a verified grasp repair. Final stacking success and full time for this wording are unmeasured. [Physical trace](stale-801-explicit-reacquire-physical.json) · [Executed perception tape](stale-801-explicit-reacquire-tape.json)

All 18 additional submissions returned: 12 in the target-only comparison, five in the two combined-prompt rollouts and one in the explicit-branch diagnostic. The matched stationary control used cached responses only. Eleven offline prompt and QMDP regression tests passed. These selected-case results show that telling the planner what to verify can change its actions and that both stale pose and downstream execution errors matter. They do not establish an average benefit for a single frozen policy on new layouts. [Case-level results](analysis.json)
