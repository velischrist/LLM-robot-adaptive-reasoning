# Revised interruption instructions on shifted layout 238

At simulator step 156, the Franka held red and was about to move toward green using a saved pose. We replayed this interruption three times using the same model, image, simulator state, pending motion, and program history. The only change to the request was a paragraph explaining that the supervisor had paused before the pending action, asking the planner to reassess the scene, and reserving FINISH for a physically completed goal. Removing this paragraph reproduced the archived request hash.

| Reply | Native parser decision | Physical stack at scoring | Planner response time |
|---|---|---|---:|
| [Archived original](../third_carry_results/stale-238-learner.json) | Finish | No, episode ended | 22.6 s |
| [Revised 1](draw-1.json) | Regenerate | Yes, after one block | 55.9 s |
| [Revised 2](draw-2.json) | Regenerate | Yes, after one block | 46.8 s |
| [Revised 3](draw-3.json) | Regenerate | Yes, after one block | 53.0 s |

The archived reply supplied placement code but omitted the literal REGENERATE token. CaP-X interpreted it as Finish and stopped before running that code. All three revised replies began with REGENERATE. Each remeasured green’s pose and placed red on it. The simulator confirmed the stack when control next returned for automatic feedback. The three early planner submissions were the only fresh calls. Timing covers each planner response only.

This diagnostic used one checkpoint selected for a prior failure and one archived original response. It shows a reproducible recovery at that checkpoint. The independent held-out comparison remains the basis for claims about supervisor success and total episode time. [Protocol](PROTOCOL.md)
