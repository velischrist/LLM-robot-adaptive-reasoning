# Data available before the targeted collection

| Main-study split | Independent initial programs | Ordinary/shifted cases | Full policy rollouts |
|---|---:|---:|---:|
| Training (40–51) | 12 | 24 | 72 |
| Validation (100–102) | 3 | 6 | 36 |
| Original test (200–205) | 6 | 12 | 72 |
| Expanded test (220–235) | 16 | 32 | 224 |
| Total | 37 | 74 | 404 |

A rollout is an executed policy from reset to the physical endpoint. Multiple policies can replay the same program, planner responses, and physical actions. Ordinary and shifted runs on one layout start with the same generated Python. The two main archives contain 416 planner responses in total. Neither responses nor individual pre-motion observations are independent programs.

- Original fitted Q, QMDP and FIB used 20 eligible paths and 48 carry transitions from four training programs.
- The later Q refit used 48 paths and 128 carry transitions across all 12 designated training programs. These paths include native-policy Continue and alternative Replan outcomes. Shared prefix transitions are skipped when adding an intervention suffix.
- The one-intervention supervisor used 14 matched pairs. The separate failure predictor used 459 pre-motion observations in 78 decision-bearing training blocks across the 12 programs. Those samples answer different prediction questions and overlap physically.
- Earlier exploratory archives are separate. Examples include a binary pilot on six other programs, nine paired branches in a three-program shift-on-close variant, and older Quick Fix/reverse-stacking work. These use other collection protocols, or measure checkpoint continuations. They are excluded from the count above and the main Q fits.

[Original audit](../sequential_results/study-provenance.json) · [Expanded audit](../expanded_results/study-provenance.json) · [Offline fit and transitions](../offline_q_results/selection.json)
