# Cube stacking with a disturbance

Place red on green. The green cube moves 6 cm once, at 3 simulation seconds
after reset settling. The displacement direction uses `disturbance_seed: 0`;
initial cube placement uses upstream randomness. Simulation time pauses during
inference. The disturbance is a position edit, not a physical push.

Start the OpenRouter proxy as described in `CAPX_GUIDE.md`, then run:

```bash
cd /workspace/cap-x
MUJOCO_GL=egl PYTHONPATH=/workspace/LLM-robot-adaptive-reasoning \
.venv/bin/python capx/envs/launch.py \
  --config-path /workspace/LLM-robot-adaptive-reasoning/experiments/cube_disturbance/disturbed_cube_stack_multiturn.yaml \
  --server-url http://127.0.0.1:8110/chat/completions \
  --model google/gemini-3.1-pro-preview \
  --temperature 1.0 --reasoning-effort medium --max-tokens 20480 \
  --total-trials 1 --num-workers 1 --record-video True \
  --output-dir ./outputs/disturbed_cube_stack_multiturn
```

Results and videos are saved under
`/workspace/cap-x/outputs/google_gemini-3.1-pro-preview/disturbed_cube_stack_multiturn/`.
Videos omit inference waits; use console timings for model latency.

The simulator writes each applied or cancelled shift to its own JSON file in
`experiments/cube_disturbance/outputs/events/` under the project root.
Reset info records the file path. The file records the exact requested and
applied movement and cube positions when the shift occurs. Writing directly
to the file keeps this telemetry out of CaP-X's model-facing console output.

For single-generation execution, use `disturbed_cube_stack.yaml` instead and
choose a different output directory. The custom Python environment and YAMLs
are needed to add the scheduled displacement to CaP-X's cube-stacking task.
