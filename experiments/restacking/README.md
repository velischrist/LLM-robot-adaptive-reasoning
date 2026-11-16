# Restacking

Green starts on red. Place red on green and release it.
Use CaP-X's existing multi-turn visual-feedback task directly.

Start the OpenRouter proxy as described in `CAPX_GUIDE.md`, then run:

```bash
cd /workspace/cap-x
MUJOCO_GL=egl .venv/bin/python capx/envs/launch.py \
  --config-path env_configs/cube_restack/franka_robosuite_cube_restack_multiturn_vf.yaml \
  --server-url http://127.0.0.1:8110/chat/completions \
  --model google/gemini-3.1-pro-preview \
  --temperature 1.0 --reasoning-effort medium --max-tokens 20480 \
  --total-trials 1 --num-workers 1 --record-video True \
  --output-dir ./outputs/restacking_multiturn
```

Results and videos are saved under
`/workspace/cap-x/outputs/google_gemini-3.1-pro-preview/restacking_multiturn/`.
Initial placement uses upstream randomness, without added seeding.
Videos omit inference waits; use console timings for model latency.
