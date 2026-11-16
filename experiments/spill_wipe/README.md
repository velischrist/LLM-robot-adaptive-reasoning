# Spill wiping

Wipe the brown spill using the sponge already attached to the gripper.
Start the OpenRouter proxy as described in `CAPX_GUIDE.md`, then run:

```bash
cd /workspace/cap-x
MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/python capx/envs/launch.py \
  --config-path env_configs/spill_wipe/franka_robosuite_spill_wipe_multiturn_vf.yaml \
  --server-url http://127.0.0.1:8110/chat/completions \
  --model google/gemini-3.1-pro-preview \
  --temperature 1.0 --reasoning-effort medium --max-tokens 20480 \
  --total-trials 1 --num-workers 1 --record-video True \
  --output-dir ./outputs/spill_wipe_multiturn_pilot \
  > /tmp/spill_wipe_multiturn_pilot.log 2>&1
```

CaP-X starts SAM3 and inverse kinematics. Results and videos go under
`/workspace/cap-x/outputs/google_gemini-3.1-pro-preview/spill_wipe_multiturn_pilot/`.
Use a new output directory for another run. Initial placement uses upstream
randomness, without added seeding. Videos omit inference waits; use console
query durations for model latency.
