# Nut assembly

Grasp the square nut by its handle and insert it onto the square peg.
Use CaP-X's existing multi-turn visual-feedback task directly.

Start the OpenRouter proxy as described in `CAPX_GUIDE.md`. This task also
requires a Molmo pointing service on port 8122; the task YAML does not start it.
The following uses an isolated temporary environment, without changing CaP-X:

```bash
uv venv --python /workspace/cap-x/.venv/bin/python /tmp/capx-molmo-venv
UV_CACHE_DIR=/tmp/capx-molmo-uv-cache uv pip install \
  --python /tmp/capx-molmo-venv/bin/python \
  --index-url https://pypi.org/simple 'vllm==0.15.0'
HF_HUB_ENABLE_HF_TRANSFER=0 /tmp/capx-molmo-venv/bin/vllm serve allenai/Molmo2-8B \
  --host 127.0.0.1 --port 8122 --dtype bfloat16 \
  --max-model-len 8192 --max-num-batched-tokens 8192 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.65 --max-num-seqs 1 \
  --enforce-eager --trust-remote-code
```

Wait for the service to be ready. In another terminal, run:

```bash
cd /workspace/cap-x
MUJOCO_GL=egl PYTHONUNBUFFERED=1 .venv/bin/python capx/envs/launch.py \
  --config-path env_configs/nut_assembly/franka_robosuite_nut_assembly_multiturn_vf.yaml \
  --server-url http://127.0.0.1:8110/chat/completions \
  --model google/gemini-3.1-pro-preview \
  --temperature 1.0 --reasoning-effort medium --max-tokens 20480 \
  --total-trials 1 --num-workers 1 --record-video True \
  --output-dir ./outputs/nut_assembly_multiturn_pilot \
  > /tmp/nut_assembly_multiturn_pilot.log 2>&1
```

CaP-X starts the SAM3 and inverse-kinematics services. Results and videos go under
`/workspace/cap-x/outputs/google_gemini-3.1-pro-preview/nut_assembly_multiturn_pilot/`.
Initial placement uses upstream randomness, without added seeding.
Videos omit inference waits; use console timings for model latency.

The upstream visual API uses image-based localization but obtains the square
peg's orientation from simulator state.
