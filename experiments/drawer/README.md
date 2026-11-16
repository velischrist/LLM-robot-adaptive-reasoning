# Drawer insertion and closure

Use the existing LIBERO-10 task 3: put the black bowl in the bottom drawer of
the cabinet and close it. Run through CaP-X's visual API and multi-turn loop.

## Setup

LIBERO needs its own environment because it uses a different Robosuite fork.
Use local temporary storage for the environment to avoid shared-filesystem import
delays; recreate it after a machine restart if needed:

```bash
cd /workspace/cap-x
git submodule update --init capx/third_party/LIBERO-PRO capx/third_party/libero_dependencies/robosuite
UV_CACHE_DIR=/tmp/capx-molmo-uv-cache uv venv /tmp/capx-libero-venv --python 3.12
UV_CACHE_DIR=/tmp/capx-molmo-uv-cache UV_PROJECT_ENVIRONMENT=/tmp/capx-libero-venv \
uv sync --frozen --extra libero --extra contactgraspnet --index-url https://pypi.org/simple
```

For headless initialization, create `~/.libero/config.yaml` if it does not exist:

```yaml
assets: /workspace/cap-x/capx/third_party/LIBERO-PRO/libero/libero/assets
bddl_files: /workspace/cap-x/capx/third_party/LIBERO-PRO/libero/libero/bddl_files
benchmark_root: /workspace/cap-x/capx/third_party/LIBERO-PRO/libero/libero
datasets: /workspace/cap-x/capx/third_party/LIBERO-PRO/libero/datasets
init_states: /workspace/cap-x/capx/third_party/LIBERO-PRO/libero/libero/init_files
```

Start the OpenRouter proxy as described in `CAPX_GUIDE.md`. Install the isolated
Molmo environment as described in `experiments/nut_assembly/README.md`, then start
it with eager loading for the shared model cache:

```bash
HF_HUB_ENABLE_HF_TRANSFER=0 /tmp/capx-molmo-venv/bin/vllm serve allenai/Molmo2-8B \
  --safetensors-load-strategy eager \
  --host 127.0.0.1 --port 8122 --dtype bfloat16 \
  --max-model-len 8192 --max-num-batched-tokens 8192 \
  --limit-mm-per-prompt '{"image":1,"video":0}' \
  --gpu-memory-utilization 0.65 --max-num-seqs 1 \
  --enforce-eager --trust-remote-code
```

Wait for Molmo to be ready. CaP-X starts SAM3, GraspNet, and inverse kinematics
from its existing YAML.

## Run

Select the drawer task in a temporary copy of the upstream visual configuration.
Use the existing single-camera API option to avoid the large all-pairs
point-cloud allocation in upstream multi-view perception:

```bash
cd /workspace/cap-x
.venv/bin/python - <<'PY'
from omegaconf import OmegaConf
cfg = OmegaConf.load('env_configs/libero/franka_libero_spatial_0.yaml')
cfg.env.cfg.low_level.suite_name = 'libero_10'
cfg.env.cfg.low_level.task_id = 3
cfg.env.cfg.prompt += (
    '\nUse use_multiview=False in every call to get_object_pose, '
    'sample_grasp_pose, and get_object_3d_points_and_masks_from_language. '
    'This run uses only the agentview camera for object perception.\n'
)
OmegaConf.save(cfg, '/tmp/libero_drawer_multiturn_singleview.yaml')
PY

MUJOCO_GL=egl PYTHONUNBUFFERED=1 /tmp/capx-libero-venv/bin/python capx/envs/launch.py \
  --config-path /tmp/libero_drawer_multiturn_singleview.yaml \
  --server-url http://127.0.0.1:8110/chat/completions \
  --model google/gemini-3.1-pro-preview \
  --temperature 1.0 --reasoning-effort medium --max-tokens 20480 \
  --use-visual-feedback True --use-legacy-multi-turn-decision-prompt True \
  --total-trials 1 --num-workers 1 --record-video True \
  --output-dir ./outputs/libero_drawer_multiturn_singleview \
  > /tmp/libero_drawer_multiturn_singleview.log 2>&1
```

Results and videos go under
`/workspace/cap-x/outputs/google_gemini-3.1-pro-preview/libero_drawer_multiturn_singleview/`.
Use a new output directory for another run. CaP-X uses the task's supplied
initial state at index 0 (bottom drawer already open); no additional seeding is
introduced. Videos omit
inference waits; use console timings for model latency.

Pinned dependencies: CaP-X `53e9966d7a8e2fa7494676772bccc35280f5c0ed`, LIBERO-PRO
`5368540790fde9a18584d64105ec5ac16d8926bd`, LIBERO's Robosuite
`a498b087d4bc5a3981e3d27030d09bc537a537f3`.
