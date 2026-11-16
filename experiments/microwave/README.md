# Microwave loading and closure

Existing LIBERO-10 task 9: put the yellow-and-white mug in the microwave and
close it. Reuse the LIBERO environment and Molmo service setup documented in
`experiments/drawer/README.md`. CaP-X starts SAM3, GraspNet, and inverse kinematics.

Select the task in a temporary copy of the upstream visual configuration:

```bash
cd /workspace/cap-x
/tmp/capx-libero-venv/bin/python - <<'PY'
from omegaconf import OmegaConf
cfg = OmegaConf.load('env_configs/libero/franka_libero_spatial_0.yaml')
cfg.env.cfg.low_level.suite_name = 'libero_10'
cfg.env.cfg.low_level.task_id = 9
cfg.env.cfg.prompt += (
    '\nUse use_multiview=False in every call to get_object_pose, '
    'sample_grasp_pose, and get_object_3d_points_and_masks_from_language. '
    'This run uses only the agentview camera for object perception.\n'
)
OmegaConf.save(cfg, '/tmp/libero_microwave_multiturn_singleview.yaml')
PY
```

Once Molmo and the OpenRouter proxy are ready, launch one recorded trial:

```bash
cd /workspace/cap-x
MUJOCO_GL=egl PYTHONUNBUFFERED=1 /tmp/capx-libero-venv/bin/python capx/envs/launch.py \
  --config-path /tmp/libero_microwave_multiturn_singleview.yaml \
  --server-url http://127.0.0.1:8110/chat/completions \
  --model google/gemini-3.1-pro-preview \
  --temperature 1.0 --reasoning-effort medium --max-tokens 20480 \
  --use-visual-feedback True --use-legacy-multi-turn-decision-prompt True \
  --total-trials 1 --num-workers 1 --record-video True \
  --output-dir ./outputs/libero_microwave_multiturn_singleview \
  > /tmp/libero_microwave_multiturn_singleview.log 2>&1
```

Outputs:
`/workspace/cap-x/outputs/google_gemini-3.1-pro-preview/libero_microwave_multiturn_singleview/`.
Use a new output directory for another run. The single-camera option avoids the
upstream multi-view point-cloud memory issue. CaP-X uses supplied initial state
0; no added seeding. Videos omit inference waits; use console query timings
for model latency.
