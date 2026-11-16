# CaP-X simulation guide

CaP-X checkout: `/workspace/cap-x`. Use its installed `.venv` environment.

## Run a task

Start the OpenRouter proxy in a separate terminal. The existing `.openrouterkey` file supplies the API key.

```bash
cd /workspace/cap-x
.venv/bin/python capx/serving/openrouter_server.py \
  --key-file .openrouterkey --host 127.0.0.1 --port 8110
```

Then run one Franka cube-stacking trial with multi-turn visual feedback:

```bash
cd /workspace/cap-x
MUJOCO_GL=egl \
PYTHONPATH="/workspace/LLM-robot-adaptive-reasoning:${PYTHONPATH:-}" \
.venv/bin/python capx/envs/launch.py \
  --config-path env_configs/cube_stack/franka_robosuite_cube_stack_multiturn_vf.yaml \
  --server-url http://127.0.0.1:8110/chat/completions \
  --model google/gemini-3.1-pro-preview \
  --temperature 1.0 \
  --reasoning-effort medium \
  --max-tokens 20480 \
  --total-trials 1 \
  --num-workers 1 \
  --record-video True \
  --output-dir ./outputs/static_cube_stack_multiturn
```

For the disturbed task, change `--config-path` to `/workspace/LLM-robot-adaptive-reasoning/experiments/cube_disturbance/disturbed_cube_stack_multiturn.yaml` and `--output-dir` to `./outputs/disturbed_cube_stack_multiturn`.

For restacking, use the existing
`env_configs/cube_restack/franka_robosuite_cube_restack_multiturn_vf.yaml`
and a separate output directory. No project YAML or Python adapter is needed.
Use unmodified upstream cube-stack and restacking environments: our previous
cube-placement seeding changes have been removed. Upstream trial IDs do not
guarantee reproducible initial cube placement.

## Structure

- **Configuration:** YAML selects the simulator, task instructions, APIs, and feedback settings.
- **Task:** `capx/envs/tasks/franka/franka_pick_place.py` defines the default cube-stacking instruction.
- **Simulation:** `capx/envs/simulators/robosuite_cubes.py` provides the cube environment; `robosuite_base.py` handles robot motion.
- **Agent loop:** `capx/envs/trial.py` generates and executes Python. Multi-turn mode supplies feedback after each code block; the LLM can regenerate or finish, within a turn limit.
- **Our experiment:** `experiments/cube_disturbance/` in this repository adds one scheduled cube displacement.

## Outputs

Results are under `/workspace/cap-x/outputs/google_gemini-3.1-pro-preview/<output-name>/`. Each trial folder contains `code.py`, `all_responses.json`, `summary.txt`, and videos. The run folder contains `summaries.txt`.

Videos omit inference waits; use logged durations to assess execution time.
