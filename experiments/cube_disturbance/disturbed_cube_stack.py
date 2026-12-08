"""One scheduled displacement of the green cube in CaP-X's Stack environment.

Uses CaP-X revision 53e9966d7a8e2fa7494676772bccc35280f5c0ed and its
dependencies. Run from the CaP-X checkout so its controller path resolves:

    MUJOCO_GL=egl PYTHONPATH=/workspace/LLM-robot-adaptive-reasoning:$PYTHONPATH \
        .venv/bin/python /workspace/LLM-robot-adaptive-reasoning/experiments/cube_disturbance/disturbed_cube_stack.py

For policy rollouts, use experiments/cube_disturbance/disturbed_cube_stack.yaml
or disturbed_cube_stack_multiturn.yaml in that folder as the CaP-X launch
config, with the same PYTHONPATH pointing to the project root. No policy or
upstream source changes are required. Save demo videos with --video-path,
for example to experiments/cube_disturbance/outputs/disturbance_demo.mp4
under this project.

Time starts after reset settling. The first control step reaching 3 simulation
seconds moves cubeB by 6 cm in a seeded random horizontal direction. This is
a position edit, not a physical push. Completed tasks cancel the pending move.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from uuid import uuid4

import numpy as np

from capx.envs.simulators.robosuite_cubes import FrankaRobosuiteCubesLowLevel


class DisturbedCubeStack(FrankaRobosuiteCubesLowLevel):
    """Drop-in cube environment with a policy-independent, one-shot disturbance."""

    def __init__(
        self,
        disturbance_time_s: float = 3.0,
        displacement_m: float = 0.06,
        disturbance_seed: int = 0,
        experiment_log_dir: str | Path | None = None,
        **kwargs,
    ):
        if not math.isfinite(disturbance_time_s) or disturbance_time_s <= 0:
            raise ValueError("disturbance_time_s must be finite and positive")
        if not math.isfinite(displacement_m) or displacement_m <= 0:
            raise ValueError("displacement_m must be finite and positive")
        self.disturbance_time_s = disturbance_time_s
        self.displacement_m = displacement_m
        self.disturbance_seed = disturbance_seed
        self.experiment_log_dir = (
            Path(experiment_log_dir) if experiment_log_dir is not None
            else Path(__file__).with_name("outputs") / "events"
        )
        self._disturbance_pending = False
        self.disturbance_events = []
        super().__init__(**kwargs)

    def reset(self, *, seed=None, options=None):
        self._disturbance_pending = False
        obs, info = super().reset(seed=seed, options=options)
        self._disturbance_start = float(self.robosuite_env.sim.data.time)
        # Separate from object-placement randomness; identical seed gives identical
        # requested direction across policies, regardless of their actions.
        rng = np.random.default_rng(self.disturbance_seed)
        angle = rng.uniform(0.0, 2.0 * np.pi)
        self._displacement_xy = self.displacement_m * np.array(
            [np.cos(angle), np.sin(angle)]
        )
        self.disturbance_events = []
        self._disturbance_pending = True
        self._reset_seed = seed
        self.experiment_log_path = self.experiment_log_dir / f"shift-{seed}-{uuid4().hex}.json"
        info["disturbance"] = {
            "cube": "cubeB",
            "scheduled_time_s": self.disturbance_time_s,
            "displacement_m": self.displacement_m,
            "disturbance_seed": self.disturbance_seed,
            "reset_seed": seed,
            "experiment_log": str(self.experiment_log_path),
            "timing": "simulation time since reset settling; paused during inference",
        }
        return obs, info

    def _do_robosuite_step(self, action):
        super()._do_robosuite_step(action)
        if not self._disturbance_pending:
            return
        elapsed = float(self.robosuite_env.sim.data.time) - self._disturbance_start
        if self.task_completed():
            self._disturbance_pending = False
            self._log_event({"status": "cancelled_task_complete", "time_s": elapsed})
            return
        if elapsed + 1e-9 < self.disturbance_time_s:
            return

        env = self.robosuite_env
        sim = env.sim
        joint = env.cubeB.joints[0]
        pose = sim.data.get_joint_qpos(joint).copy()
        before = pose[:3].copy()
        # Bound the cube's horizontal footprint, including rotation, to the table.
        rotation = sim.data.body_xmat[env.cubeB_body_id].reshape(3, 3)
        half_extent_xy = (np.abs(rotation) @ np.asarray(env.cubeB.size))[:2]
        table_center = np.asarray(env.table_offset)[:2]
        margin = np.asarray(env.table_full_size)[:2] / 2 - half_extent_xy
        if np.any(margin <= 0):
            raise ValueError("Green cube does not fit within the tabletop bounds")
        pose[:2] = np.clip(
            pose[:2] + self._displacement_xy,
            table_center - margin,
            table_center + margin,
        )
        # Preserve height, orientation, and velocity. Contacts are resolved by
        # subsequent physics steps; this does not model an applied force.
        sim.data.set_joint_qpos(joint, pose)
        sim.forward()
        env._get_observations(force_update=True)
        self._disturbance_pending = False
        self._log_event({
            "status": "applied",
            "time_s": elapsed,
            "scheduled_time_s": self.disturbance_time_s,
            "disturbance_seed": self.disturbance_seed,
            "requested_delta_xy_m": self._displacement_xy.tolist(),
            "before_xyz_m": before.tolist(),
            "after_xyz_m": pose[:3].tolist(),
            "actual_delta_xy_m": (pose[:2] - before[:2]).tolist(),
        })

    def _log_event(self, event):
        # Native CaP-X forwards the block's stdout and stderr to the model.
        # Write evaluator telemetry directly to its per-episode file.
        self.experiment_log_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.experiment_log_path.with_suffix(".tmp")
        record = {
            "reset_seed": self._reset_seed,
            "disturbance_seed": self.disturbance_seed,
            "cube_disturbance": event,
        }
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
        tmp.replace(self.experiment_log_path)
        self.disturbance_events.append(event)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--disturbance-seed", type=int, default=0)
    parser.add_argument("--time-s", type=float, default=3.0)
    parser.add_argument("--displacement-m", type=float, default=0.06)
    parser.add_argument("--duration-s", type=float, default=6.0)
    parser.add_argument("--video-path", type=Path, help="Save an MP4 of the standalone demo")
    args = parser.parse_args()
    if not math.isfinite(args.duration_s) or args.duration_s <= args.time_s:
        parser.error("--duration-s must be finite and greater than --time-s")
    env = DisturbedCubeStack(
        disturbance_time_s=args.time_s,
        displacement_m=args.displacement_m,
        disturbance_seed=args.disturbance_seed,
        privileged=True,
        enable_render=args.video_path is not None,
    )
    try:
        _, info = env.reset(seed=args.seed)
        print(json.dumps({"demo_configuration": info["disturbance"]}), flush=True)
        if args.video_path is not None:
            env._subsample_rate = 1
            env.enable_video_capture(True)
        start = float(env.robosuite_env.sim.data.time)
        while float(env.robosuite_env.sim.data.time) - start < args.duration_s:
            env._step_once()  # Hold the robot at its reset pose; no LLM or API servers.
        if len(env.disturbance_events) != 1:
            raise RuntimeError("Expected exactly one disturbance event")
        if args.video_path is not None:
            import imageio.v2 as imageio

            args.video_path.parent.mkdir(parents=True, exist_ok=True)
            fps = env.robosuite_env.control_freq / env._subsample_rate
            imageio.mimwrite(
                args.video_path,
                env.get_video_frames(),
                fps=fps,
                codec="libx264",
            )
            print(json.dumps({"video_path": str(args.video_path.resolve()), "fps": fps}))
    finally:
        env.robosuite_env.close()


if __name__ == "__main__":
    main()
