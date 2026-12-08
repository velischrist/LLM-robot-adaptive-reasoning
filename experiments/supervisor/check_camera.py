"""Verify both public Franka perception tools on a moved cube in headless mode."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .checkpoint import reset_stack_fixture
from .observation import read_sensors
from .pilot import environment, save


def check(env):
    reset_stack_fixture(env, 1)
    low = env.low_level_env
    api = env._apis["FrankaControlApi"]
    robot = low.robosuite_env
    sim = robot.sim
    joint = robot.cubeB.joints[0]
    results = []
    for tool, shift in (("get_object_pose", (0., -.08)), ("sample_grasp_pose", (-.08, 0.))):
        stale = low.get_observation()[low.save_camera_name]["images"]
        pose = sim.data.get_joint_qpos(joint).copy()
        pose[:2] += shift
        sim.data.set_joint_qpos(joint, pose)
        sim.forward()
        current = read_sensors(env)[0]["images"]
        for field in ("rgb", "depth"):
            if np.array_equal(stale[field], current[field], equal_nan=True):
                raise AssertionError(f"Fixture did not change {field} before {tool}")
        segment = api.sam3_seg_fn

        def verify_pixels(rgb, **kwargs):
            np.testing.assert_array_equal(rgb, current["rgb"])
            return segment(rgb, **kwargs)

        with patch.object(api, "sam3_seg_fn", side_effect=verify_pixels) as checked:
            position = api.functions()[tool]("green cube")[0]
            checked.assert_called_once()
        obs = low.get_observation()
        np.testing.assert_allclose(obs[low.save_camera_name]["images"]["depth"],
                                   current["depth"], atol=1e-6, rtol=0, equal_nan=True)
        truth = obs["cube_poses"]["secondary"][:3]
        error = float(np.linalg.norm(position[:2] - truth[:2]))
        if error >= .04:
            raise AssertionError(f"{tool} returned a point {error:.3f} m from green horizontally")
        results.append(dict(tool=tool, shift_xy_m=shift, returned_xyz_m=position.tolist(),
                            green_xyz_m=truth.tolist(), horizontal_error_m=error,
                            current_rgb_and_depth=True))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    env = environment("ordinary", 1)
    try:
        save(args.output, check(env))
    finally:
        env.low_level_env.robosuite_env.close()
