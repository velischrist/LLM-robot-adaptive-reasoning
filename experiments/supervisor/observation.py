"""Step 4 policy inputs. Distances are in metres in the robot base frame."""

import cv2
import numpy as np


def read_sensors(env):
    """Render a fresh RGB-D frame and read the measured Franka tool pose."""
    import viser.transforms as vtf

    low = env.low_level_env
    sim = low.robosuite_env.sim
    name = low.save_camera_name
    rgb, depth = sim.render(camera_name=name, width=low._render_width,
                            height=low._render_height, depth=True)
    packet = {name + "_image": rgb, name + "_depth": depth[..., None]}
    low._process_camera_observations(packet)
    # Read the same site and finger encoder as robosuite's eef_pos,
    # eef_quat_site and gripper_qpos sensors, even after a blocking motion.
    panda = low.robosuite_env.robots[0]
    arm = panda.arms[0]
    site = panda.eef_site_id[arm]
    world_grip = vtf.SE3.from_rotation_and_translation(
        vtf.SO3.from_matrix(sim.data.site_xmat[site].reshape(3, 3)), sim.data.site_xpos[site])
    tcp = vtf.SE3(wxyz_xyz=low.base_link_wxyz_xyz).inverse() @ world_grip
    finger = sim.data.qpos[panda._ref_gripper_joint_pos_indexes[arm][0]]
    return packet[name], np.r_[tcp.translation(), tcp.rotation().wxyz, finger / low.gripper_metric_length]


def cube_estimates(camera):
    """Midpoint of the visible colored surface in calibrated RGB-D."""
    hue, sat, value = cv2.split(cv2.cvtColor(camera["images"]["rgb"], cv2.COLOR_RGB2HSV))
    depth = camera["images"]["depth"].squeeze(-1)
    valid = (sat >= 90) & (value >= 40) & np.isfinite(depth) & (depth > 0)
    color_masks = {"red": (hue <= 7) | (hue >= 173), "green": (hue >= 40) & (hue <= 85)}
    K, pose = camera["intrinsics"], camera["pose_mat"]
    estimates = {}
    for color, mask in color_masks.items():
        count, labels, stats, _ = cv2.connectedComponentsWithStats((valid & mask).astype("uint8"))
        estimates[color] = None
        if count <= 1:
            continue
        label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        if stats[label, cv2.CC_STAT_AREA] < 16:
            continue
        y, x = np.where(labels == label)
        z = depth[y, x]
        xyz = np.column_stack(((x - K[0, 2]) * z / K[0, 0],
                               (y - K[1, 2]) * z / K[1, 1], z))
        base = xyz @ pose[:3, :3].T + pose[:3, 3]
        estimates[color] = np.mean(np.percentile(base, [5, 95], axis=0), axis=0).tolist()
    return estimates


def call_fields(call):
    pose = call is not None and call.name == "goto_pose"
    args = call.arguments if pose else {}
    return {"tool": call.name if call else None, "present": call is not None,
            "pose_args_valid": pose, "xyz": args.get("position"),
            "wxyz": args.get("quaternion_wxyz"), "z_approach": args.get("z_approach")}


def difference(now, before):
    if now is None or before is None:
        return None
    return (np.asarray(now) - np.asarray(before)).tolist()


class ObservationHistory:
    def __init__(self):
        self.last_seen = {}
        self.previous = None

    def build(self, checkpoint, estimates, gripper, observed_s, previous_choice):
        cubes = {}
        deltas = {}
        for color, xyz in estimates.items():
            visible = xyz is not None
            if visible:
                self.last_seen[color] = (xyz, observed_s)
            last, when = self.last_seen.get(color, (None, None))
            cubes[color] = {"xyz": last, "visible": visible, "estimate_valid": last is not None,
                            "age_s": observed_s - when if when is not None else None}
            before = self.previous["cubes"][color] if self.previous else None
            deltas[color] = difference(xyz, before["xyz"] if before and before["visible"] else None)
        pose_ok = gripper is not None and np.isfinite(gripper).all()
        grip = {"valid": bool(pose_ok), "xyz": gripper[:3].tolist() if pose_ok else None,
                "wxyz": gripper[3:7].tolist() if pose_ok else None,
                "opening": float(gripper[7]) if pose_ok else None}
        before = self.previous["gripper"] if self.previous else {}
        deltas["gripper"] = difference(grip["xyz"], before.get("xyz"))
        deltas["opening"] = difference(grip["opening"], before.get("opening"))
        last, outcome = checkpoint.history[-1] if checkpoint.history else (None, None)
        z = {"pending": call_fields(checkpoint.pending), "choices": list(checkpoint.choices),
             "cubes": cubes, "gripper": grip, "previous_call": call_fields(last),
             "previous_call_returned": None if last is None else outcome == "returned",
             "previous_choice": previous_choice, "delta": deltas,
             "delta_valid": {name: value is not None for name, value in deltas.items()}}
        self.previous = z
        return z
