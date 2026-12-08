"""Training-only reverse-stack stress test; events are visible only to the evaluator."""

import numpy as np
from unittest.mock import patch


def install(taps, low, seed, events):
    arena = low.robosuite_env
    sim = arena.sim
    initial_red = sim.data.body_xpos[arena.cubeA_body_id].copy()
    initial_green = sim.data.body_xpos[arena.cubeB_body_id].copy()
    servo, step = low._set_gripper, low._do_robosuite_step
    angle = np.random.default_rng(seed - 1).uniform(0, 2 * np.pi)
    shift = .06 * np.array([np.cos(angle), np.sin(angle)])
    missed = shifted = False

    def gripper(fraction):
        nonlocal missed
        if not missed and fraction == 0:
            missed = True
            events.append(dict(step=low._sim_step_count, event="first close stayed open"))
            return servo(1.)
        return servo(fraction)

    def advance(action):
        nonlocal shifted
        step(action)
        red = sim.data.body_xpos[arena.cubeA_body_id]
        green = sim.data.body_xpos[arena.cubeB_body_id]
        # A late shift occurs only after green was set aside and red is in transit.
        if (shifted or not missed or red[2]-initial_red[2] < .035
                or np.linalg.norm(red[:2]-initial_red[:2]) < .035
                or np.linalg.norm(green[:2]-initial_green[:2]) < .06):
            return
        joint = arena.cubeB.joints[0]
        pose = sim.data.get_joint_qpos(joint).copy()
        before = pose[:2].copy()
        rotation = sim.data.body_xmat[arena.cubeB_body_id].reshape(3, 3)
        margin = np.array(arena.table_full_size[:2])/2 - (abs(rotation) @ arena.cubeB.size)[:2]
        center = np.array(arena.table_offset[:2])
        pose[:2] = np.clip(before + shift, center-margin, center+margin)
        sim.data.set_joint_qpos(joint, pose)
        sim.forward()
        arena._get_observations(force_update=True)
        shifted = True
        events.append(dict(step=low._sim_step_count, event="green shifted during red transfer",
                           evaluator_delta_xy=(pose[:2]-before).tolist()))

    taps.enter_context(patch.object(low, "_set_gripper", gripper))
    taps.enter_context(patch.object(low, "_do_robosuite_step", advance))
