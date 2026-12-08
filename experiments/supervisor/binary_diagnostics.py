"""Verify physical states at early Replan and release using file-only episode replays."""

import json
from functools import wraps
from math import dist
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import binary_comparison as batch
from .checkpoint import physics_state
from .pilot import save


def main():
    root = batch.OUT
    examples = []
    for pair in batch.read(root / "summary.json")["pairs"]:
        if not pair["rule"]["interventions"]:
            continue
        case, seed = pair["case"], pair["seed"]
        key = f"{case}-{seed}-rule"
        original = batch.read(root / (key+".json"))
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            (directory / "generations").symlink_to(root / "generations")
            for arm in ("native", "rule"):
                copy2(root / f"{case}-{seed}-{arm}-tape.json", directory)
            samples = []
            record = batch.record_episode

            def observe(env, initial, policy, plan, **kwargs):
                low = env.low_level_env
                api = env._apis["FrankaControlApi"]
                def snapshot(label):
                    sim = low.robosuite_env
                    xyz = low.get_observation()["cube_poses"]
                    samples.append(dict(stage=label, step=low._sim_step_count, state=physics_state(low),
                                        red_grasped=bool(sim._check_grasp(gripper=sim.robots[0].gripper, object_geoms=sim.cubeA)),
                                        red_green_xy_cm=100*dist(xyz["primary"][:2], xyz["secondary"][:2]),
                                        red_above_green_cm=float(100*(xyz["primary"][2]-xyz["secondary"][2])),
                                        physical_stack=bool(low.task_completed())))
                def decide(z):
                    action = policy(z)
                    if action == "replan":
                        snapshot("before interruption")
                    return action
                funcs = api.functions()
                open_gripper = funcs["open_gripper"]
                @wraps(open_gripper)
                def release(*a, **kw):
                    result = open_gripper(*a, **kw)
                    if samples and samples[-1]["stage"] == "before interruption":
                        snapshot("after first release")
                    return result
                funcs["open_gripper"] = release
                home_pose = funcs["home_pose"]
                @wraps(home_pose)
                def retreat(*a, **kw):
                    result = home_pose(*a, **kw)
                    if samples and samples[-1]["stage"] == "after first release":
                        snapshot("after first retreat")
                    return result
                funcs["home_pose"] = retreat
                with patch.object(api, "functions", lambda: funcs):
                    return record(env, initial, decide, plan, **kwargs)
            with patch.object(batch, "OUT", directory), patch.object(batch, "record_episode", observe):
                batch.episode(case, seed, "rule", limit=0)
            replay = json.loads((directory / (key+".json")).read_text())
            assert replay["final_state"] == original["final_state"] and replay["turns"] == original["turns"]
            assert samples[0]["state"] == original["warnings"][0]["state"]
            examples.append(dict(seed=seed, case=case, samples=samples))
    save(root / "intervention-check.json", examples)


if __name__ == "__main__":
    main()
