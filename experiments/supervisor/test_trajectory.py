import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

from .hook import Call, Checkpoint
from .observation import ObservationHistory, cube_estimates
from .test_hook import Fixture
from .trajectory import Plan, record_episode


def sensors(_env):
    rgb = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb[:4, :4, 0] = 255
    return {"images": {"rgb": rgb, "depth": np.ones((8, 8, 1))},
            "pose_mat": np.eye(4), "intrinsics": np.eye(3)}, np.zeros(8)


class TestTrajectory(unittest.TestCase):
    def test_continue_first_returns_to_upstream_feedback_after_crash(self):
        from .pilot import task_config_path

        env = Fixture()
        env.supervisor_task_config = task_config_path("ordinary")
        env._task_prompt = "Stack the cubes."
        env._get_observation = lambda: {"full_prompt": [{"role": "user", "content": [
            {"type": "text", "text": env._task_prompt}]}]}
        env.render = lambda: sensors(env)[0]["images"]["rgb"]
        response = Mock(status_code=200)
        response.json.return_value = {"choices": [{"message": {
            "content": "REGENERATE\n```python\nopen_gripper()\n```"}}]}
        finish = Mock(status_code=200)
        finish.json.return_value = {"choices": [{"message": {"content": "FINISH"}}]}
        with patch("requests.post", side_effect=[response, finish]) as post:
            trace = record_episode(env, lambda *_: Plan("goto_pose([1, 0, 0])\n1/0", "initial"),
                                   lambda _: "continue", sensors=sensors)
        self.assertEqual(post.call_count, 2)
        body = json.loads(post.call_args_list[0].kwargs["data"])
        self.assertIn("ZeroDivisionError", json.dumps(body["messages"]))
        self.assertTrue(trace["success"])
        self.assertEqual(trace["status"], "planner_finished")
        self.assertEqual([r["choice"] for r in trace["decisions"]], ["continue", "continue"])
        self.assertEqual(trace["plans"][1]["stage"], "automatic_replan")
        self.assertEqual(trace["plans"][1]["source"], "capx:regenerate")

    def test_planner_receives_the_policy_observation_and_frame(self):
        frames, observations = [], []

        def capture(env):
            camera, gripper = sensors(env)
            frames.append(camera["images"]["rgb"])
            return camera, gripper

        def policy(z):
            observations.append(z)
            return "replan"

        def plan(action, checkpoint, view):
            self.assertEqual(action, "replan")
            self.assertEqual(checkpoint.pending.name, "goto_pose")
            self.assertIs(view["rgb"], frames[1])
            self.assertIs(view["supervisor_observation"], observations[0])
            return Plan(None, "FINISH")

        trace = record_episode(Fixture(), lambda *_: Plan("goto_pose(0)", "initial"),
                               policy, plan, sensors=capture, timeout_s=None)
        self.assertEqual(trace["status"], "planner_finished")
        self.assertEqual(len(frames), 2)

    def test_initial_plan_can_consume_timeout(self):
        trace = record_episode(Fixture(), lambda *_: Plan("pass", "saved", 4),
                               None, None, sensors=sensors, timeout_s=3)
        self.assertEqual(trace["status"], "timeout")
        self.assertEqual(trace["decisions"], [])
        self.assertEqual(trace["predecision_ns"], trace["timing"]["total_ns"])

    def test_occlusion_and_reacquisition(self):
        memory = ObservationHistory()
        checkpoint = Checkpoint(Call("open_gripper", {}), (), "unused")
        camera, grip = sensors(None)
        detected = cube_estimates(camera)
        first = memory.build(checkpoint, detected, grip, 2, None)
        self.assertEqual(first["cubes"]["green"]["estimate_valid"], False)
        self.assertIsNone(first["cubes"]["green"]["age_s"])
        self.assertEqual(first["cubes"]["red"]["xyz"], [1.5, 1.5, 1.0])
        missing = dict(red=None, green=None)
        second = memory.build(checkpoint, missing, grip, 5, "continue")
        self.assertFalse(second["cubes"]["red"]["visible"])
        self.assertEqual(second["cubes"]["red"]["age_s"], 3)
        self.assertEqual(second["cubes"]["red"]["xyz"], detected["red"])
        third = memory.build(checkpoint, detected, grip, 6, "continue")
        self.assertFalse(third["delta_valid"]["red"])
        self.assertTrue(third["delta_valid"]["gripper"])

    def test_initial_and_replacement_time_once(self):
        env = Fixture()
        start = Plan("goto_pose([1, 0, 0])", "saved start", 2.0)
        recovery = Plan("goto_pose([1, 2, 3])\nopen_gripper()", "saved replacement", 3.0)
        trace = record_episode(env, lambda *_: start,
                               lambda z: "continue",
                               lambda *_: Plan(None, "finish") if env.low_level_env.task_completed() else recovery,
                               sensors=sensors)
        first, second, last = trace["decisions"]
        self.assertEqual([r["observation"]["pending"]["tool"] for r in trace["decisions"]],
                         ["goto_pose", "goto_pose", "open_gripper"])
        self.assertEqual(trace["plans"][1]["stage"], "automatic_replan")
        self.assertEqual(trace["plans"][1]["exit_reason"], "program ended")
        self.assertGreaterEqual(first["dt_ns"], 3_000_000_000)
        self.assertEqual(first["motions"], [{"tool": "goto_pose", "outcome": "returned"}])
        self.assertEqual(first["next_observation_index"], 1)
        self.assertEqual(second["observation"]["previous_choice"], "continue")
        self.assertEqual(last["observation"]["previous_call"]["xyz"], [1, 2, 3])
        self.assertIsNone(last["next_observation_index"])
        self.assertEqual(last["outcome"], "planner_finished")
        self.assertTrue(last["terminal_success"])
        timing = trace["timing"]
        self.assertEqual(timing["total_ns"] - timing["replay_wall_ns"], 5_000_000_000)
        self.assertEqual(sum(timing["by_category_ns"].values()), timing["total_ns"])
        self.assertEqual(trace["predecision_ns"] + sum(r["dt_ns"] for r in trace["decisions"]), timing["total_ns"])

    def test_initial_crash_then_native_finish_has_no_decisions(self):
        trace = record_episode(Fixture(), lambda *_: Plan("1/0", "start"), self.fail,
                               lambda *_: Plan(None, "capx:finish", 3.0), sensors=sensors)
        self.assertEqual(trace["status"], "planner_finished")
        self.assertEqual(trace["decisions"], [])
        self.assertIn("ZeroDivisionError", trace["plans"][1]["exit_reason"])
        self.assertEqual(trace["predecision_ns"], trace["timing"]["total_ns"])
        self.assertGreaterEqual(trace["predecision_ns"], 3_000_000_000)

    def test_stack_that_falls_before_finish_is_a_failure(self):
        env = Fixture()
        env.low_level_env.task_completed = lambda: env.calls[-1:] == ["open"]
        trace = record_episode(env, lambda *_: Plan("open_gripper()\ngoto_pose(2)", "initial"),
                               lambda _: "continue", lambda *_: Plan(None, "finish"), sensors=sensors)
        self.assertFalse(trace["success"])
        self.assertEqual(len(trace["decisions"]), 2)
        self.assertFalse(trace["decisions"][-1]["terminal_success"])

    def test_native_block_limit_keeps_the_final_feedback_charge(self):
        with patch("capx.envs.trial.MULTITURN_LIMIT", 1):
            trace = record_episode(Fixture(), lambda *_: Plan("pass", "initial"), self.fail,
                                   lambda *_: Plan("pass", "regen", 2), sensors=sensors)
        self.assertEqual(trace["status"], "native_block_limit")
        self.assertFalse(trace["success"])
        self.assertEqual(len(trace["plans"]), 3)
        self.assertGreaterEqual(trace["predecision_ns"], 4_000_000_000)
