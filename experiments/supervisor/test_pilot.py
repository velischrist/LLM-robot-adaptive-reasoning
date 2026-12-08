from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .gemini import Generation
from .pilot import CallLimit, simple_choice
from .pilot_live import Bank


class PilotTest(unittest.TestCase):
    def test_disturbance_event_stays_out_of_program_console(self):
        from experiments.cube_disturbance.disturbed_cube_stack import DisturbedCubeStack

        with TemporaryDirectory() as tmp:
            robot = object.__new__(DisturbedCubeStack)
            robot.experiment_log_dir = Path(tmp) / "events"
            robot.experiment_log_path = robot.experiment_log_dir / "shift.json"
            robot.disturbance_events = []
            robot.disturbance_seed = 0
            robot._reset_seed = 1
            event = {"status": "applied", "actual_delta_xy_m": [0.01, 0.02]}
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                print("program output")
                robot._log_event(event)
                print("program diagnostic", file=sys.stderr)
            self.assertEqual(stdout.getvalue(), "program output\n")
            self.assertEqual(stderr.getvalue(), "program diagnostic\n")
            self.assertEqual(json.loads(robot.experiment_log_path.read_text())["cube_disturbance"], event)

    def test_fixture_prompts_follow_native_task_configs(self):
        from contextlib import ExitStack
        from capx.envs.launch import LaunchArgs
        from capx.utils.launch_utils import _load_config
        from .pilot import CASES, environment, task_config_path

        with ExitStack() as stubs:
            for simulator in (
                "capx.envs.simulators.robosuite_cubes.FrankaRobosuiteCubesLowLevel",
                "capx.envs.simulators.robosuite_cubes_restack.FrankaRobosuiteCubesRestackLowLevel",
                "experiments.cube_disturbance.disturbed_cube_stack.DisturbedCubeStack",
            ):
                stubs.enter_context(patch(simulator))
            for task in ("franka_pick_place.FrankaPickPlaceCodeEnv", "franka_cube_restack.FrankaRestackCodeEnv"):
                stubs.enter_context(patch("capx.envs.tasks.franka." + task, side_effect=lambda cfg: cfg))
            for case in CASES:
                factory, _, _ = _load_config(LaunchArgs(config_path=str(task_config_path(case))))
                actual = environment(case, 1)
                self.assertEqual(actual.prompt, factory["cfg"]["prompt"])
                self.assertEqual(actual.multi_turn_prompt, factory["cfg"]["multi_turn_prompt"])
                self.assertIsNone(environment(case, 1, archived_prompt=True).prompt)

    def test_budget_and_reuse(self):
        response = Generation("open_gripper()", "test-response", "test-model", "stop", 1.0)
        with TemporaryDirectory() as tmp, patch(
                "experiments.supervisor.pilot_live.generate", return_value=response) as generate:
            bank = Bank(Path(tmp), 1)
            first = bank.get("a", ["one"], "low", submit=True)
            self.assertEqual(first, bank.get("a", ["one"], "low", submit=False))
            with self.assertRaises(RuntimeError):
                bank.get("a", ["different"], "low", submit=True)
            with self.assertRaises(CallLimit):
                bank.get("b", ["two"], "high", submit=True)
            generate.assert_called_once()

    def test_interrupted_request_counts_toward_limit(self):
        with TemporaryDirectory() as tmp, patch(
                "experiments.supervisor.pilot_live.generate", side_effect=TimeoutError) as generate:
            bank = Bank(Path(tmp), 1)
            with self.assertRaises(TimeoutError):
                bank.get("a", [], "low", submit=True)
            with self.assertRaises(RuntimeError):
                bank.get("a", [], "low", submit=True)
            with self.assertRaises(CallLimit):
                bank.get("b", [], "low", submit=True)
            generate.assert_called_once()

    def test_rule_uses_recorded_policy_inputs(self):
        directory = Path(__file__).with_name("pilot_results")
        for seed in (1, 2):
            for case, choice in (("ordinary", "continue"), ("stale", "fast"),
                                 ("corrected", "continue"), ("missed", "fast")):
                data = json.loads((directory / f"{case}-{seed}.json").read_text())
                with self.subTest(case=case, seed=seed):
                    self.assertEqual(simple_choice(data["observation"]), choice)


if __name__ == "__main__":
    unittest.main()
