"""Regression checks for control flow that a successful stacking replay skips."""

import unittest
from types import SimpleNamespace

from .hook import run_supervised


class Fixture:
    def __init__(self):
        self.calls = []
        self.low_level_env = SimpleNamespace(task_completed=lambda: "open" in self.calls,
                                             _sim_step_count=0, max_steps=100)
        self._apis = {"FrankaControlApi": self}

    def functions(self):
        return {"goto_pose": lambda position: self.calls.append(position),
                "open_gripper": lambda: self.calls.append("open"),
                "measure": lambda: 5}


class TestReplanning(unittest.TestCase):
    def test_quick_fix_receives_only_current_block_console_and_pending_line(self):
        env = Fixture()
        def noisy_measure():
            print("sensor reading")
            return 5
        functions = dict(env.functions(), measure=noisy_measure)
        env.functions = lambda: functions
        choices = iter(("quick_fix", "continue"))
        def replacement(action, cp, view):
            if cp.pending is None:
                return "import sys\nx = measure()\nprint(x, file=sys.stderr)\ngoto_pose(x)"
            self.assertEqual(view["block_console"], dict(interrupted_line=4, stdout="sensor reading\n",
                                                         stderr="5\n"))
            return "goto_pose(6)\nopen_gripper()"
        result = run_supervised(env, "print('earlier block')", lambda cp: next(choices),
                                replacement, observe=lambda _: {})
        self.assertEqual(result, "success")
        self.assertEqual(env.calls, [6, "open"])

    def test_native_regeneration_keeps_variables_and_stops_interrupted_frame(self):
        env = Fixture()
        program = "x = measure()\nprint(x)\ntry:\n    goto_pose(99)\nfinally:\n    open_gripper()"
        turns = []

        def replan(action, cp, view):
            block = view["native_block"]
            turns.append(block)
            if len(turns) == 1:
                self.assertEqual(view["live_program_bindings"], ["x"])
                self.assertEqual(block["blocks"], [program])
                self.assertEqual(block["stdout"], "5\n")
                self.assertIn("line 4 before goto_pose", block["stderr"])
                return "goto_pose(x + 1)\nx += 2"
            self.assertEqual(cp.exit_reason, "program ended")
            self.assertEqual(block["stderr"], "")
            self.assertEqual(len(block["blocks"]), 2)
            return "goto_pose(x)\nopen_gripper()"

        def decide(cp):
            self.assertIsNotNone(cp.pending)
            return "continue" if turns else "replan"

        status = run_supervised(env, program, decide, replan, observe=lambda _: {},
                                native_feedback=True, include_live_bindings=True)
        self.assertEqual(status, "success")
        self.assertEqual(env.calls, [6, 7, "open"])
        self.assertEqual(len(turns), 2)

    def test_slow_plan_with_and_without_wall_deadline(self):
        for limit, max_steps, expected in ((90, 100, "timeout"), (None, 100, "success"),
                                          (None, 1, "timeout")):
            with self.subTest(limit=limit, max_steps=max_steps):
                env = Fixture()
                env.low_level_env.max_steps = max_steps
                elapsed = 0

                def replan(*_):
                    nonlocal elapsed
                    elapsed += 150
                    return "goto_pose(1)\nopen_gripper()"

                def dispatch(name, fn, args, kwargs):
                    env.low_level_env._sim_step_count += 1
                    return fn(*args, **kwargs)

                def decide(checkpoint):
                    return "continue" if checkpoint.history else "replan"

                result = run_supervised(env, "goto_pose(0)", decide, replan, observe=lambda _: {},
                                        clock=lambda: elapsed, timeout_s=limit, dispatch=dispatch)
                self.assertEqual(result, expected)
                self.assertEqual(elapsed, 150)

    def test_exit_and_failure_request_native_feedback_without_a_policy_decision(self):
        for program, reason, diagnostic in [
                ("pass", "program ended", ""),
                ("1/0", "ZeroDivisionError", "ZeroDivisionError"),
                ("import os; os._exit(2)", "unexpectedly", "variables from this worker were lost")]:
            with self.subTest(program=program):
                env = Fixture()

                def decide(checkpoint):
                    self.assertEqual(checkpoint.pending.name, "open_gripper")
                    return "continue"

                def replan(effort, checkpoint, observation):
                    self.assertEqual(effort, "replan")
                    self.assertIsNone(checkpoint.pending)
                    self.assertEqual(checkpoint.choices, ())
                    self.assertIn(reason, checkpoint.exit_reason)
                    self.assertIn(diagnostic, observation["native_block"]["stderr"])
                    return "open_gripper()"

                self.assertEqual(run_supervised(env, program, decide, replan,
                                                observe=lambda env: {}), "success")
                self.assertEqual(env.calls, ["open"])

    def test_single_intervention_stops_before_automatic_feedback(self):
        self.assertEqual(run_supervised(Fixture(), "pass", self.fail, self.fail,
                                        stop_at_program_exit=True), "program ended")

    def test_native_terminal_mode_charges_feedback_after_physical_success(self):
        env = Fixture()
        feedback = []
        def replan(action, cp, view):
            feedback.append((action, cp.exit_reason, env.low_level_env.task_completed()))
            return None
        outcome = run_supervised(env, "open_gripper()", lambda cp: "continue", replan,
                                 finish_on_stack=False, timeout_s=None)
        self.assertEqual(outcome, "planner_finished")
        self.assertEqual(feedback, [("replan", "program ended", True)])

    def test_cancellation_inside_try_finally(self):
        env = Fixture()
        pending = []

        def decide(checkpoint):
            pending.append(checkpoint.pending.name)
            if len(pending) == 1:
                self.assertEqual(checkpoint.pending.arguments, {"position": 5})
                return "quick_fix"
            self.assertEqual(checkpoint.history[0][0].arguments, {"position": 6})
            return "continue"

        def replan(effort, checkpoint, observation):
            self.assertEqual(effort, "quick_fix")
            return "goto_pose(measure() + 1)\nopen_gripper()"

        program = "try:\n    goto_pose(measure())\nfinally:\n    open_gripper()"
        self.assertEqual(run_supervised(env, program, decide, replan,
                                        observe=lambda env: {}), "success")
        self.assertEqual(env.calls, [6, "open"])
        self.assertEqual(pending, ["goto_pose", "open_gripper"])

    def test_native_finish_cancels_pending_motion(self):
        env = Fixture()
        outcome = run_supervised(env, "goto_pose(0)", lambda cp: "replan",
                                 lambda *_: None, observe=lambda _: {}, timeout_s=None)
        self.assertEqual(outcome, "planner_finished")
        self.assertEqual(env.calls, [])


if __name__ == "__main__":
    unittest.main()
