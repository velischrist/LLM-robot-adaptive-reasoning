import unittest

from .expanded_supervisor import EVENTS, Opportunity, estimate


def movement(green=.1, previous="close_gripper", visible=True):
    return dict(previous_call={"tool": previous}, previous_call_returned=True,
                pending=dict(tool="goto_pose", pose_args_valid=True, xyz=[.1, 0, .1]),
                gripper=dict(valid=True, xyz=[0, 0, .1]),
                cubes=dict(red=dict(visible=visible, xyz=[0, 0, 0]),
                           green=dict(visible=True, xyz=[green, 0, 0])))


class ExpandedPolicyTest(unittest.TestCase):
    def test_priority_and_single_opportunity(self):
        for green, visible, kind in ((.1, True, "retry_aligned"), (.1, False, "retry_occluded"),
                                     (.16, True, "stale_target")):
            detector = Opportunity()
            self.assertIsNone(detector.observe(movement()))
            self.assertIsNone(detector.observe(movement(previous="goto_pose")))
            self.assertEqual(detector.observe(movement(green, visible=visible)), kind)
            self.assertEqual(detector.event["index"], 2)
            self.assertIsNone(detector.observe(movement()))
        detector = Opportunity()
        self.assertIsNone(detector.observe(movement(.16)))
        self.assertEqual(detector.observe(movement(.16)), "retry_miss")

    def test_program_weighting_majority_and_prior(self):
        rows = [dict(program=i, kind="retry_miss", advantage=value)
                for i, value in [(0, 1.), (0, 1.), (1, -.6), (2, -.6)]]
        policies = estimate(rows)
        self.assertAlmostEqual(policies["retry_miss"]["mean_advantage"], -.2/3)
        self.assertTrue(policies["retry_miss"]["supported"])
        self.assertEqual(policies["retry_miss"]["action"], "continue")
        self.assertEqual(policies["stale_target"]["action"], "replan")
        self.assertEqual(set(policies), set(EVENTS))
        for row in rows:
            row.update(kind="stale_target")
        self.assertEqual(estimate(rows)["stale_target"]["action"], "continue")
        self.assertFalse(estimate(rows[:3])["stale_target"]["supported"])
        rows[-1]["advantage"] = -2
        rows[-2]["advantage"] = .1
        self.assertFalse(estimate(rows)["stale_target"]["supported"])


if __name__ == "__main__":
    unittest.main()
