import unittest

from .test_expanded_supervisor import movement
from .third_carry import Event, model


class ThirdCarryTest(unittest.TestCase):
    def test_only_third_returned_close_and_aligned_transport(self):
        e=Event()
        self.assertIsNone(e.observe(movement()))
        self.assertIsNone(e.observe(movement(previous="goto_pose")))
        self.assertIsNone(e.observe(movement()))
        self.assertEqual(e.observe(movement()), "third_aligned")
        self.assertIsNone(e.observe(movement()))

    def test_stale_priority_and_program_weighting(self):
        e=Event()
        self.assertIsNone(e.observe(movement()))
        self.assertIsNone(e.observe(movement()))
        self.assertEqual(e.observe(movement(.16)), "stale_target")
        rows=[dict(kind="third_aligned",program=p,advantage=v) for p,v in
              [("a",1.),("a",1.),("b",-.6),("c",-.6)]]
        self.assertEqual(model(rows)["third_aligned"]["action"],"continue")
        rows += [dict(kind="third_aligned",program="d",advantage=.9),
                 dict(kind="third_aligned",program="e",advantage=.5)]
        self.assertEqual(model(rows)["third_aligned"]["action"],"replan")
        self.assertEqual(model(rows)["stale_target"]["action"],"continue")


if __name__=="__main__":
    unittest.main()
