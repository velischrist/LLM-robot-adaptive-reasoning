import unittest

from .final_qmdp import controller, eligible
from .four_fields import Fields


def trajectory(*fields):
    return {"carries":[{"index":i} for i in range(len(fields))],
            "decisions":[{"observation":{"four_fields":vars(f)}} for f in fields]}


class FinalQMDPTest(unittest.TestCase):
    def test_select_independent_forks_and_prioritize_exact_late_match(self):
        stale=Fields("move","close_ok","unknown","aims_at_old")
        aligned=Fields("move","close_ok","unknown","consistent")
        exact=Fields("move","observe_ok","likely_held","consistent")
        row=trajectory(stale,exact,aligned,exact,exact)
        self.assertEqual(eligible(row),{"old_target":0,"aligned":3,"exact":True})
        self.assertEqual(eligible(trajectory(aligned,stale,aligned,aligned)),{"aligned":2,"exact":False})

    def test_cancel_only_the_selected_call(self):
        choose=controller(index=2)
        self.assertEqual([choose({}) for _ in range(5)],["continue","continue","replan","continue","continue"])
