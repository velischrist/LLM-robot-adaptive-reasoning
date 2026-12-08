import unittest

from .gonogo import first_warning, verdict


class Verdict(unittest.TestCase):
    def test_no_opportunity(self):
        self.assertEqual(verdict(1, 5, 7, 100, 50)[0], "NO-GO")

    def test_lost_success(self):
        self.assertEqual(verdict(4, 6, 5, 100, 50)[0], "NO-GO")

    def test_equal_success(self):
        self.assertEqual(verdict(4, 6, 6, 100, 95)[0], "GO")
        self.assertEqual(verdict(4, 6, 6, 100, 96)[0], "NO-GO")

    def test_more_success(self):
        self.assertEqual(verdict(4, 6, 7, 100, 120)[0], "GO")
        self.assertEqual(verdict(4, 6, 7, 100, 121)[0], "EXTEND")


class FirstWarning(unittest.TestCase):
    def test_first_flagged_decision(self):
        rows = [dict(flags=[], action="continue"), dict(flags=["empty lift"], action="continue"),
                dict(flags=["release away from green"], action="continue")]
        self.assertEqual(first_warning(dict(tape=dict(decisions=rows))), 1)
        self.assertIsNone(first_warning(dict(tape=dict(decisions=rows[:1]))))


if __name__ == "__main__":
    unittest.main()
