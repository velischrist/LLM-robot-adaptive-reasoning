import unittest

import numpy as np

from .transport_learning import METHODS, Policy, fit


class TransportLearningTest(unittest.TestCase):
    def test_terminal_success_preference_and_normalization(self):
        # Exact terminal transitions make observing future progress irrelevant.
        paths = []
        for seed in range(6):
            for obs in (0,1):
                for action in (0,1):
                    paths.append((seed,[(obs,action,10.)], int(action==obs),0,action==0))
        model = fit(paths,.1)
        np.testing.assert_allclose(np.sum(model["trans"],axis=-1),1)
        np.testing.assert_allclose(np.sum(model["obs"],axis=-1),1)
        for method in METHODS:
            self.assertEqual(Policy(model, method)(0),"continue")
            self.assertEqual(Policy(model, method)(1),"replan")
            self.assertEqual(Policy(model, method)(2),"continue")
        self.assertTrue(np.all(np.array(model["fib"]) <= np.array(model["qmdp"]) + 1e-10))

    def test_missing_action_support_defaults_to_continue(self):
        paths = [(seed,[(0,0,5.),(1,0,6.)],1,0,True) for seed in range(3)]
        model = fit(paths,.5)
        for method in METHODS:
            learner = Policy(model,method)
            self.assertEqual(learner(0),"continue")
            self.assertEqual(learner(1),"continue")

    def test_margin_and_cap_filter_before_belief_update(self):
        paths = [(seed,[(0,action,10.)],action,0,action==0)
                 for seed in range(4) for action in (0,1)]
        m = fit(paths,.1)
        for method in METHODS:
            policy = Policy(m,method,max_replans=1)
            self.assertEqual(policy(0),"replan")
            self.assertEqual(policy(0),"continue")
            self.assertEqual(policy.replans,1)
            veto = Policy(m,method,margin=10.)
            self.assertEqual(veto(0),"continue")
            b = np.asarray(m["prior"]) * np.asarray(m["obs"])[:,0]
            expected = (b/b.sum()) @ np.asarray(m["trans"])[0,0,:,:2]
            np.testing.assert_allclose(veto.pred, expected)

    def test_discounted_success_zero_failure_and_timed_success(self):
        paths = [(seed,[(0,action,dt)],action,0,action==0)
                 for seed in range(4) for action,dt in ((0,100.),(1,10.))]
        slow = [(s,[(o,a,dt*5) for o,a,dt in seq],end,skip,base) for s,seq,end,skip,base in paths]
        fast_q = np.asarray(fit(paths,.5,objective="discounted_success")["coef"])
        slow_q = np.asarray(fit(slow,.5,objective="discounted_success")["coef"])
        np.testing.assert_allclose(fast_q[0],0.)
        np.testing.assert_allclose(slow_q[0],0.)
        self.assertGreater(fast_q[1,0],slow_q[1,0])


if __name__ == "__main__":
    unittest.main()
