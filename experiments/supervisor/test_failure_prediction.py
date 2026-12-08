import unittest

from .failure_prediction import Evidence, NAMES, RiskPolicy
from .test_expanded_supervisor import movement


def observation(**kwargs):
    z=movement(**kwargs)
    z["gripper"]["opening"]=.4
    return z


class FailurePredictionTest(unittest.TestCase):
    def test_only_observed_displacement_and_returned_close(self):
        seen=Evidence()
        z=observation(previous="open_gripper")
        feat=lambda z: dict(zip(NAMES,seen.features(z),strict=True))
        self.assertFalse(feat(z)["attempted_grasp"])
        z=observation(green=.16)
        f=feat(z)
        self.assertAlmostEqual(f["green_displacement"],.6)
        self.assertTrue(f["postclose_horizontal"])
        self.assertAlmostEqual(f["postclose_projected_miss"],.6)
        z["cubes"]["green"]["visible"]=False
        f=feat(z)
        self.assertFalse(f["green_visible"])
        self.assertEqual(f["postclose_projected_miss"],0.)

    def test_deployment_threshold_and_single_alarm(self):
        model=dict(features=NAMES, intercept=2., slopes=[0]*len(NAMES), threshold=.8)
        policy=RiskPolicy(model)
        z=observation()
        z["previous_call_returned"]=False
        self.assertEqual(policy(z),"continue")
        self.assertEqual(policy(observation()),"replan")
        self.assertEqual(policy(observation()),"continue")
        self.assertEqual(RiskPolicy(dict(model,intercept=0.))(observation()),"continue")


if __name__=="__main__":
    unittest.main()
