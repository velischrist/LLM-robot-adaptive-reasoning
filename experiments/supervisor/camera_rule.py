"""Binary pre-motion rule using only the public camera and gripper observation."""

from math import dist


class CameraRule:
    def __init__(self):
        self.green_reference = None
        self.closed = False

    def __call__(self, z):
        green, red = (z["cubes"][c] for c in ("green", "red"))
        if self.green_reference is None and green["visible"]:
            self.green_reference = green["xyz"][:2]
        previous = z["previous_call"]["tool"]
        if previous in ("open_gripper", "close_gripper"):
            self.closed = previous == "close_gripper" and z["previous_call_returned"]
        pending, grip = z["pending"], z["gripper"]
        if not (self.closed and pending["tool"] == "goto_pose" and grip["valid"]
                and green["visible"] and red["visible"] and self.green_reference is not None):
            return "continue"
        target, hand = pending["xyz"], grip["xyz"]
        projected = [red["xyz"][i] + target[i] - hand[i] for i in (0, 1)]
        old_gap = dist(projected, self.green_reference)
        new_gap = dist(projected, green["xyz"][:2])
        if (dist(red["xyz"][:2], hand[:2]) <= .05 and dist(target[:2], hand[:2]) >= .04
                and dist(green["xyz"][:2], self.green_reference) >= .035
                and old_gap <= .035 and new_gap >= .035 and new_gap - old_gap >= .015):
            self.green_reference = green["xyz"][:2]
            return "replan"
        return "continue"
