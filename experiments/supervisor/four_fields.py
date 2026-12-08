"""Public categorical observations for a running red-on-green CaP-X program."""
from dataclasses import dataclass
from math import dist, isfinite


POSE_TOLERANCE_M = .035

TOOLS = {"goto_pose":"move", "home_pose":"move", "open_gripper":"open",
         "close_gripper":"close", "get_object_pose":"observe", "sample_grasp_pose":"observe"}


def action(tool, returned):
    if tool is None:
        return "start"
    if tool not in TOOLS or returned is None:
        return "unknown"
    return TOOLS[tool] + ("_ok" if returned else "_error")


@dataclass(frozen=True)
class Fields:
    next_action: str
    previous_action: str
    red_state: str
    target_agreement: str

    def values(self):
        return self.next_action,self.previous_action,self.red_state,self.target_agreement


class FourFieldObserver:
    def __init__(self, *, pose_only=False):
        self.pose_only = pose_only
        self.last_pose = {}
        self.previous = "start"
        self.closed = False
        self.released = False
        self.table_red_z = None
        self.frames = 0

    def completed(self, tool, returned, arguments=None, result=None):
        """Call after each actual program tool; canceled pending actions never arrive here."""
        self.previous = action(tool, returned)
        if not returned:
            return
        if tool == "close_gripper":
            self.closed, self.released = True, False
        elif tool == "open_gripper":
            self.released = self.released or self.closed
            self.closed = False
        elif tool == "get_object_pose" and result is not None and len(result) and result[0] is not None:
            words = (arguments or {}).get("object_name","").lower().split()
            colors = [c for c in ("red","green") if c in words]
            xyz = result[0]
            if len(colors)==1 and len(xyz)==3 and all(isfinite(x) for x in xyz):
                self.last_pose[colors[0]] = tuple(xyz)

    def red_state(self,z,red,green,hand):
        if red is None or self.table_red_z is None:
            return "unknown"
        height = red[2]-self.table_red_z
        near_hand = hand is not None and dist(red[:2],hand[:2])<=.05 and abs(red[2]-hand[2])<=.07
        if self.closed and near_hand:
            if height>.025:
                return "likely_held"
            # Red may still be touching the table immediately after a successful grasp.
            return "unknown"
        if (self.released and green is not None and dist(red[:2],green[:2])<.035
                and .025<=red[2]-green[2]<=.085 and hand is not None and z["gripper"]["opening"]>=.75):
            return "likely_stacked"
        return "on_table" if abs(height)<=.025 else "unknown"

    def agreement(self,z,red,green,hand):
        pending = z["pending"]
        placing = self.closed and pending["tool"]!="close_gripper"
        current = green if placing else red
        old = self.last_pose.get("green" if placing else "red")
        if old is None or current is None:
            return "unknown"
        moved = dist(old[:2],current[:2])>=POSE_TOLERANCE_M
        if self.pose_only:
            return "changed" if moved else "matches"
        if pending["tool"]!="goto_pose" or not pending["pose_args_valid"]:
            return "moved_unassessed" if moved else "unchanged_unassessed"
        aim = pending["xyz"][:2]
        if placing:
            if hand is None or red is None:
                return "unknown"
            aim = [red[i]+aim[i]-hand[i] for i in (0,1)]
        current_gap, old_gap = dist(aim,current[:2]), dist(aim,old[:2])
        if not moved:
            return "consistent" if current_gap<.035 else "unchanged_miss"
        if current_gap<.035:
            return "moved_aligned"
        if old_gap<.035 and current_gap-old_gap>=.015:
            return "aims_at_old"
        return "moved_other"

    def observe(self,z):
        red,green = [z["cubes"][c]["xyz"] if z["cubes"][c]["visible"] else None for c in ("red","green")]
        hand = z["gripper"]["xyz"] if z["gripper"]["valid"] else None
        if self.frames==0 and red is not None:
            self.table_red_z = red[2]  # Both cubes start on the table on this task.
        self.frames += 1
        return Fields(TOOLS.get(z["pending"]["tool"],"unknown"), self.previous,
                      self.red_state(z,red,green,hand), self.agreement(z,red,green,hand))


def archived_fields(row,tape, *, pose_only=False):
    """Align the returned public tool values to archived eligible carry checkpoints."""
    observer = FourFieldObserver(pose_only=pose_only)
    carries = {c["index"]:c for c in row["carries"]}
    perception = tape["perception"]
    consumed = 0
    fields = []
    for i,d in enumerate(row["decisions"]):
        z = d["observation"]
        if i in carries:
            c = carries[i]
            end = c["counts"]["perception"]
            assert consumed<=end<=len(perception) and z["pending"]==c["pending"]
            for event in perception[consumed:end]:
                assert event["step"]<=c["step"]
                observer.completed(event["name"],event["error"] is None,event["arguments"],event["result"])
            consumed = end
            # Pose calls are zero-step reads. A later successful physical move advances the clock.
            if end and perception[end-1]["step"]==c["step"]:
                event = perception[end-1]
                observer.previous = ("unknown" if z["previous_call_returned"] is False
                                     else action(event["name"], event["error"] is None))
            else:
                observer.previous = action(z["previous_call"]["tool"], z["previous_call_returned"])
        value = observer.observe(z)
        if i in carries:
            fields.append(value)
        for motion in d["motions"]:
            observer.completed(motion["tool"],motion["outcome"]=="returned")
    return fields


# Only the action alphabet reachable at a post-close carry enters the Bellman backups.
# All legal categories of the other fields remain representable at deployment.
CARRY_LEVELS = (
    ("move",),
    ("start","unknown",*(f"{a}_{s}" for a in ("move","open","close","observe") for s in ("ok","error"))),
    ("unknown","on_table","likely_held","likely_stacked"),
    ("unknown","consistent","unchanged_miss","moved_aligned","aims_at_old","moved_other",
     "moved_unassessed","unchanged_unassessed"),
)


SIMPLE_CARRY_LEVELS = (*CARRY_LEVELS[:-1], ("unknown","matches","changed"))


def carry_symbol(fields, levels=CARRY_LEVELS):
    index = 0
    for value,categories in zip(fields.values(),levels,strict=True):
        index = index*len(categories)+categories.index(value)
    return index


class FourFieldPolicy:
    """Pre-motion adapter for record_episode(..., four_fields=True)."""
    def __init__(self,model,method, *, pose_only=False, **options):
        from .sequential_study import TransportObservation
        from .transport_learning import Policy
        self.carry = TransportObservation()
        self.levels = SIMPLE_CARRY_LEVELS if pose_only else CARRY_LEVELS
        self.policy = Policy(model,method,**options)

    def __call__(self,z):
        if self.carry.symbol(z) is None:
            return "continue"
        return self.policy(carry_symbol(Fields(**z["four_fields"]),self.levels))
