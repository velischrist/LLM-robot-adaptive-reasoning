"""Record decision-to-decision transitions and an exclusive wall-time ledger."""

import time
from dataclasses import asdict, dataclass

from .four_fields import FourFieldObserver

from .hook import MOTIONS, run_supervised
from .observation import ObservationHistory, cube_estimates, read_sensors


@dataclass(frozen=True)
class Plan:
    program: str | None
    source: str
    cached_generation_s: float = 0.0  # Zero for planning measured in this run.


class Ledger:
    def __init__(self):
        self.events = []
        self.credit_ns = 0
        self.origin = time.monotonic_ns()

    def now(self):
        return time.monotonic_ns() - self.origin + self.credit_ns

    def measure(self, category, detail, fn, *args, **kwargs):
        start = self.now()
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            self.events.append(dict(category=category, detail=detail, start_ns=start,
                                    end_ns=self.now(), error=f"{type(exc).__name__}: {exc}"))
            raise
        self.events.append(dict(category=category, detail=detail, start_ns=start, end_ns=self.now()))
        return result

    def charge(self, category, plan):
        ns = round(plan.cached_generation_s * 1e9)
        if ns < 0:
            raise ValueError("Cached generation duration must be nonnegative")
        if ns:
            start = self.now()
            self.credit_ns += ns
            self.events.append(dict(category=category, detail=plan.source, start_ns=start,
                                    end_ns=start + ns, cached=True))

    def finish(self, end):
        totals, events = {}, []
        cursor = 0
        for event in [*self.events, dict(start_ns=end, end_ns=end, category="end")]:
            start = event["start_ns"]
            if not cursor <= start <= event["end_ns"] <= end:
                raise ValueError("Overlapping or out-of-range timing intervals")
            if start > cursor:
                events.append(dict(start_ns=cursor, end_ns=start, category="runner"))
            if event["category"] != "end":
                events.append(event)
            cursor = event["end_ns"]
        for event in events:
            key = event["category"]
            totals[key] = totals.get(key, 0) + event["end_ns"] - event["start_ns"]
        return dict(total_ns=end, replay_wall_ns=end - self.credit_ns,
                    cached_generation_ns=self.credit_ns, by_category_ns=totals, events=events)


def record_episode(env, initial_plan, policy, replacement_plan=None, *, timeout_s=None,
                   sensors=read_sensors, legacy_actions=False, four_fields=False, pose_only=False, include_live_bindings=False):
    """Run after reset. Only the structured observation reaches policy(z).

    initial_plan(camera, gripper) and replacement_plan(action, checkpoint, view)
    each return a Plan. The default replacement planner implements Quick Fix and Replan.
    For live callbacks the enclosing span measures inference.
    """
    rows, plans = [], []
    memory = ObservationHistory()
    compact = FourFieldObserver(pose_only=pose_only) if four_fields or pose_only else None
    decision_view = {}
    if replacement_plan is None:
        from .gemini import replacement_planner
        replacement_plan = replacement_planner(env, carry_handoff=four_fields)
    end = None
    ledger = Ledger()
    camera, gripper = ledger.measure("initial_observation", "RGB-D and gripper", sensors, env)

    def plan(category, callback, *args):
        result = ledger.measure(category, "obtain Python", callback, *args)
        ledger.charge(category, result)
        plans.append(dict(stage=category, source=result.source, program=result.program,
                          cached_generation_s=result.cached_generation_s))
        return result.program

    initial = plan("initial_plan", initial_plan, camera, gripper)

    def observe_decision(checkpoint):
        camera, gripper = sensors(env)
        observed_s = ledger.now() / 1e9
        observation = memory.build(checkpoint, cube_estimates(camera), gripper, observed_s,
                                   rows[-1]["choice"] if rows else None)
        if compact is not None:
            observation["four_fields"] = asdict(compact.observe(observation))
        if not legacy_actions:
            if compact is not None:
                decision_view["last_program_pose"] = compact.last_pose.copy()
            decision_view.update(rgb=camera["images"]["rgb"], gripper_xyz_wxyz_opening=gripper,
                                 supervisor_observation=observation)
        return observation

    def decide(checkpoint):
        z = ledger.measure("decision_observation", "RGB-D, gripper and history",
                           observe_decision, checkpoint)
        start = ledger.now()
        choice = ledger.measure("supervisor", "select action", policy, z)
        rows.append(dict(start_ns=start, observation=z, choice=choice,
                         program_exit=checkpoint.exit_reason))
        return choice

    def dispatch(name, fn, args, kwargs):
        category = "robot" if name in MOTIONS else "program_perception"
        try:
            result = ledger.measure(category, name, fn, *args, **kwargs)
        except Exception:
            if compact is not None:
                compact.completed(name, False)
            raise
        if compact is not None:
            arguments = {"object_name": args[0] if args else kwargs.get("object_name", "")} if name=="get_object_pose" else None
            compact.completed(name, True, arguments, result)
        return result

    def replacement(action, checkpoint, view):
        stage = "automatic_replan" if checkpoint.pending is None and not legacy_actions else "replacement_plan"
        program = plan(stage, replacement_plan, action, checkpoint, view)
        if stage == "automatic_replan":
            plans[-1]["exit_reason"] = checkpoint.exit_reason
        return program

    def planner_view(env):
        if not legacy_actions:
            return decision_view
        camera, grip = sensors(env)
        return {"rgb": camera["images"]["rgb"], "gripper_xyz_wxyz_opening": grip}

    def terminal(status):
        nonlocal end
        end = ledger.now()  # Stop before child cleanup, serialization or report writing.

    def now_s():
        return ledger.now() / 1e9

    if not legacy_actions:
        from capx.envs.trial import MULTITURN_LIMIT
    status = run_supervised(
        env, initial, decide, replacement,
        observe=lambda e: ledger.measure("planner_observation", "RGB-D and gripper", planner_view, e),
        dispatch=dispatch, clock=now_s, timeout_s=None if timeout_s is None else timeout_s - now_s(),
        on_terminal=terminal, legacy_actions=legacy_actions, native_feedback=not legacy_actions,
        include_live_bindings=include_live_bindings,
        finish_on_stack=legacy_actions, max_blocks=None if legacy_actions else MULTITURN_LIMIT + 1,
    )
    success = bool(env.low_level_env.task_completed())
    timing = ledger.finish(end)
    prefix = rows[0]["start_ns"] if rows else end
    for i, row in enumerate(rows):
        next_i = i + 1 if i + 1 < len(rows) else None
        stop = rows[next_i]["start_ns"] if next_i is not None else end
        motions = [dict(tool=e["detail"], outcome=e.get("error", "returned"))
                   for e in ledger.events if e["category"] == "robot"
                   and row["start_ns"] <= e["start_ns"] < stop]
        row.update(dt_ns=stop - row["start_ns"], motions=motions, next_observation_index=next_i,
                   outcome=status if next_i is None else "next_decision")
        row["terminal_success"] = success if next_i is None else None
    if prefix + sum(row["dt_ns"] for row in rows) != end or sum(timing["by_category_ns"].values()) != end:
        raise RuntimeError("Episode timing does not reconcile")
    return dict(status=status, success=success, predecision_ns=prefix, plans=plans, decisions=rows, timing=timing)
