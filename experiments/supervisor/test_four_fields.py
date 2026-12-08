"""Regression tests for the four public observations and archived carry reconstruction."""
import copy
from itertools import product
import unittest

import numpy as np

from .four_fields import CARRY_LEVELS, Fields, FourFieldObserver, FourFieldPolicy, carry_symbol
from .four_field_study import EXPANDED, FACTORS, OUT, PRIMARY, observations, read
from .test_hook import Fixture
from .test_trajectory import sensors
from .trajectory import Plan, record_episode
from .transport_learning import factorized_emissions


def frame(red=(0, 0, 0), green=(.2, 0, 0), hand=(0, 0, .02), target=(.2, 0, 0)):
    return dict(pending=dict(tool="goto_pose", pose_args_valid=True, xyz=target),
                cubes={c:dict(visible=xyz is not None, xyz=xyz) for c,xyz in (("red",red),("green",green))},
                gripper=dict(valid=hand is not None, xyz=hand, opening=1.))


class FourFieldsTest(unittest.TestCase):
    def test_observer_tracks_pose_read_and_ignores_grasp_samples(self):
        obs = FourFieldObserver()
        obs.observe(frame())
        obs.completed("get_object_pose", True, {"object_name":"green cube"}, [[.1,0,0]])
        obs.completed("close_gripper", True)
        stale = obs.observe(frame(target=(.1,0,0)))
        self.assertEqual(stale, Fields("move","close_ok","unknown","aims_at_old"))
        self.assertEqual(obs.observe(frame()).target_agreement, "moved_aligned")
        obs.completed("sample_grasp_pose", True, {"object_name":"green cube"}, [[.2,0,0]])
        obs.completed("get_object_pose", False, {"object_name":"green cube"}, [[.2,0,0]])
        self.assertEqual(obs.observe(frame(target=(.1,0,0))),
                         Fields("move","observe_error","unknown","aims_at_old"))
        obs.completed("get_object_pose", True, {"object_name":"green cube"}, [[.2,0,0]])
        self.assertEqual(obs.observe(frame()).target_agreement, "consistent")
        self.assertEqual(obs.observe(frame(red=None)).target_agreement, "unknown")

    def test_simple_field_only_compares_the_last_pose_read_with_the_current_cube(self):
        obs=FourFieldObserver(pose_only=True)
        obs.completed("close_gripper",True)
        self.assertEqual(obs.observe(frame()).target_agreement,"unknown")
        obs.completed("get_object_pose",True,{"object_name":"green cube"},[[.1,0,0]])
        # Identical green measurement, even when the pending motion already compensates.
        for target in ((.1,0,0),(.2,0,0)):
            self.assertEqual(obs.observe(frame(red=None,hand=None,target=target)).target_agreement,"changed")
        obs.completed("get_object_pose",True,{"object_name":"green cube"},[[.2,0,0]])
        self.assertEqual(obs.observe(frame(target=(.5,0,0))).target_agreement,"matches")
        self.assertEqual(obs.observe(frame(green=None)).target_agreement,"unknown")

    def test_visible_cube_state_tracks_gripper_and_release(self):
        obs = FourFieldObserver()
        self.assertEqual(obs.observe(frame()).red_state, "on_table")
        obs.completed("close_gripper",True)
        lifted=frame(red=(.2,0,.05),hand=(.2,0,.07))
        self.assertEqual(obs.observe(lifted).red_state, "likely_held")
        obs.completed("open_gripper",True)
        self.assertEqual(obs.observe(lifted).red_state, "likely_stacked")
        self.assertEqual(obs.observe(frame(red=None)).red_state, "unknown")

    def test_archive_uses_only_returned_prefix_and_predecision_camera(self):
        from .four_fields import archived_fields
        path = EXPANDED/"stale-233-continue.json"
        row = read(path)
        tape = read(path.with_name(path.stem+"-tape.json"))
        first, second = archived_fields(row,tape)[:2]
        self.assertEqual(first,Fields("move","close_ok","unknown","aims_at_old"))
        self.assertEqual(second.previous_action,"observe_ok")
        carry=row["carries"][0]
        prefix=copy.deepcopy(row)
        prefix["success"]=not row["success"]
        prefix["carries"]=[carry]
        prefix["decisions"]=prefix["decisions"][:carry["index"]+1]
        prefix["decisions"][-1]["choice"]="replan"
        self.assertEqual(archived_fields(prefix,{"perception":tape["perception"][:carry["counts"]["perception"]]}),[first])

    def test_live_recorder_distinguishes_observation_from_preceding_motion(self):
        env=Fixture()
        base=env.functions()
        env.functions=lambda:dict(base,get_object_pose=lambda object_name: ([0,0,0],None,None))
        trace=record_episode(env,lambda *_:Plan('open_gripper()\nget_object_pose("green cube")\ngoto_pose([0,0,0])',"start"),
                             lambda z:"continue",lambda *_:Plan(None,"finish"),sensors=sensors,four_fields=True)
        a,b=[d["observation"]["four_fields"] for d in trace["decisions"]]
        self.assertEqual((a["next_action"],a["previous_action"]),("open","start"))
        self.assertEqual((b["next_action"],b["previous_action"]),("move","observe_ok"))
        self.assertEqual(len(b),4)

    def test_carry_handoff_uses_program_pose_history_and_public_measurements(self):
        import json
        from .gemini import carry_recovery_notice

        z = frame(target=(.1, 0, 0))
        z["four_fields"] = dict(next_action="move", previous_action="close_ok",
                                red_state="unknown", target_agreement="aims_at_old")
        view = dict(supervisor_observation=z, last_program_pose={"red": (.05, .02, .001)},
                    evaluator_status="private-test-marker")
        text = carry_recovery_notice(view)
        self.assertIn("successful retry", text)
        self.assertIn("End the block immediately after release", text)
        self.assertNotIn("private-test-marker", text)
        payload = json.loads(text.split("Observed at interruption: ")[1])
        self.assertEqual(payload["last_program_pose_xyz"], {"red": [.05, .02, .001], "green": None})
        self.assertEqual(payload["cancelled_move_xyz"], [.1, 0, 0])
        self.assertEqual(payload["red_possession_estimate"], "unknown")
        view["live_program_bindings"] = ["grasp_xyz", "np"]
        compact = carry_recovery_notice(view)
        self.assertIn("half a cube height", compact)
        self.assertNotIn("private-test-marker", compact)
        names = json.loads(compact.split("Observed at interruption: ")[1])["live_python_names"]
        self.assertEqual(names, ["grasp_xyz", "np"])
        z["four_fields"]["target_agreement"] = "consistent"
        self.assertEqual(carry_recovery_notice(view), "")

    def test_carry_context_survives_native_template_formatting(self):
        import json
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from .gemini import carry_recovery_notice, replacement_planner
        from .pilot import task_config_path

        env = Fixture()
        env.supervisor_task_config = task_config_path("ordinary")
        env._task_prompt = "Stack the cubes."
        env._get_observation = lambda: {"full_prompt": [{"role": "user", "content": [
            {"type": "text", "text": env._task_prompt}]}]}
        env.render = lambda: sensors(env)[0]["images"]["rgb"]
        z = frame()
        z["four_fields"] = dict(next_action="move", previous_action="close_ok", red_state="unknown",
                                target_agreement="aims_at_old")
        view = dict(supervisor_observation=z, last_program_pose={"red": (0, 0, .02)},
                    native_block={"blocks": ["pass"], "stdout": "", "stderr": ""})
        reply = Mock(status_code=200)
        reply.json.return_value = {"choices": [{"message": {"content": "FINISH"}}]}
        with patch("requests.post", return_value=reply) as post:
            plan = replacement_planner(env, carry_handoff=True)
            for pending in (object(), None):
                plan("replan", SimpleNamespace(pending=pending), view)
        formatted = []
        for call in post.call_args_list:
            messages = json.loads(call.kwargs["data"])["messages"]
            formatted.append(" ".join(part["text"] for m in messages if isinstance(m["content"], list)
                                      for part in m["content"] if part["type"] == "text"))
        self.assertIn(carry_recovery_notice(view), formatted[0])
        self.assertNotIn("Observed at interruption", formatted[1])

    def test_target_recheck_only_for_observed_mismatch_on_early_feedback(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from .gemini import TARGET_RECHECK, replacement_planner
        from .pilot import task_config_path

        env = SimpleNamespace(supervisor_task_config=task_config_path("ordinary"),
                              _task_prompt="Stack red on green.", _get_observation=lambda: {})
        with patch("capx.envs.trial._handle_multi_turn_step", return_value=("finish", None, None, None, None)) as send:
            for enabled, pending, agreement, expected in (
                (True, True, "aims_at_old", True), (False, True, "aims_at_old", False),
                (True, False, "aims_at_old", False), (True, True, "unknown", False),
            ):
                view = {"native_block": {"blocks": ["pass"], "stdout": "", "stderr": ""},
                        "supervisor_observation": {"four_fields": {"target_agreement": agreement}}}
                plan = replacement_planner(env, explain_interruption=True, include_target_evidence=enabled)
                plan("replan", SimpleNamespace(pending=object() if pending else None), view)
                self.assertEqual(TARGET_RECHECK in send.call_args.kwargs["multi_turn_prompt"], expected)

    def test_grasp_hint_requires_uncertain_post_close_carry(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from .gemini import GRASP_RECHECK, replacement_planner
        from .pilot import task_config_path

        env = SimpleNamespace(supervisor_task_config=task_config_path("ordinary"),
                              _task_prompt="Stack red on green.", _get_observation=lambda: {})
        with patch("capx.envs.trial._handle_multi_turn_step", return_value=("finish", None, None, None, None)) as send:
            for enabled, pending, previous, red, expected in (
                (True, True, "close_ok", "unknown", True), (False, True, "close_ok", "unknown", False),
                (True, False, "close_ok", "unknown", False), (True, True, "close_ok", "likely_held", False),
                (True, True, "observe_ok", "unknown", False),
            ):
                z = {"next_action": "move", "previous_action": previous, "red_state": red}
                view = {"native_block": {"blocks": ["pass"], "stdout": "", "stderr": ""},
                        "supervisor_observation": {"four_fields": z}}
                plan = replacement_planner(env, include_target_evidence=True, grasp_check="verify" if enabled else None)
                plan("replan", SimpleNamespace(pending=object() if pending else None), view)
                self.assertEqual(GRASP_RECHECK in send.call_args.kwargs["multi_turn_prompt"], expected)

    def test_reassessment_is_only_sent_for_early_native_feedback(self):
        import json
        from unittest.mock import Mock, patch
        from .gemini import SUPERVISOR_REASSESSMENT, replacement_planner
        from .pilot import task_config_path
        env=Fixture()
        env.supervisor_task_config=task_config_path("ordinary")
        env._task_prompt="Stack the cubes."
        env._get_observation=lambda:{"full_prompt":[{"role":"user","content":[
            {"type":"text","text":env._task_prompt}]}]}
        env.render=lambda:sensors(env)[0]["images"]["rgb"]
        replies=[]
        for answer in ("REGENERATE\n```python\nopen_gripper()\n```","FINISH"):
            reply=Mock(status_code=200)
            reply.json.return_value={"choices":[{"message":{"content":answer}}]}
            replies.append(reply)
        with patch("requests.post",side_effect=replies) as post:
            trace=record_episode(env,lambda *_:Plan("goto_pose([1,0,0])","start"),lambda _:"replan",
                                 replacement_planner(env,explain_interruption=True),sensors=sensors)
        self.assertEqual(trace["status"],"planner_finished")
        early,automatic=[json.loads(c.kwargs["data"])["messages"] for c in post.call_args_list]
        self.assertIn(SUPERVISOR_REASSESSMENT,json.dumps(early))
        self.assertIn("before goto_pose executed",json.dumps(early))
        self.assertNotIn(SUPERVISOR_REASSESSMENT,json.dumps(automatic))

    def test_live_policy_reaches_archived_interruption_and_emissions_normalize(self):
        p=EXPANDED/"stale-233-revised.json"
        row=read(p)
        obs=observations(p,row)
        at={c["index"]:f for c,f in zip(row["carries"],obs,strict=True)}
        model=read(OUT/"four-models.json")[str(PRIMARY[:3])]
        for method in ("qmdp","fib"):
            policy=FourFieldPolicy(model,method,margin=.025)
            for i,d in enumerate(row["decisions"]):
                z=dict(d["observation"])
                if i in at:
                    z["four_fields"]=vars(at[i])
                self.assertEqual(policy(z),d["choice"])
        np.testing.assert_allclose(factorized_emissions(np.ones((2,len(FACTORS))),FACTORS).sum(axis=1),1)
        np.testing.assert_allclose(np.sum(model["obs"],axis=1),1)
        self.assertTrue(np.all(np.array(model["fib"]) <= np.array(model["qmdp"])+1e-10))
        self.assertEqual(len({carry_symbol(Fields(*values)) for values in product(*CARRY_LEVELS)}),len(FACTORS))
