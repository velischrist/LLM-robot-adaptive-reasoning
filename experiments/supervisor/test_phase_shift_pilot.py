"""Offline mechanical tests of the post-close event and training-only ledger."""

from copy import deepcopy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from . import phase_shift_pilot as phase


class Fixture:
    def __init__(self):
        self.pose = np.array([.48, .10, .02, 1., 0., 0., 0.])
        self.closed = False
        self._sim_step_count = 0
        self.terminal = False
        self.raise_on_close = False
        self.robosuite_env = SimpleNamespace(
            cubeB=SimpleNamespace(joints=["target"], size=[.02,.02,.02]), cubeB_body_id=0,
            table_full_size=[1.,1.,.1], table_offset=[0.,0.,0.],
            sim=SimpleNamespace(data=SimpleNamespace(get_joint_qpos=lambda _:self.pose,
                set_joint_qpos=lambda _,p:setattr(self,"pose",p), body_xmat=[np.eye(3)]), forward=lambda:None))
        self.api = SimpleNamespace(close_gripper=self.close)

    def close(self):
        if self.raise_on_close:
            raise RuntimeError("mechanical fault")
        self.closed = True
        self._sim_step_count += 1
        return "returned"

    def task_completed(self):
        return self.terminal

    def snapshot(self):
        return dict(image=str(self.pose.tolist()), state=str(self.closed), step=self._sim_step_count)

    def env(self):
        return SimpleNamespace(_apis={"FrankaControlApi":self.api}, low_level_env=self)


class PhaseTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(patch.stopall)
        patch.object(phase, "snapshot", lambda low:low.snapshot()).start()
        patch.object(phase, "physics_state", lambda low:str((low.closed,low.pose.tolist()))).start()

    def attach(self, scene, low):
        with patch.object(phase, "environment", return_value=low.env()):
            scene.environment(scene.case, scene.seed)

    def test_prefix_comparison_keeps_both_raw_occlusion_ages(self):
        z = {"cubes":{"red":{"visible":False,"estimate_valid":True,"age_s":2.5,"xyz":[1,2,3]},
                      "green":{"visible":True,"estimate_valid":True,"age_s":0.0,"xyz":[2,1,3]}},
             "pending":{"tool":"goto_pose"}, "previous_choice":"continue"}
        reference = deepcopy(z)
        reference["cubes"]["red"]["age_s"] = 48.5
        raw = deepcopy((z,reference))
        self.assertEqual(phase.match_public_observations(z,reference), {"red":{"observed_s":2.5,"reference_s":48.5}})
        self.assertEqual((z,reference), raw)
        for field,value in (("visible",True), ("estimate_valid",False), ("age_s",None), ("xyz",[0,0,0])):
            different = deepcopy(reference)
            different["cubes"]["red"][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                phase.match_public_observations(z,different)
        different = deepcopy(reference)
        different["cubes"]["green"]["age_s"] = 1.0
        with self.assertRaises(ValueError):
            phase.match_public_observations(z,different)
        different = dict(reference, previous_choice="replan")
        with self.assertRaises(ValueError):
            phase.match_public_observations(z,different)

    def test_returned_close_precedes_immediate_green_read_and_fires_once(self):
        control, shifted = Fixture(), Fixture()
        ordinary = phase.PhaseScene("ordinary", 60)
        self.attach(ordinary, control)
        counts = {"turns":1, "perception":1}
        ordinary.query_index("turns", {}, counts, control)
        self.assertEqual(control.api.close_gripper(), "returned")
        scene = phase.PhaseScene("shifted", 60, ordinary=ordinary.event)
        self.attach(scene, shifted)
        before = shifted.pose.copy()
        scene.counts = counts.copy()
        self.assertEqual(shifted.api.close_gripper(), "returned")
        actual_at_read = shifted.pose.copy()
        self.assertEqual(scene.query_index("perception", {}, counts, shifted),1)
        self.assertFalse(np.array_equal(before[:2], actual_at_read[:2]))
        np.testing.assert_array_equal(before[2:], actual_at_read[2:])
        self.assertLessEqual(np.max(abs(actual_at_read[:2])),.48)
        self.assertAlmostEqual(np.linalg.norm(scene.event["requested_xy"]), .06)
        self.assertEqual(scene.event["before"], ordinary.event["before"])
        shifted.api.close_gripper()
        np.testing.assert_array_equal(actual_at_read,shifted.pose)

    def test_missing_failed_and_terminal_closes(self):
        scene, low = phase.PhaseScene("shifted",60), Fixture()
        self.attach(scene,low)
        low.raise_on_close = True
        with self.assertRaises(RuntimeError):
            low.api.close_gripper()
        self.assertIsNone(scene.event)
        row = {}
        scene.finish(row, {"perception":[],"turns":[]})
        self.assertEqual(row["phase_event"]["status"],"no_returned_close")
        terminal, low2 = phase.PhaseScene("shifted",60), Fixture()
        self.attach(terminal,low2)
        low2.terminal=True
        pose=low2.pose.copy()
        low2.api.close_gripper()
        self.assertEqual(terminal.event["status"],"terminal_at_close")
        np.testing.assert_array_equal(low2.pose,pose)

    def test_no_early_or_extra_preclose_query_even_if_robot_catches_error(self):
        ordinary, low = phase.PhaseScene("ordinary",60), Fixture()
        self.attach(ordinary,low)
        ordinary.counts = dict(perception=2,turns=1)
        low.api.close_gripper()
        for bad_kind in ("unexpected_call","premature_close"):
            failed = phase.PhaseScene("shifted",60,ordinary=ordinary.event)
            other = Fixture()
            self.attach(failed,other)
            with self.assertRaises(ValueError):
                if bad_kind == "unexpected_call":
                    failed.query_index("perception",{},dict(perception=2,turns=1),other)
                else:
                    other.api.close_gripper()
            with self.assertRaises(ValueError):
                failed.query_index("turns",{},dict(perception=0,turns=0),other)

    def test_native_cache_ends_exactly_before_postclose_service(self):
        source = {"turns":[{"request":"init"},{"request":"after"}], "perception":[{"state":"pre"},{"state":"post"}]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tape.json"
            event = {"counts":{"turns":1,"perception":1}}
            phase.pair_native_prefix(path,source,event)
            cache = json.loads(path.read_text())
            self.assertEqual(cache,dict(turns=source["turns"][:1],perception=source["perception"][:1]))
            cache["perception"].append({"state":"new target"})
            phase.save(path,cache)
            phase.pair_native_prefix(path,source,event)
            self.assertEqual(cache,json.loads(path.read_text()))
            source["perception"][0]={"state":"different grasp"}
            with self.assertRaises(ValueError):
                phase.pair_native_prefix(path,source,event)

    def test_global_budget_reserves_main_and_incomplete_requests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repeat_dir = root/"paired_transport_results"/"generations"
            primary = root/"sequential_results"
            repeat_dir.mkdir(parents=True)
            primary.mkdir()
            (repeat_dir/"stale-34-continue-draw-1-turn-4-dead.json").touch()
            self.assertEqual(phase.remaining_capacity(root), 19)
            phase.save(primary/"training_freeze.json",{"training_reservations":70})
            self.assertEqual(phase.remaining_capacity(root),39)


if __name__ == "__main__":
    unittest.main()
