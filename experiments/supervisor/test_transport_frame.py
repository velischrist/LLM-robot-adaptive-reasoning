"""Offline regression tests for exact, request-specific native camera replay."""

from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import sequential_study as study


class MatchedFrameTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.native = np.arange(36, dtype=np.uint8).reshape(3, 4, 3)
        self.replay = self.native.copy()
        self.replay[1, 2, 0] += 1
        self.arm = study.StudyArm.__new__(study.StudyArm)
        self.arm.output = Path(directory.name)
        self.arm.reference = {"turns":[{"request":"unregistered"}, {"request":"certified"}]}
        self.arm.frames = {"certified":{
            "state":"same-physics", "step":8, "native_frame":"native.npy",
            "native_rgb_sha256":sha256(self.native.tobytes()).hexdigest(),
            "replay_rgb_sha256":sha256(self.replay.tobytes()).hexdigest(),
        }}
        self.frame_path = self.arm.output / "native.npy"
        np.save(self.frame_path, self.native)
        self.render = Mock(return_value=self.replay)
        self.env = SimpleNamespace(low_level_env=SimpleNamespace(state="same-physics", _sim_step_count=8),
                                   render=self.render)
        state_patch = patch.object(study, "physics_state", lambda robot:robot.state)
        state_patch.start()
        self.addCleanup(state_patch.stop)

    def test_exact_recorded_replay_gets_native_pixels(self):
        with self.arm.matched_frame(self.env, 1, "automatic"):
            rendered = self.env.render(mode="rgb_array")
        self.render.assert_called_once_with(mode="rgb_array")
        np.testing.assert_array_equal(rendered, self.native)
        self.assertIs(self.env.render, self.render)
        self.assertEqual(self.replay[1, 2, 0], int(self.native[1, 2, 0]) + 1)

    def test_already_native_pixels_pass_through_without_disk_access(self):
        self.render.return_value = self.native
        self.frame_path.unlink()
        with self.arm.matched_frame(self.env, 1, "automatic"):
            self.assertIs(self.env.render(), self.native)

    def test_other_stages_and_requests_are_never_substituted(self):
        for index, stage in ((1,"supervisor"), (1,"initial"), (0,"automatic"), (2,"automatic")):
            with self.subTest(index=index, stage=stage), self.arm.matched_frame(self.env,index,stage):
                self.assertIs(self.env.render, self.render)
                self.assertIs(self.env.render(), self.replay)

    def test_uncertified_pixel_change_or_altered_disk_frame_is_rejected(self):
        unexpected = self.replay.copy()
        unexpected[0, 0, 2] += 1
        for raw, stored in ((unexpected, self.native), (self.replay, unexpected)):
            with self.subTest(raw_is_replay=raw is self.replay):
                self.render.return_value = raw
                np.save(self.frame_path, stored)
                with self.assertRaises(AssertionError), self.arm.matched_frame(self.env,1,"automatic"):
                    self.env.render()
                self.assertIs(self.env.render, self.render)

    def test_both_recognized_frames_require_matching_physics_and_step(self):
        for raw in (self.native,self.replay):
            for state, step in (("other-physics",8), ("same-physics",9)):
                with self.subTest(native=raw is self.native,state=state,step=step):
                    self.env.low_level_env.state, self.env.low_level_env._sim_step_count = state, step
                    self.render.return_value = raw
                    with self.assertRaises(AssertionError), self.arm.matched_frame(self.env,1,"automatic"):
                        self.env.render()
                    self.assertIs(self.env.render, self.render)


if __name__ == "__main__":
    unittest.main()
