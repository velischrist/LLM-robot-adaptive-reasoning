"""Verify all three effort settings at the CaP-X proxy's outbound transport."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import numpy as np
from fastapi.testclient import TestClient
from capx.serving import openrouter_server
from openai import AsyncOpenAI

from .gemini import ACTION_EFFORT, MODEL, archived_action_messages, action_program, request_body
from .hook import Call, Checkpoint


class TestEffort(unittest.TestCase):
    def test_archived_action_requests_share_evidence(self):
        task = [{"role": "user", "content": [{"type": "text", "text": "Stack red on green."}]}]
        env = SimpleNamespace(_full_prompt=task, cfg=SimpleNamespace(multi_turn_prompt=None))
        cp = Checkpoint(Call("open_gripper", {}), ((Call("close_gripper", {}), "returned"),),
                        "close_gripper()\nopen_gripper()")
        z = {"delta": {"green": [0.01, 0.02, 0.0]}}
        view = dict(rgb=np.zeros((5, 5, 3), dtype=np.uint8),
                    gripper_xyz_wxyz_opening=np.zeros(8), supervisor_observation=z)
        images = []
        for action in ACTION_EFFORT:
            parts = archived_action_messages(env, action, cp, view)[-1]["content"]
            images.append([p["image_url"]["url"] for p in parts if p["type"] == "image_url"][-1])
            prompt = " ".join(p["text"] for p in parts if p["type"] == "text")
            for key, value in (("supervisor_observation", z), ("previous_program", cp.program),
                               ("cancelled_call", {"name": "open_gripper", "arguments": {}})):
                self.assertIn(json.dumps({key: value})[1:-1], prompt)
            self.assertIn("returned", prompt)
            self.assertIn("smallest local repair" if action == "quick_fix" else "REGENERATE", prompt)
        self.assertEqual(images[0], images[1])
        self.assertEqual(len(task[-1]["content"]), 1)
        self.assertEqual(ACTION_EFFORT, {"quick_fix": "low", "replan": "medium"})
        self.assertIsNone(action_program("replan", "FINISH"))
        self.assertEqual(action_program("replan", "REGENERATE\n```python\nopen_gripper()\n```"),
                         "open_gripper()")

    def test_outbound_request(self):
        requests_seen = []

        def capture(request):
            requests_seen.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "test", "model": MODEL, "created": 0, "object": "chat.completion",
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": "pass"}}],
            })

        transport = httpx.AsyncClient(transport=httpx.MockTransport(capture))
        with patch.object(openrouter_server, "AsyncOpenAI",
                          side_effect=lambda **kw: AsyncOpenAI(http_client=transport, **kw)):
            app = openrouter_server.create_app("fixture", "https://example.invalid/v1")
        messages = [{"role": "user", "content": "fixture"}]
        with TestClient(app) as client:
            for effort in ("medium", "low", "high"):
                body = request_body(messages, effort)
                response = client.post("/chat/completions", json=body)
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(requests_seen[-1], dict(body, stream=False))
        self.assertEqual(len(requests_seen), 3)
