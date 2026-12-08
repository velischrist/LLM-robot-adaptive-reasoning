"""Step 5 single-intervention comparison using the native CaP-X feedback turn."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import requests

from .gemini import replacement_planner
from .pilot import digest, environment, run_arm, save
from .pilot_live import check_program


SEEDS = (3, 4, 5, 6)
CASES = ("stale", "missed")
ACTIONS = ("quick_fix", "replan")
POST = requests.post


def branch(env, root, case, seed, rep, action, verify):
    prefix = f"{case}-{seed}-{action}"
    fingerprint = root / "requests" / f"{prefix}.json"
    answer = root / "generations" / f"{prefix}-{rep}.json"
    plan = replacement_planner(env, archived_quick_fix=True)
    http_s = credit = 0.
    response_id = None

    def transport(url, **kwargs):
        nonlocal http_s, credit, response_id
        if response_id is not None or url not in (
                "http://localhost:8110/chat/completions", "http://127.0.0.1:8110/chat/completions"):
            raise RuntimeError("Unexpected second request or destination")
        body = kwargs["json"] if "json" in kwargs else json.loads(kwargs["data"])
        images = [p["image_url"]["url"] for m in body["messages"] if isinstance(m["content"], list)
                  for p in m["content"] if p["type"] == "image_url"]
        if len(images) != 1 or body.get("reasoning_effort") != ("low" if action == "quick_fix" else None):
            raise RuntimeError("Unexpected image count or effort")
        body_text = json.dumps(body)
        if any(s in body_text for s in ("cube_disturbance", "requested_delta_xy_m", "actual_delta_xy_m")):
            raise RuntimeError("Evaluator data in request")
        if action == "replan" and ("supervisor_observation" in body_text or "Supervisor interrupted line" not in body_text):
            raise RuntimeError("Expected the native interrupted-block feedback")
        signature = dict(body_sha256=digest(body), camera_sha256=hashlib.sha256(images[0].encode()).hexdigest(),
                         effort=body.get("reasoning_effort"))
        if verify:
            save(fingerprint, signature)
            content = ("REGENERATE\n```python\nassert quat == [0., 0., 1., 0.]\n```"
                       if action == "replan" else "pass")
            data = dict(id="offline", model=body["model"], choices=[
                dict(message=dict(content=content), finish_reason="stop")])
        else:
            if json.loads(fingerprint.read_text()) != signature:
                raise RuntimeError(f"Different request at {prefix}")
            if answer.exists():
                item = json.loads(answer.read_text())
                if item["body_sha256"] != signature["body_sha256"] or "reply" not in item:
                    raise RuntimeError(f"Unresolved or mismatched submission {answer}")
                data = item["reply"]
                credit = http_s = item["http_s"]
            else:
                with answer.open("x") as f:
                    json.dump(signature, f)
                start = time.monotonic()
                response = POST(url, **kwargs)
                http_s = time.monotonic() - start
                response.raise_for_status()
                data = response.json()
                save(answer, dict(**signature, http_s=http_s, reply=data))
        response_id = data["id"]
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps(data).encode()
        return response

    def choose(selected, cp, view):
        with patch("requests.post", side_effect=transport):
            result = plan(selected, cp, view)
        if result.program is not None:
            check_program(result.program)
        return result.program, credit, response_id

    row = run_arm(env, case, seed, action, root / "checkpoints", choose, live_protocol=True,
                  action_protocol=True, native_turn=True, horizon_s=None, allow_followups=False)
    if verify and row["status"] != "program ended":
        raise RuntimeError(f"Local regeneration/namespace check failed: {row}")
    return dict(repeat=rep, inference_s=http_s, **row)


def summarize(root):
    rows = [json.loads(p.read_text()) for p in (root / "outcomes").glob("*.json")]
    assert len(rows) == len({r["response_ids"][0] for r in rows}) == 32
    for case in CASES:
        for action in ACTIONS:
            group = [r for r in rows if (r["case"], r["action"]) == (case, action)]
            assert sorted((r["seed"], r["repeat"]) for r in group) == [(s, i) for s in SEEDS for i in range(2)]
            for r in group:
                seed = r["seed"]
                checkpoint = json.loads((root / "checkpoints" / f"{case}-{seed}.json").read_text())
                assert r["state"] == checkpoint["match"]["state"] and r["followup_requests"] == 0
                assert r["remaining_s"] >= r["inference_s"] and r["success"] == (r["status"] == "success")
                key = f"{case}-{seed}-{action}"
                signature = json.loads((root / "requests" / f"{key}.json").read_text())
                item = json.loads((root / "generations" / f"{key}-{r['repeat']}.json").read_text())
                assert r["response_ids"] == [item["reply"]["id"]] and r["inference_s"] == item["http_s"]
                assert all(item[k] == v for k, v in signature.items())
            print(case, action, sum(r["success"] for r in group), "/", len(group),
                  "mean total", statistics.mean(r["remaining_s"] for r in group),
                  "mean inference", statistics.mean(r["inference_s"] for r in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", "live", "summary"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    root = args.directory
    if args.phase == "summary":
        return summarize(root)
    for name in ("checkpoints", "requests", "generations", "outcomes"):
        (root / name).mkdir(parents=True, exist_ok=True)
    verify = args.phase == "verify"
    if not verify and not (root / "verified.json").exists():
        raise RuntimeError("Verify all checkpoint pairs before sampling")
    for case_idx, case in enumerate(CASES):
        for seed in SEEDS:
            env = environment(case, seed)
            try:
                for rep in range(1 if verify else 2):
                    for action in ACTIONS if (case_idx + seed + rep) % 2 else reversed(ACTIONS):
                        path = root / "outcomes" / f"{case}-{seed}-{action}-{rep}.json"
                        if not verify and path.exists():
                            continue
                        row = branch(env, root, case, seed, rep, action, verify)
                        if not verify:
                            save(path, row)
                        print(args.phase, case, seed, action, rep, row["status"], flush=True)
                sigs = [json.loads((root / "requests" / f"{case}-{seed}-{a}.json").read_text()) for a in ACTIONS]
                if sigs[0]["camera_sha256"] != sigs[1]["camera_sha256"]:
                    raise RuntimeError(f"Different camera images: {case}-{seed}")
            finally:
                env.low_level_env.robosuite_env.close()
    if verify:
        save(root / "verified.json", dict(training_seeds=SEEDS, repeats=2, cases=CASES,
                                          capx_revision="53e9966d7a8e2fa7494676772bccc35280f5c0ed"))
    else:
        summarize(root)


if __name__ == "__main__":
    main()
