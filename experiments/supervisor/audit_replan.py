"""Replay the three held-cube sampler failures and two format failures offline."""

import json
from pathlib import Path

from .action_pilot import arm
from .gemini import action_program
from .pilot import digest, environment
from .pilot_live import check_program


ROOT = Path(__file__).with_name("action_results")


def replay(case, seed, repeat):
    key = f"{case}-{seed}-{repeat}-replan"
    answer = json.loads((ROOT / "generations" / f"{key}.json").read_text())
    raw = answer["program"]
    original = next(row for row in json.loads((ROOT / f"{case}-{seed}.json").read_text())
                    if row["action"] == "replan" and row["repeat"] == repeat)
    if original["success"] or original["response_ids"] != [answer["response_id"]]:
        raise ValueError(f"Unexpected source trial for {key}")

    def diagnostic(action, messages, checkpoint):
        if digest(messages) != answer["prompt_hash"] or checkpoint["state"] != original["state"]:
            raise ValueError(f"Different handoff for {key}")
        if case == "stale":
            last, outcome = checkpoint["checkpoint"]["history"][-1]
            assert last["name"] == "goto_pose" and outcome == "returned"
            rotation = last["arguments"]["quaternion_wxyz"]
            lookup = 'sample_grasp_pose("red cube")'
            code = action_program(action, raw)
            assert code.count(lookup) == 1
            code = code.replace(lookup, f"(None, {rotation!r})")
        else:
            assert raw.startswith("```python\n") and action_program(action, raw) is None
            code = action_program(action, "REGENERATE\n" + raw)
        check_program(code)
        return code, answer["seconds"], answer["response_id"]

    env = environment(case, seed, archived_prompt=True)
    try:
        row = arm(env, case, seed, "replan", diagnostic)
        return dict(source=key, state=row["state"], original_status=original["status"],
                    diagnostic_status=row["status"], response_id=answer["response_id"])
    finally:
        env.low_level_env.robosuite_env.close()


if __name__ == "__main__":
    for args in (("stale", 1, 0), ("stale", 1, 2), ("stale", 2, 2),
                 ("missed", 2, 0), ("missed", 2, 1)):
        print(json.dumps(replay(*args)), flush=True)
