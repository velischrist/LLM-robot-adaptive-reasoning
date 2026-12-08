"""Compare one Continue, Quick Fix or native Replan on saved training checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path
from statistics import median
import time

from .gemini import ACTION_EFFORT, action_program
from .pilot import TRAIN_SEEDS, environment, run_arm, save
from .pilot_live import Bank, Captured, check_program


CASES = ("stale", "missed")
ARCHIVE = Path(__file__).with_name("pilot_results")
ACTIONS = ("continue", *ACTION_EFFORT)


def prepare(scratch):
    scratch.mkdir(parents=True, exist_ok=True)
    for case, seed in product(CASES, TRAIN_SEEDS):
        env = environment(case, seed)
        try:
            for action in ACTION_EFFORT:
                def capture(selected, messages, _):
                    save(scratch / f"{case}-{seed}-{selected}.json", messages)
                    raise Captured
                try:
                    arm(env, case, seed, action, capture)
                except Captured:
                    print("captured", case, seed, action, flush=True)
        finally:
            env.low_level_env.robosuite_env.close()


def arm(env, case, seed, action, callback):
    return run_arm(env, case, seed, action, ARCHIVE, callback, live_protocol=True,
                   horizon_s=None, allow_followups=False, action_protocol=True)


def sample(bank, scratch):
    def request(job):
        case, seed, rep, action = job
        messages = json.loads((scratch / f"{case}-{seed}-{action}.json").read_text())
        key = f"{case}-{seed}-{rep}-{action}"
        item = bank.get(key, messages, ACTION_EFFORT[action], submit=True, raw=True)
        print(key, item["seconds"], flush=True)

    jobs = []
    for rep, case, seed in product(range(3), CASES, TRAIN_SEEDS):
        actions = tuple(ACTION_EFFORT)
        for action in actions if (rep + seed) % 2 else reversed(actions):
            jobs.append((case, seed, rep, action))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(request, jobs))


def run(directory, bank, only_continue, wait_for_samples=False, archived_prompt=False):
    for case, seed in product(CASES, TRAIN_SEEDS):
        path = directory / f"{case}-{seed}.json"
        rows = json.loads(path.read_text()) if path.exists() else []
        env = environment(case, seed, archived_prompt=archived_prompt)
        try:
            for rep in range(3):
                offset = (seed + rep) % len(ACTIONS)
                for action in ACTIONS[offset:] + ACTIONS[:offset]:
                    if only_continue and action != "continue":
                        continue
                    if any(r["repeat"] == rep and r["action"] == action for r in rows):
                        continue
                    if wait_for_samples and action != "continue":
                        path_to_sample = bank.directory / f"{case}-{seed}-{rep}-{action}.json"
                        while (not path_to_sample.exists()
                               or "program" not in json.loads(path_to_sample.read_text())):
                            time.sleep(2)
                    inference = 0.
                    def response(selected, messages, _):
                        nonlocal inference
                        key = f"{case}-{seed}-{rep}-{selected}"
                        if not (bank.directory / f"{key}.json").is_file():
                            raise FileNotFoundError(f"Missing generated response for {key}")
                        item = bank.get(key, messages, ACTION_EFFORT[selected], submit=False)
                        code = action_program(selected, item["program"])
                        if code is not None:
                            check_program(code)
                        inference = item["seconds"]
                        return code, inference, item["response_id"]
                    row = arm(env, case, seed, action, response)
                    rows.append(dict(repeat=rep, inference_s=inference, **row))
                    save(path, rows)
                    print(case, seed, rep, action, row["status"], row["remaining_s"], flush=True)
        finally:
            env.low_level_env.robosuite_env.close()


def summarize(directory):
    rows = []
    responses = set()
    for case, seed in product(CASES, TRAIN_SEEDS):
        state = json.loads((ARCHIVE / f"{case}-{seed}.json").read_text())["match"]["state"]
        group = json.loads((directory / f"{case}-{seed}.json").read_text())
        labels = {(r["repeat"], r["action"]) for r in group}
        if len(group) != 9 or labels != set(product(range(3), ACTIONS)):
            raise ValueError(f"Incomplete or duplicated rows: {case}-{seed}")
        for r in group:
            ids = r["response_ids"]
            if (r["state"] != state or (r["case"], r["seed"]) != (case, seed)
                    or r["followup_requests"] or r["remaining_s"] < r["inference_s"]
                    or r["success"] != (r["status"] == "success")):
                raise ValueError(f"Inconsistent trial: {r}")
            if r["action"] == "continue":
                if ids or r["inference_s"]:
                    raise ValueError("Continue incurred a planner call")
            else:
                key = f"{case}-{seed}-{r['repeat']}-{r['action']}"
                answer = json.loads((directory / "generations" / f"{key}.json").read_text())
                if (ids != [answer["response_id"]] or answer["response_id"] in responses
                        or r["inference_s"] != answer["seconds"]
                        or answer["effort"] != ACTION_EFFORT[r["action"]]):
                    raise ValueError(f"Unmatched planner response: {key}")
                responses.update(ids)
        rows.extend(group)
    if len(responses) != 24:
        raise ValueError("Expected 24 independent planner responses")
    for case, action in product(CASES, ACTIONS):
        group = [r for r in rows if (r["case"], r["action"]) == (case, action)]
        times = [r["remaining_s"] for r in group]
        print(case, action, f"{sum(r['success'] for r in group)}/{len(group)}",
              f"median total {median(times):.2f}s (range {min(times):.2f}–{max(times):.2f}s)",
              f"median inference {median(r['inference_s'] for r in group):.2f}s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "sample", "continue", "run", "summary"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--archived-prompt", action="store_true",
                        help="Replay the original Step 5 programs under their recorded prompt")
    parser.add_argument("--wait-for-samples", action="store_true",
                        help="Wait outside the measured rollout while a separate sample job runs")
    args = parser.parse_args()
    if args.archived_prompt and args.phase not in ("run", "continue"):
        parser.error("--archived-prompt applies only to replay")
    if args.phase in ("sample", "prepare") and args.scratch is None:
        parser.error("--scratch is required for prepare and sample")
    if args.phase == "summary":
        summarize(args.directory)
    elif args.phase == "prepare":
        prepare(args.scratch)
    elif args.phase == "sample":
        sample(Bank(args.directory, 24), args.scratch)
    else:
        run(args.directory, Bank(args.directory, 0), args.phase == "continue", args.wait_for_samples,
            args.archived_prompt)


if __name__ == "__main__":
    main()
