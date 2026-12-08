"""Replay saved Step 5 Fast/Deep choices with fresh camera input."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

from .pilot import CASES, TRAIN_SEEDS, CallLimit, digest, environment, run_arm, save
from .pilot_live import check_program


def replay(env, archive, case, seed, rep, action, *, horizon_s=90):
    generations = archive / "generations"
    if not (archive / f"{case}-{seed}.json").is_file():
        raise FileNotFoundError(f"Missing archived checkpoint for {case}, seed {seed}")
    base = f"{case}-{seed}-{rep}"
    calls = []
    missing = {}
    low = env.low_level_env
    fresh = low.get_camera_observation

    def camera_read():
        # The corrected prefix originally used a cached image to construct its
        # pending arguments. Rebuild that frame before applying the intervention.
        if case == "corrected" and not calls:
            return low.get_observation()
        return fresh()

    def saved(effort, messages, _):
        begin = time.monotonic()
        key = f"{base}-{effort}" if not calls else f"{base}-{action}-follow-{len(calls)}"
        path = generations / f"{key}.json"
        signature = digest(messages)
        item = json.loads(path.read_text()) if path.exists() else None
        if item is None or item["prompt_hash"] != signature or item["effort"] != effort:
            if not calls:
                raise ValueError(f"Original intervention does not match {key}")
            missing.update(key=key, prompt_hash=signature, archived=path.exists())
            raise CallLimit(key)
        check_program(item["program"])
        calls.append(item["response_id"])
        return item["program"], item["seconds"] - (time.monotonic() - begin), item["response_id"]

    with patch.object(low, "get_camera_observation", camera_read):
        row = run_arm(env, case, seed, action, archive, saved, live_protocol=True, horizon_s=horizon_s)
    if missing:
        row.update(status="needs_new_followup", missing=missing)
    if row["response_ids"] != calls or not calls:
        raise ValueError("Saved response ledger mismatch")
    return dict(repeat=rep, wall_limit_s=horizon_s, **row)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--case", choices=CASES)
    p.add_argument("--action", choices=("fast", "deep"))
    p.add_argument("--no-wall-deadline", action="store_true",
                   help="Still charge inference time and enforce the simulator step limit")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    for case in (args.case,) if args.case else CASES:
        results = []
        for seed in TRAIN_SEEDS:
            env = environment(case, seed, archived_prompt=True)
            try:
                for rep in range(3):
                    actions = ("fast", "deep") if (seed + rep) % 2 else ("deep", "fast")
                    for action in (args.action,) if args.action else actions:
                        row = replay(env, args.archive, case, seed, rep, action,
                                     horizon_s=None if args.no_wall_deadline else 90)
                        results.append(row)
                        save(args.output / f"{case}.json", results)
                        print(case, seed, rep, action, row["status"], flush=True)
            finally:
                env.low_level_env.robosuite_env.close()


if __name__ == "__main__":
    main()
