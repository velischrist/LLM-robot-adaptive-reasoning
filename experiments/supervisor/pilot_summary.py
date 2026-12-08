"""Verify the saved Step 5 comparisons and summarize them without inference."""

import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean, median


CASES = ("ordinary", "stale", "corrected", "missed")
ACTIONS = ("continue", "fast", "deep")


def read(path):
    return json.loads(path.read_text())


def summarize(directory):
    samples = {f.stem: read(f) for f in (directory / "generations").glob("*.json")}
    if len(samples) > 96:
        raise ValueError("Exceeded the Step 5 call budget")
    by_id = {v["response_id"]: v for v in samples.values() if "response_id" in v}
    if len(by_id) != len(samples):
        raise ValueError("Unresolved submission or duplicate response ID")
    billing = read(directory / "billing.json")
    charges = billing["generations"]
    total = sum(Decimal(v["total_cost_usd"]) for v in charges.values())
    if set(charges) != set(by_id) or total != Decimal(billing["total_cost_usd"]):
        raise ValueError("Recorded charges do not reconcile to the saved responses")
    results = {}
    for case in CASES:
        rows = []
        for seed in (1, 2):
            key = f"{case}-{seed}"
            expected = read(directory / f"{key}.json")["match"]["state"]
            arms = read(directory / f"{key}-live.json")
            pairs = {(r["repeat"], r["action"]) for r in arms}
            if len(arms) != 9 or pairs != {(i, a) for i in range(3) for a in ACTIONS}:
                raise ValueError(f"Incomplete action comparison for {key}")
            hashes = set()
            for row in arms:
                if row["state"] != expected or row["case"] != case or row["seed"] != seed:
                    raise ValueError(f"Unmatched branch for {key}")
                refs = row["response_ids"]
                for rid in refs:
                    if rid not in by_id:
                        raise ValueError(f"Unknown generation {rid}")
                if row["action"] != "continue":
                    effort = {"fast": "low", "deep": "high"}[row["action"]]
                    request = samples[f"{key}-{row['repeat']}-{effort}"]
                    if refs[0] != request["response_id"] or request["effort"] != effort:
                        raise ValueError(f"Incorrect primary generation for {key}")
                    hashes.add(request["prompt_hash"])
                if sum(by_id[rid]["seconds"] for rid in refs) > row["remaining_s"] + .01:
                    raise ValueError(f"Planning time exceeds trajectory time for {key}")
            if len(hashes) != 1:
                raise ValueError(f"Different primary prompts for {key}")
            rows.extend(arms)
        results[case] = {}
        for action in ACTIONS:
            selected = [r for r in rows if r["action"] == action]
            complete = [r for r in selected if r["status"] != "budget_censored"]
            times = [r["remaining_s"] for r in complete]
            results[case][action] = dict(
                attempts=len(selected), terminal=len(complete),
                success=sum(r["success"] for r in complete),
                success_without_followup=sum(r["success"] and r["followup_requests"] == 0
                                             for r in selected),
                statuses=dict(Counter(r["status"] for r in selected)),
                mean_terminal_s=mean(times) if times else None,
                median_terminal_s=median(times) if times else None,
            )
    panel = read(directory / "live-policy-panel.json")
    policies = {"native", "continue", "rule", "script", "fast", "deep", "alternating"}
    if ({r["policy"] for r in panel} != policies or len(panel) != len(policies)
            or len({r["initial_id"] for r in panel}) != 1 or len({r["start"] for r in panel}) != 1):
        raise ValueError("Incomplete or unmatched policy panel")
    return dict(calls=len(samples), cost_usd=str(total),
                calls_by_effort=dict(Counter(v["effort"] for v in samples.values())),
                checkpoints=results, full_policies=panel)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(summarize(parser.parse_args().directory), indent=2))
