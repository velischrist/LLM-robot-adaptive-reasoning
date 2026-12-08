"""Repeat three recorded training decisions using the updated repair prompts."""

import argparse
import json
from pathlib import Path
from statistics import mean

from .collect import collect
from .pilot import save
from .targeted import OUT as PARENTS


OUT = Path(__file__).with_name("updated_matched_results")
CHECKPOINTS = (
    ("missed lift", "stale", 13, 4),
    ("off-target release", "missed", 14, 9),
    ("aligned release", "stale", 14, 3),
)


def trials():
    # Interleave checkpoints and reverse repair order across repeats.
    for action, repeat in (("continue", 1), ("quick_fix", 1), ("replan", 1),
                           ("replan", 2), ("quick_fix", 2)):
        for label, case, seed, index in CHECKPOINTS:
            yield label, case, seed, index, action, repeat


def summary():
    rows = []
    model_ids = set()
    repair_requests = {}
    for label, case, seed, index, action, repeat in trials():
        key = f"{case}-{seed}-rule"
        parent = json.loads((PARENTS / f"{key}.json").read_text())
        path = OUT / f"{key}-d{index}-{action}-r{repeat}.json"
        run = json.loads(path.read_text())
        tape, trace = run["tape"], run["trace"]
        assert run["prompt_version"] == 2 and run["repeat"] == repeat
        checkpoint = parent["tape"]["decisions"][index]
        actual = tape["decisions"][index]
        assert all(actual[k] == checkpoint[k] for k in ("z", "state", "step"))
        assert trace["decisions"][index]["choice"] == actual["action"] == action
        assert tape["decisions"][:index] == parent["tape"]["decisions"][:index]
        start = trace["decisions"][index]["start_ns"]
        events = [e for e in trace["timing"]["events"] if e["end_ns"] > start]
        duration = sum(e["end_ns"] - max(start, e["start_ns"]) for e in events)
        assert duration == trace["timing"]["total_ns"] - start
        turns = [t for t in tape["turns"] if t["key"].startswith(path.stem + "-turn-")]
        if action != "continue":
            request = turns[0]["request"]
            assert repair_requests.setdefault((key, index, action), request) == request
        for t in turns:
            assert t["id"] not in model_ids
            model_ids.add(t["id"])
        automatic = [e for e in events if e["category"] == "automatic_replan"]
        rows.append(dict(checkpoint=label, case=case, seed=seed, decision=index, step=actual["step"],
                         action=action, repeat=repeat, physically_stacked=trace["success"],
                         endpoint=trace["status"], seconds=duration/1e9, fresh_calls=len(turns),
                         automatic_feedback_turns=sum(not e.get("cached", False) for e in automatic),
                         automatic_feedback_seconds=sum(e["end_ns"]-e["start_ns"] for e in automatic)/1e9,
                         report=path.name))
    save(OUT / "summary.json", rows)
    lines = ["# Matched continuations with the updated prompts", "",
             "[Watch the 15 verified replays](videos/index.html). Each video starts with the shared episode prefix "
             "and pauses at the matched choice. Use the recorded seconds below for elapsed time including inference.", "",
             "Seconds run from the selected decision to the native endpoint, including failures, "
             "all later interventions, robot execution, perception and automatic feedback. "
             "Success is the simulator's physical stack score at that endpoint.", "",
             "| Checkpoint | First action | Successful | Mean seconds | Attempts in seconds (physical result) | Automatic feedback turns per attempt |",
             "|---|---|---:|---:|---|---|"]
    for label, *_ in CHECKPOINTS:
        for action in ("continue", "quick_fix", "replan"):
            group = [r for r in rows if (r["checkpoint"], r["action"]) == (label, action)]
            score = sum(r["physically_stacked"] for r in group)
            samples = ", ".join(f"[{r['seconds']:.1f} ({'stacked' if r['physically_stacked'] else 'failed'})]({r['report']})"
                                for r in group)
            turns = ", ".join(str(r["automatic_feedback_turns"]) for r in group)
            lines.append(f"| {label.capitalize()} | {action.replace('_',' ').title()} | {score}/{len(group)} | "
                         f"{mean(r['seconds'] for r in group):.1f} | {samples} | {turns} |")
    lines.extend(["", "## Protocol", "",
                  "Training checkpoints were shifted layout 13, decision 4 (missed lift), "
                  "reverse layout 14, decision 9 (off-target release), and shifted layout 14, decision 3 (aligned release). "
                  "Each continuation verifies the saved physical state, pending motion, and supervisor observation. "
                  "Earlier programs and perception samples are replayed up to the decision. "
                  "Both repeats of each repair received the same first request and independently sampled a reply. "
                  "After the selected action, all arms use the same simple rule and updated prompts. "
                  "Native feedback follows block exits and errors. Continue can incur later planning time. "
                  "Shared initial planning and all other pre-checkpoint time are excluded.", "",
                  f"The 15 continuations used {len(model_ids)} distinct new model responses. "
                  "One Continue and two independent samples per repair at each checkpoint give descriptive counts only. "
                  "See the [trial-level timings and feedback counts](summary.json), "
                  "[collection script](../updated_matched.py), and [simulator and model settings](../targeted_results/README.md#setup).",
                  ""])
    (OUT / "README.md").write_text("\n".join(lines))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="batch-wide cap on new model requests")
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        for _, case, seed, index, action, repeat in trials():
            collect(case, seed, "rule", args.limit, (index, action), output=OUT,
                    parent_directory=PARENTS, repeat=repeat)
    for row in summary():
        print(row["checkpoint"], row["action"], row["repeat"], row["physically_stacked"],
              round(row["seconds"], 1), row["automatic_feedback_turns"])


if __name__ == "__main__":
    main()
