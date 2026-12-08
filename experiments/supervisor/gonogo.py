"""Go/no-go: does the simple warning rule beat native CaP-X on disturbed training layouts?

Native CaP-X is the Continue-first policy: every pending motion runs and native
feedback follows each block exit or error (Step 3 verified this matches native calls).
The rule acts identically until its first camera/gripper warning, so its episode is
the native episode branched at that decision: Quick Fix first, Replan on later
warnings, native feedback unchanged. An episode with no warning is shared by both
arms and contributes a paired difference of exactly zero.

Run from the CaP-X environment with IK, SAM3, Contact-GraspNet and the proxy up:
    python -m experiments.supervisor.gonogo native --limit 120
    python -m experiments.supervisor.gonogo rule --limit 120
    python -m experiments.supervisor.gonogo summary
"""

import argparse
import json
from pathlib import Path
import random
from statistics import mean

from .collect import collect
from .pilot import save


OUT = Path(__file__).with_name("gonogo_results")
SEEDS = (16, 17, 18, 19, 20, 21)  # Fresh training seeds; 3-15 used, 100-299 held out.
CASES = ("stale", "missed")       # One target shift, reverse stack.
LABELS = {"stale": "Moved target", "missed": "Reverse stack"}

# Pre-registered before any episode was run. Sums run over all paired episodes.
MIN_INTERVENTIONS = 2      # Fewer rule interventions means no opportunity: NO-GO.
MIN_TIME_GAIN = 0.05       # Equal successes need >= 5% lower mean total time: GO.
MAX_TIME_COST = 0.20       # More successes may cost <= 20% extra mean time: GO.


def verdict(n_interventions, success_native, success_rule, time_native, time_rule):
    if n_interventions < MIN_INTERVENTIONS:
        return "NO-GO", "the rule rarely intervened, so there is little to learn"
    change = time_rule / time_native - 1
    if success_rule < success_native:
        return "NO-GO", "the rule lost successes"
    if success_rule == success_native:
        if change <= -MIN_TIME_GAIN:
            return "GO", "same successes in less time"
        return "NO-GO", "same successes without a meaningful time saving"
    if change <= MAX_TIME_COST:
        return "GO", "more successes at an acceptable time cost"
    return "EXTEND", "more successes, but at a large time cost; add seeds 22-27"


def first_warning(parent):
    for i, row in enumerate(parent["tape"]["decisions"]):
        if row["flags"]:
            assert row["action"] == "continue"
            return i
    return None


def episodes():
    for seed in SEEDS:
        for case in CASES:
            yield case, seed


def native_path(case, seed):
    return OUT / f"{case}-{seed}-continue.json"


def rule_path(case, seed, i):
    return OUT / f"{case}-{seed}-continue-d{i}-quick_fix-then-rule.json"


def bootstrap(diffs, n=10000, seed=0):
    rng = random.Random(seed)
    means = sorted(mean(rng.choices(diffs, k=len(diffs))) for _ in range(n))
    return means[int(.025 * n)], means[int(.975 * n) - 1]


def pairs():
    rows = []
    for case, seed in episodes():
        native = json.loads(native_path(case, seed).read_text())
        assert native["policy"] == "continue" and not native["fork"]
        assert all(d["choice"] == "continue" for d in native["trace"]["decisions"])
        n_time = native["trace"]["timing"]["total_ns"] / 1e9
        i = first_warning(native)
        row = dict(case=case, seed=seed, warning_decision=i,
                   native_success=native["trace"]["success"], native_s=n_time,
                   native_calls=len(native["tape"]["turns"]), native_status=native["trace"]["status"])
        if i is None:
            row.update(rule_success=row["native_success"], rule_s=n_time, rule_new_calls=0,
                       warning=None, rule_status=row["native_status"], rule_report=None, rule_choices=None)
        else:
            path = rule_path(case, seed, i)
            rule = json.loads(path.read_text())
            tape, trace = rule["tape"], rule["trace"]
            original = native["tape"]["decisions"]
            assert rule["after_fork"] == "rule" and rule["fork"] == [i, "quick_fix"]
            assert tape["decisions"][:i] == original[:i]
            assert tape["decisions"][i]["state"] == original[i]["state"]
            assert tape["decisions"][i]["z"] == original[i]["z"]
            assert trace["decisions"][i]["choice"] == "quick_fix"
            suffix = (trace["timing"]["total_ns"] - trace["decisions"][i]["start_ns"]) / 1e9
            assert rule["from_decision_s"] == suffix
            assert rule["comparable_total_s"] == native["trace"]["decisions"][i]["start_ns"] / 1e9 + suffix
            new = [t for t in tape["turns"] if t["key"].startswith(path.stem + "-turn-")]
            row.update(rule_success=trace["success"], rule_s=rule["comparable_total_s"],
                       rule_new_calls=len(new), warning=original[i]["flags"],
                       rule_status=trace["status"], rule_report=path.name,
                       rule_choices=[d["choice"] for d in trace["decisions"][i:] if d["choice"] != "continue"])
        rows.append(row)
    return rows


def summary():
    rows = pairs()
    lines = ["# Go/no-go: simple rule versus native CaP-X", ""]
    groups = [(LABELS[c], [r for r in rows if r["case"] == c]) for c in CASES] + [("All", rows)]
    lines += ["| Condition | Episodes | Rule intervened | Native stacked | Rule stacked | "
              "Native mean s | Rule mean s | Mean paired difference s (95% bootstrap) |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for name, group in groups:
        diffs = [r["rule_s"] - r["native_s"] for r in group]
        lo, hi = bootstrap(diffs)
        lines.append(f"| {name} | {len(group)} | {sum(r['warning_decision'] is not None for r in group)} | "
                     f"{sum(r['native_success'] for r in group)} | {sum(r['rule_success'] for r in group)} | "
                     f"{mean(r['native_s'] for r in group):.1f} | {mean(r['rule_s'] for r in group):.1f} | "
                     f"{mean(diffs):+.1f} ({lo:+.1f}, {hi:+.1f}) |")
    decision, reason = verdict(sum(r["warning_decision"] is not None for r in rows),
                               sum(r["native_success"] for r in rows), sum(r["rule_success"] for r in rows),
                               mean(r["native_s"] for r in rows), mean(r["rule_s"] for r in rows))
    lines += ["", f"**Pre-registered verdict: {decision}** ({reason}).", "",
              "## Episodes", "",
              "| Condition | Seed | First warning | Native | Rule | Rule repairs | New rule calls |",
              "|---|---:|---|---|---|---|---:|"]
    for r in rows:
        native = f"{'stacked' if r['native_success'] else 'failed'}, {r['native_s']:.1f} s"
        if r["warning_decision"] is None:
            warn, rule = "none", "same episode"
        else:
            warn = f"decision {r['warning_decision']}: {', '.join(r['warning'])}"
            rule = f"[{'stacked' if r['rule_success'] else 'failed'}, {r['rule_s']:.1f} s]({r['rule_report']})"
        lines.append(f"| {LABELS[r['case']]} | {r['seed']} | {warn} | [{native}]({native_path(r['case'], r['seed']).name}) | "
                     f"{rule} | {', '.join(r['rule_choices'] or []) or '-'} | {r['rule_new_calls']} |")
    calls = sum(r["native_calls"] for r in rows) + sum(r["rule_new_calls"] for r in rows)
    lines += ["", f"Model responses used: {calls} "
              f"({sum(r['native_calls'] for r in rows)} native, {sum(r['rule_new_calls'] for r in rows)} rule branches).", ""]
    save(OUT / "summary.json", dict(verdict=decision, reason=reason, rows=rows))
    text = "\n".join(lines)
    (OUT / "RESULTS.md").write_text(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("native", "rule", "summary"))
    parser.add_argument("--limit", type=int, default=0, help="batch-wide cap on new model requests")
    args = parser.parse_args()
    if args.stage == "summary":
        summary()
        return
    for case, seed in episodes():
        if args.stage == "native":
            collect(case, seed, "continue", args.limit, output=OUT)
            continue
        parent = json.loads(native_path(case, seed).read_text())
        i = first_warning(parent)
        print(case, seed, "first warning:", i, parent["tape"]["decisions"][i]["flags"] if i is not None else "", flush=True)
        if i is not None:
            collect(case, seed, "continue", args.limit, (i, "quick_fix"), output=OUT, after_fork="rule")


if __name__ == "__main__":
    main()
