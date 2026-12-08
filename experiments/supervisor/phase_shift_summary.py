"""Summarize a completed or budget-limited phase-shift training batch, offline."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).with_name("phase_shift_training_results")
CUES = ("aligned", "projected miss", "occluded")


def read(path):
    return json.loads(path.read_text())


def measured(episode, stage, choice):
    witness = episode["carries"][stage]
    suffix = episode["decisions"][witness["index"]:]
    assert suffix[0]["choice"] == choice and all(d["choice"] == "continue" for d in suffix[1:])
    return dict(success=episode["success"], remaining_s=sum(d["charged_s"] for d in suffix),
                total_s=episode["total_s"], audit_snapshot_s=episode["audit_snapshot_s"],
                early_calls=sum(t["stage"] == "supervisor" for t in episode["turns"]),
                automatic_calls=sum(t["stage"] == "automatic" for t in episode["turns"]))


def pair(root, case, seed, stage, draw, reference):
    names = ("continue", "first") if stage == 0 else ("first", "twice")
    witness = reference["carries"][stage]
    row = dict(seed=seed, case=case, carry=stage+1, draw=draw, witness=witness,
               program_sha256=sha256(reference["initial_program"].encode()).hexdigest())
    started = False
    for arm, choice in zip(names, ("continue", "replan")):
        stem = f"{case}-{seed}-{arm}" + (f"-draw-{draw}" if draw else "")
        path = root / (stem + ".json")
        started |= (root/(stem + "-tape.json")).exists()
        if not path.exists():
            continue
        episode = read(path)
        assert all(episode[k] == reference[k] for k in ("initial_id", "initial_program", "start", "phase_event"))
        assert episode["carries"][stage] == witness, (stem, "fork mismatch")
        row[choice] = measured(episode, stage, choice)
    if "continue" in row and "replan" in row:
        left, right = row["continue"], row["replan"]
        row["delta_success"] = int(right["success"]) - int(left["success"])
        row["delta_seconds"] = right["remaining_s"] - left["remaining_s"]
        row["delta_utility"] = row["delta_success"] - .1 * row["delta_seconds"] / 138.29
        row["status"] = "complete"
    else:
        row["status"] = "partial" if started or "continue" in row or "replan" in row else "unseen"
    return row


def gate(pairs):
    # Each fork gets equal weight within a program/condition, independently of draw count.
    by_fork = defaultdict(list)
    for row in pairs:
        if row["carry"] == 1 and row["status"] == "complete":
            key = row["witness"]["symbol"], row["program_sha256"], row["case"], row["seed"]
            by_fork[key].append(row["delta_utility"])
    conditions = defaultdict(list)
    for (symbol, program, case, _), values in by_fork.items():
        conditions[symbol, program, case].append(mean(values))
    per_program = defaultdict(list)
    for (symbol, program, _), values in conditions.items():
        per_program[symbol, program].append(mean(values))
    groups = {cue:{} for cue in CUES}
    for (symbol, program), values in per_program.items():
        groups[CUES[symbol]][program] = mean(values)
    candidate, control = groups["projected miss"], groups["aligned"]
    enough = len(candidate) >= 3 and len(control) >= 2
    positive = sum(v > 0 for v in candidate.values())
    negative_controls = sum(v < 0 for v in control.values())
    effect = mean(candidate.values()) if candidate else None
    passed = enough and effect > 0 and positive > len(candidate) / 2 and negative_controls >= 2
    return dict(status="insufficient coverage" if not enough else ("pass" if passed else "did not pass"),
                candidate_mean=effect, positive_candidates=positive, negative_controls=negative_controls,
                per_program=groups)


def summarize(root, batch):
    config = read(root / f"{batch}-manifest.json")
    seeds = config["seeds"]
    ledger = []
    for path in sorted((root / "generations").glob("*.json")):
        entry = read(path)
        key = entry["key"]
        if not any(key.startswith((f"initial-{s}-", f"ordinary-{s}-", f"shifted-{s}-"))
                   or key == f"initial-{s}" for s in seeds):
            continue
        ledger.append(entry)
    cases, pairs, repeated = [], [], set()
    for seed in seeds:
        for case in ("ordinary", "shifted"):
            base = f"{case}-{seed}"
            row = dict(seed=seed, case=case, status="unseen")
            cases.append(row)
            path = root / f"{base}-native.json"
            if not path.exists():
                if (root / f"{base}-native-tape.json").exists() or any(
                        entry["key"].startswith(base + "-") or
                        (case == "ordinary" and entry["key"] == f"initial-{seed}") for entry in ledger):
                    row["status"] = "started"
                continue
            native = read(path)
            event = native["phase_event"]
            actual = event.get("actual_xy")
            row.update(status="native only", event=event["status"], shift_cm=100*hypot(*actual) if actual is not None else None,
                       requested_cm=100*hypot(*event["requested_xy"]) if actual is not None else None,
                       close_step=event.get("before", {}).get("step"), native_success=native["success"],
                       native_total_s=native["total_s"], native_audit_s=native["audit_snapshot_s"])
            control_path = root / f"{base}-continue.json"
            if not control_path.exists():
                continue
            control = read(control_path)
            assert all(control[k] == native[k] for k in ("phase_event","start","initial_id","initial_program","turns","final_state","success"))
            carries = control["carries"]
            row.update(status="control complete", reached_carry=bool(carries))
            if not carries:
                continue
            first = carries[0]
            row.update(first_step=first["step"], first_symbol=first["symbol"],
                       last_green_before_close=next((x for x in reversed(control["green_readings"]["before"]) if x["valid"]),None),
                       first_green_after_close=next((x for x in control["green_readings"]["after"] if x["valid"]),None))
            reading = row["first_green_after_close"]
            row["measured_green_after_close_before_carry"] = reading is not None and reading["index"] < first["counts"]["perception"]
            row["remeasured_green"] = row["measured_green_after_close_before_carry"] and row["last_green_before_close"] is not None
            pairs.append(pair(root, case, seed, 0, 0, control))
            first_path = root / f"{base}-first.json"
            if first_path.exists():
                branch = read(first_path)
                row["second_after_replan"] = len(branch["carries"]) > 1
                if row["second_after_replan"]:
                    pairs.append(pair(root, case, seed, 1, 0, branch))
            symbol = first["symbol"]
            if symbol in (0, 1) and symbol not in repeated:
                repeated.add(symbol)
                pairs.append(pair(root, case, seed, 0, 1, control))
    return dict(batch=batch, config=config, cases=cases, pairs=pairs, gate=gate(pairs),
                costs=dict(reservations=len(ledger), responses=sum("reply" in x for x in ledger),
                           response_seconds=sum(x["seconds"] for x in ledger if "reply" in x)),
                case_counts=dict(Counter(r["status"] for r in cases)), pair_counts=dict(Counter(p["status"] for p in pairs)))


def format_report(study):
    cases, pairs, screen, cost = (study[k] for k in ("cases","pairs","gate","costs"))
    def fmt(x):
        return "—" if x is None else f"{x:.1f}"
    def side(row, choice):
        if choice not in row:
            return "—"
        r = row[choice]
        return f"{'stacked' if r['success'] else 'failed'}, {r['remaining_s']:.1f}"
    native = [r for r in cases if "event" in r]
    controls = [r for r in cases if r["status"] == "control complete"]
    carried = [r for r in controls if r["reached_carry"]]
    lines = [f"# Close-triggered shift · {study['batch']} training batch", "",
             f"**First-carry screen: {screen['status']}.** The mean candidate ΔU across distinct programs was "
             + (f"{screen['candidate_mean']:+.3f}." if screen["candidate_mean"] is not None else "unavailable."),
             "", f"The batch reserved {cost['reservations']} fresh planner calls. {cost['responses']} returned an archived response in {cost['response_seconds']:.1f} cumulative service seconds. Full episode times include audit snapshots, initial planning and all feedback. Service latency is charged at its original value on replay.",
             "", f"Native endpoints are available for {len(native)}/{len(cases)} scheduled layout-conditions. "
             f"{sum(r['event'] != 'no_returned_close' for r in native)}/{len(native)} completed native episodes reached a returned close. "
             f"{len(carried)}/{len(controls)} completed monitored controls reached a first eligible carry, "
             f"{sum(r['first_symbol'] != 2 for r in carried)}/{len(carried)} of those saw both cubes and "
             f"{sum(r['measured_green_after_close_before_carry'] for r in carried)}/{len(carried)} obtained a valid green pose after close before that carry. "
             f"Of those post-close readings, {sum(r['remeasured_green'] for r in carried)} updated a valid pre-close measurement. "
             f"{sum((r['shift_cm'] or 0) >= 3.5 for r in native if r['case']=='shifted')}/{sum(r['case']=='shifted' for r in native)} completed shifted native episodes moved the target by at least 3.5 cm.",
             "", "| Layout | Condition | Collection | Native endpoint and full s | Audit s | Close / first transport step | Shift cm | Green read between close and transport |",
             "|---:|---|---|---|---:|---|---:|---|"]
    for r in cases:
        endpoint = ("stacked" if r["native_success"] else "failed") + f", {r['native_total_s']:.1f}" if "event" in r else "—"
        value = r.get("measured_green_after_close_before_carry")
        lines.append(f"| {r['seed']} | {r['case']} | {r['status']} | {endpoint} | {fmt(r.get('native_audit_s'))} | "
                     f"{r.get('close_step') if r.get('close_step') is not None else '—'} / {r.get('first_step','—')} | {fmt(r.get('shift_cm'))} | "
                     f"{'—' if value is None else ('yes' if value else 'no')} |")
    counts = study["pair_counts"]
    lines += ["", f"Among the identifiable planned pairs, {counts.get('complete',0)} are complete, {counts.get('partial',0)} partial and {counts.get('unseen',0)} unseen. Later forks require an observed second carry on the first-Replan branch. Missing controls leave eligibility unknown.",
              "", "| Layout | Condition | Carry | Draw | Decision¹ | Cue | Continue endpoint, remaining s | Replan endpoint, remaining s | ΔU |", "|---:|---|---:|---:|---:|---|---|---|---:|"]
    for p in pairs:
        w = p["witness"]
        du = f"{p['delta_utility']:+.3f}" if p["status"] == "complete" else p["status"]
        lines.append(f"| {p['seed']} | {p['case']} | {p['carry']} | {p['draw']+1} | {w['index']+1} | {CUES[w['symbol']]} | "
                     f"{side(p,'continue')} | {side(p,'replan')} | {du} |")
    groups = screen["per_program"]
    lines += ["", "¹ One-based pre-motion decision number. Each complete pair shares the decision index, resolved pending command, physical state, image and observed cue. The JSON archive retains these witnesses, full times and automatic and early call counts for both branches.",
              "", f"The candidate class favored Replan on {screen['positive_candidates']}/{len(groups['projected miss'])} distinct programs. The aligned controls favored Continue on {screen['negative_controls']}/{len(groups['aligned'])} distinct programs. Occluded and second-carry decisions appear above as separate observations. ΔU is Replan minus Continue in terminal success minus 0.1 times the remaining-time difference divided by 138.29. The screen averages draws within forks, then conditions within each distinct native program, then programs equally.",
              "", "| Initial program (layouts) | Aligned ΔU | Projected miss ΔU | Occluded ΔU |", "|---|---:|---:|---:|"]
    programs = sorted({p["program_sha256"] for p in pairs})
    for program in programs:
        seeds = sorted({str(p["seed"]) for p in pairs if p["program_sha256"] == program})
        values = [f"{groups[cue][program]:+.3f}" if program in groups[cue] else "—" for cue in CUES]
        lines.append(f"| `{program[:12]}` ({', '.join(seeds)}) | " + " | ".join(values) + " |")
    repeated = [p for p in pairs if p["draw"] > 0]
    lines += ["", f"Independent repeat pairs completed for {sum(p['status']=='complete' for p in repeated)}/{len(repeated)} "
              "identified first candidate/control forks. Unfinished and unseen pairs contribute no outcome estimate. "
              "These are conditional training-fork comparisons on the close-triggered task. Learned-policy improvement requires independent replication and held-out full episodes.",
              "", f"[Preregistered sampling and criterion](../sequential_results/TASK_VARIANT.md) · [Raw summary]({study['batch']}-summary.json)"]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", choices=("discovery","replication"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    study = summarize(args.root, args.batch)
    (args.root / f"{args.batch}-summary.json").write_text(json.dumps(study, indent=2)+"\n")
    (args.root / f"{args.batch}-RESULTS.md").write_text(format_report(study))
    print(study["gate"]["status"], study["case_counts"], study["pair_counts"], study["costs"])


if __name__ == "__main__":
    main()
