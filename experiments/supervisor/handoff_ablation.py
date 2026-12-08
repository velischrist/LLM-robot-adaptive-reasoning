"""Exact-action comparison of the frozen solvers with the shared recovery instructions."""
import argparse
from hashlib import sha256
from pathlib import Path
from statistics import mean
from unittest.mock import patch

import numpy as np

from . import binary_comparison as batch
from . import final_qmdp as study
from .four_fields import FourFieldPolicy
from .pilot import save

OUT = Path(__file__).with_name("handoff_ablation_results")
HANDOFF = OUT.with_name("carry_handoff_results")
SELECTION = OUT.with_name("four_field_results") / "freeze.json"
TEST_SEEDS = range(800, 806)
METHODS = ("qmdp", "fib", "fitted_q")
LIMIT_802 = 6


def policy(method):
    objective, weight, pooled, margin, cap = study.read(SELECTION)["selection"]["four/" + method]["config"]
    model = study.read(study.ROOT / "freeze.json")["model"]
    assert objective == "additive" and weight == model["penalty"] and not pooled
    return FourFieldPolicy(model, method, margin=margin, max_replans=cap)


def first_difference(choose, row):
    for i, decision in enumerate(row["decisions"]):
        if choose(decision["observation"]) != decision["choice"]:
            return i
    return None


class FittedArm(study.Arm):
    carry_handoff = True
    explain_interruption = True

    def finish(self, row, trace, tape, credit):
        super().finish(row, trace, tape, credit)
        row["early_planner_prompt"] = "carry_handoff"


def collect_802():
    arm = FittedArm("ordinary", 802, "fitted_q", "refit")
    arm.output = OUT
    arm.public_policy = policy("fitted_q")
    assert first_difference(policy("fitted_q"), arm.source) == 27
    transport = batch.transport

    def capped(key, url, **kwargs):
        if kwargs["directory"] == study.ROOT:
            return transport(key, url, **dict(kwargs, allow_submit=False, limit=0))
        assert kwargs["directory"] == OUT and key.startswith("ordinary-802-fitted_q-turn-")
        return transport(key, url, **dict(kwargs, limit=LIMIT_802))

    with patch.object(batch, "transport", capped):
        batch.episode("ordinary", 802, "fitted_q", LIMIT_802, fork=arm, archive=study.ROOT)


def evaluate(*, remeasured=False):
    records = []
    missing = []
    for seed in TEST_SEEDS:
        for case in ("ordinary", "stale"):
            native = study.read(study.completed(case, seed, "native"))
            prefix = f"{case}-{seed}"
            refit_path = study.completed(case, seed, "refit")
            refit = study.read(refit_path)
            assert first_difference(policy("qmdp"), refit) is None
            # Keep the actual monitored QMDP run where it continued. Where it
            # interrupted, the original generic recovery has different semantics.
            candidates = ([HANDOFF / f"{prefix}-handoff.json"]
                          if any(t["stage"] == "supervisor" for t in refit["turns"])
                          else [OUT / "remeasured" / f"{prefix}-remeasured.json" if remeasured else refit_path])
            branch = OUT / f"{prefix}-fitted_q.json"
            if branch.exists():
                candidates.append(branch)
            for method in METHODS:
                for path in candidates:
                    row = study.read(path)
                    for key in ("initial_id", "initial_program", "start"):
                        assert row[key] == native[key]
                    if first_difference(policy(method), row) is not None:
                        continue
                    calls = [i for i, d in enumerate(row["decisions"]) if d["choice"] == "replan"]
                    assert len(calls) == sum(t["stage"] == "supervisor" for t in row["turns"])
                    records.append(dict(seed=seed, case=case, method=method, source=str(path.relative_to(OUT.parent)),
                                        success=row["success"], seconds=row["total_s"], early_indices=calls,
                                        native_success=native["success"], native_seconds=native["total_s"]))
                    break
                else:
                    missing.append(dict(seed=seed, case=case, method=method))
    summary = {}
    for method in METHODS:
        rows = [r for r in records if r["method"] == method]
        summary[method] = dict(matched=len(rows), successes=sum(r["success"] for r in rows),
                               mean_seconds=mean(r["seconds"] for r in rows),
                               native_successes=sum(r["native_success"] for r in rows),
                               native_mean_seconds=mean(r["native_seconds"] for r in rows),
                               early_calls=sum(len(r["early_indices"]) for r in rows))
        if len(rows) == 12:
            delta = [mean(r["seconds"] - r["native_seconds"] for r in rows if r["seed"] == seed)
                     for seed in TEST_SEEDS]
            sample = np.random.default_rng(238).choice(delta, size=(10000, len(delta)), replace=True)
            summary[method]["paired_time_delta_layout_bootstrap_95_s"] = np.percentile(sample.mean(1), [2.5, 97.5]).tolist()
    filename = "remeasured-analysis.json" if remeasured else "analysis.json"
    save(OUT / filename, dict(training_freeze_sha256=sha256((study.ROOT/"freeze.json").read_bytes()).hexdigest(),
                                     rows=records, missing=missing, summary=summary))
    print(summary, missing)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect-802", action="store_true", help="Allow up to six new submissions for ordinary 802")
    parser.add_argument("--remeasured", action="store_true", help="Use the nine re-executed QMDP paths")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.collect_802:
        collect_802()
    evaluate(remeasured=args.remeasured)
