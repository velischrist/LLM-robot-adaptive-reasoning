"""Recompute the matched full-episode comparison without simulator or network access."""

import json
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).with_name("matched_episode_results")


def summarize(*, allow_partial=False):
    rows = []
    for path in ROOT.glob("*.json"):
        row = json.loads(path.read_text())
        if isinstance(row, dict) and "decision_to_terminal_s" in row:
            rows.append(row)
    if len(rows) != 18 or (not allow_partial and not all(r["complete"] for r in rows)):
        raise ValueError(f"{sum(r['complete'] for r in rows)}/18 episodes complete")
    bank = [json.loads(p.read_text()) for p in (ROOT/"generations").glob("*.json")]
    by_id = {g["reply"]["id"]:g for g in bank if "reply" in g}
    used = []
    groups = []
    for case in ("release","grasp"):
        states = {r["state"] for r in rows if r["case"] == case}
        assert len(states) == 1
        for action in ("continue","quick_fix","replan"):
            group = sorted((r for r in rows if r["case"] == case and r["action"] == action),
                           key=lambda r:r["repeat"])
            assert [r["repeat"] for r in group] == [1,2,3]
            unresolved = [r for r in group if not r["complete"]]
            for r in unresolved:
                used.extend(t["response_id"] for t in r["turns"])
            group = [r for r in group if r["complete"]]
            automatic = []
            models = []
            feedback_times = []
            direct = 0
            for r in group:
                auto = [g for g in r["turns"] if g["automatic"]]
                direct += int(auto[0]["stack_before_call"] if auto else r["success"])
                chosen = [g["action"] for g in r["turns"] if not g["automatic"]]
                assert chosen == ([] if action=="continue" else [action])
                assert all(g["action"]=="replan" for g in auto)
                for g in r["turns"]:
                    reply = by_id[g["response_id"]]
                    assert reply["sha256"] == g["request"] and reply["seconds"] == g["http_s"]
                    used.append(g["response_id"])
                model_s = sum(g["http_s"] for g in r["turns"])
                assert model_s <= r["decision_to_terminal_s"]+.01
                automatic.append(len(auto))
                models.append(model_s)
                feedback_times.append(sum(g["http_s"] for g in auto))
            times = [r["decision_to_terminal_s"] for r in group]
            groups.append(dict(case=case, action=action, successes=sum(r["success"] for r in group),
                               n=len(group), mean_s=mean(times), median_s=median(times),
                               mean_full_episode_s=mean(r["decision_to_terminal_s"]+r["prefix_s"] for r in group),
                               mean_model_s=mean(models), mean_automatic_feedback_s=mean(feedback_times),
                               automatic_feedback_calls=sum(automatic),
                               stacked_at_first_block_exit=direct,
                               transient_only=sum(r["first_stack_s"] is not None and not r["success"] for r in group),
                               incomplete=[dict(repeat=r["repeat"],elapsed_s=r["decision_to_terminal_s"],
                                                steps=r["steps"]) for r in unresolved],
                               trials=[dict(repeat=r["repeat"],success=r["success"],seconds=t,automatic=a,
                                            status=r["status"]) for r,t,a in zip(group,times,automatic)]))
    assert len(used)==len(set(used)) and set(used)==set(by_id)
    return dict(submissions=len(bank), saved_replies=len(by_id), groups=groups)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-partial", action="store_true")
    summary = summarize(allow_partial=parser.parse_args().allow_partial)
    (ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    for g in summary["groups"]:
        print(g["case"],g["action"],g["successes"],round(g["mean_s"],1),g["automatic_feedback_calls"])
