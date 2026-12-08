"""Write the frozen study report and a held-out success/time plot from completed runs."""

import argparse
import json

from .transport_evaluation import SPLITS
from .transport_learning import METHODS, ROOT
from .transport_summary import evaluation, pairwise, read, training

LABELS = {"native":"Native CaP-X", "continue":"Monitored Continue","rule":"Camera rule",
          "fitted_q":"Fitted Q-learning","qmdp":"QMDP","fib":"FIB"}


def interval(metric, decimals=3):
    mean = metric["mean"]
    if metric["interval"] is None:
        return f"{mean:+.{decimals}f} [interval unavailable]"
    lo, hi = metric["interval"]
    return f"{mean:+.{decimals}f} [{lo:+.{decimals}f}, {hi:+.{decimals}f}]"


def paired_tables(comparisons):
    lines = ["", "## Paired decisions and outcomes", "",
             "Each effect subtracts the second policy from the first. Endpoint counts give the number of cases rescued, lost and tied. A matching path has the same pre-motion choices, native response tape and final physics state. Wall times can differ on matching paths. Success differences are fractions of episodes.", "",
             "| Policies | Rescued / lost / tied | Matching paths / cases | Δ success [95%] | Δ seconds [95%] | Δ utility [95%] |",
             "|---|---:|---:|---:|---:|---:|"]
    for pair in comparisons:
        rows, effects = pair["episodes"], pair["effects"]
        counts = [sum(r["delta_success"] == outcome for r in rows) for outcome in (1, -1, 0)]
        matches = sum(r["first_difference"] is None for r in rows)
        lines.append(f"| {LABELS[pair['left']]} vs {LABELS[pair['right']]} | "
                     f"{counts[0]} / {counts[1]} / {counts[2]} | {matches}/{len(rows)} | "
                     f"{interval(effects['success'])} | {interval(effects['seconds'], 1)} | {interval(effects['utility'])} |")
    lines += ["", "### First differing choices", "",
              "Decision numbers count pending motion and gripper calls from the start of the episode. The native action at each is Continue. Each linked trace records the public observation at that decision.", "",
              "| Layout | Condition | First policy vs second policy | Decision and pending tool | Choices | Camera observation |",
              "|---:|---|---|---|---|---|"]
    different = 0
    names = {0: "projected miss <3.5 cm", 1: "projected miss ≥3.5 cm", 2: "occluded",
             None: "outside learned carry criteria"}
    for pair in comparisons:
        for row in pair["episodes"]:
            event = row["first_difference"]
            if event is None:
                continue
            different += 1
            filename = f"{row['case']}-{row['seed']}-{pair['left']}.json"
            lines.append(f"| {row['seed']} | {row['case'].replace('stale','shifted')} | "
                         f"{LABELS[pair['left']]} vs {LABELS[pair['right']]} | [{event['decision']} · {event['tool']}]({filename}) | "
                         f"{event['left']} / {event['right']} | {names[event['symbol']]} |")
    if different == 0:
        lines[-2:] = ["Every compared policy used the same sequence of choices on every held-out case."]
    lines += ["", "### Sensitivity to planner time and shift frequency", "",
              "These are utility differences against native for the policies deployed at λ = 0.1. The columns vary the time penalty on their recorded outcomes. The two mixtures change the weight of the shifted condition within each layout. Each cell gives the mean paired difference and its layout-bootstrap interval.", "",
              "| Policy | Shifted share | λ = 0 | λ = 0.1 | λ = 0.5 |", "|---|---:|---:|---:|---:|"]
    for pair in comparisons:
        if pair["right"] != "native":
            continue
        for share in (.2, .5):
            estimates = [interval(v) for v in pair["sensitivity"] if v["shifted_fraction"] == share]
            lines.append(f"| {LABELS[pair['left']]} | {share:.0%} | " + " | ".join(estimates) + " |")
    return lines


def time_components(seeds):
    if not seeds:
        return []
    lines = ["", "## Where the episode time went", "",
             "Every row uses the same completed layouts and both conditions. Planner time sums the original latency of the initial generation and every early and automatic feedback call. The rest includes perception, robot motion, supervision, interpreter startup and host I/O.", "",
             "| Policy | Mean planner s | Mean remaining wall s | Largest remaining wall s (case) |",
             "|---|---:|---:|---|"]
    for arm, label in LABELS.items():
        rows = []
        for seed in seeds:
            for case in ("ordinary", "stale"):
                episode = read(ROOT / f"{case}-{seed}-{arm}.json")
                planner = sum(turn["seconds"] for turn in episode["turns"])
                rows.append((planner, episode["total_s"]-planner, f"{case.replace('stale','shifted')} {seed}"))
        largest = max(rows, key=lambda x:x[1])
        lines.append(f"| {label} | {sum(r[0] for r in rows)/len(rows):.1f} | {sum(r[1] for r in rows)/len(rows):.1f} | {largest[1]:.1f} ({largest[2]}) |")
    lines += ["", "On ordinary layout 200 a supervised worker was observed waiting for NumPy bytecode on the network mount. The full wall-time scores include these delays."]
    return lines


def partial_report():
    selection = read(ROOT / "validation_selection.json")
    seeds = SPLITS["test"]
    arms = tuple(LABELS)
    expected_cases = 2 * len(seeds)
    cases, complete_layouts = [], []
    for seed in seeds:
        complete = True
        for case in ("ordinary", "stale"):
            finished = [arm for arm in arms if (ROOT / f"{case}-{seed}-{arm}.json").is_file()]
            missing = [arm for arm in arms if arm not in finished]
            started = [arm for arm in missing if (ROOT / f"{case}-{seed}-{arm}-tape.json").is_file()]
            cases.append(dict(seed=seed, case=case, finished=finished, missing=missing, tape_only=started))
            complete = complete and not missing
        if complete:
            complete_layouts.append(seed)
    if len(complete_layouts) == len(seeds):
        raise ValueError("All test layouts are complete. Run transport_report without --partial.")

    eligible = 2 * len(complete_layouts)
    coverage = {}
    for arm in arms:
        finished = sum(arm in r["finished"] for r in cases)
        coverage[arm] = dict(planned=expected_cases, finished=finished, missing=expected_cases-finished,
                             included=eligible, finished_outside_included_layouts=finished-eligible)
    primary = selection["primary_method"]
    baseline = selection["baseline"]
    estimates = evaluation("test", complete_layouts) if complete_layouts else {}
    comparisons = pairwise("test", complete_layouts) if complete_layouts else []
    result = dict(complete=False, planned_layouts=list(seeds), planned_episodes_per_policy=expected_cases,
                  complete_layouts=complete_layouts, included_episodes_per_policy=eligible,
                  primary_method=primary, baseline=baseline, frozen_model_sha256=selection["model_sha256"],
                  coverage=coverage, cases=cases, conditional_estimates=estimates, conditional_comparisons=comparisons)
    lines = ["# Incomplete held-out test", "",
             f"Both conditions and every policy finished on **{len(complete_layouts)}/{len(seeds)}** scheduled layouts. "
             f"Validation selected {LABELS[primary]} as the primary method and {LABELS[baseline]} as the baseline. "
             "The estimates below apply only to layouts that finished in full. An episode requiring extra planning can consume more of the call allowance, so completed layouts may have a different difficulty distribution from the scheduled test.",
             "", "| Policy | Finished / planned episodes | Missing | Included in estimates | Finished outside included layouts |",
             "|---|---:|---:|---:|---:|"]
    for arm, count in coverage.items():
        lines.append(f"| {LABELS[arm]} | {count['finished']}/{expected_cases} | {count['missing']} | "
                     f"{eligible} | {count['finished_outside_included_layouts']} |")
    lines += ["", "## Conditional estimates", ""]
    if complete_layouts:
        lines += [f"The comparison covers both conditions on layout{'s' if len(complete_layouts)>1 else ''} "
                  + ", ".join(map(str, complete_layouts)) + ". Each layout has equal weight. "
                  "Physical success is scored at termination. Mean time includes failures, initial inference and all feedback. "
                  "Utility is endpoint success minus 0.1 times full seconds divided by 138.29.",
                  "", "| Policy | Stacked / included episodes | Mean seconds | Δ utility vs selected baseline |",
                  "|---|---:|---:|---:|"]
        for arm, values in estimates["ordinary+stale"].items():
            lines.append(f"| {LABELS[arm]} | {round(eligible*values['success']['mean'])}/{eligible} | "
                         f"{values['total_seconds']['mean']:.1f} | {interval(values['delta_utility'])} |")
        against_native = next(p for p in comparisons if p["left"] == primary and p["right"] == "native")
        lines += ["", f"Against native CaP-X on these same layouts, the selected method's paired Δ utility was "
                  f"{interval(against_native['effects']['utility'])}. "
                  + ("The 95% percentile intervals resample complete layouts 10,000 times (seed 238)."
                     if len(complete_layouts) > 1 else "One independent layout is insufficient for a layout-level interval.")]
    else:
        lines += ["No layout has both conditions and every arm complete. The primary test estimates are unavailable."]
    lines += ["", "## Coverage by layout and condition", "",
              "The table counts only archived final episodes as finished. A tape without an endpoint is listed under missing. "
              "Partial layouts contribute to the coverage counts alone.", "",
              "| Layout | Condition | Included | Finished arms | Missing arms |", "|---:|---|---|---|---|"]
    for record in cases:
        finished = ", ".join(LABELS[a] for a in record["finished"]) or "—"
        missing = ", ".join(LABELS[a] for a in record["missing"]) or "—"
        lines.append(f"| {record['seed']} | {record['case'].replace('stale','shifted')} | "
                     f"{'yes' if record['seed'] in complete_layouts else 'no'} | "
                     f"{finished} | {missing} |")
    lines += ["", "Reproduce from the archived test directory with the following command.", "",
              "```bash", "python -m experiments.supervisor.transport_report --partial", "```", "",
              "[Study protocol](PROTOCOL.md) · [Frozen primary selection](validation_selection.json) · [Coverage and conditional pairwise estimates](test-summary.json)"]
    lines.extend(time_components(complete_layouts))
    (ROOT / "RESULTS.md").write_text("\n".join(lines)+"\n")
    (ROOT / "test-summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(f"Incomplete test: {len(complete_layouts)}/{len(seeds)} fully paired layouts")


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selection = read(ROOT / "validation_selection.json")
    results = evaluation("test")
    (ROOT / "test-summary.json").write_text(json.dumps(results,indent=2)+"\n")
    comparisons = pairwise("test")
    (ROOT / "test-comparisons.json").write_text(json.dumps(comparisons, indent=2)+"\n")
    rows = training()
    checks = read(ROOT / "training_predictions.json")
    lines = ["# Learning when to interrupt a CaP-X transport", "",
             "The main comparison uses native red-on-green programs under ordinary and fixed-time shifted-target conditions. The supervisor can interrupt a pending lateral transport after a gripper close. All later block exits and errors receive native feedback. A trained policy can choose again at subsequent transports.", "",
             "## Training branches","",
             "| Layout | Condition | Carry | Camera observation | Continue endpoint and remaining s | Replan endpoint and remaining s |",
             "|---|---|---:|---|---|---|"]
    primary = selection["primary_method"]
    metric = results["ordinary+stale"]
    primary_effect = next(p["effects"]["seconds"] for p in comparisons if p["left"] == primary and p["right"] == "native")
    n_test = 2 * len(SPLITS["test"])
    summary = [f"Validation selected **{LABELS[primary]}**. Across {n_test} held-out episodes, it stacked in {round(n_test*metric[primary]['success']['mean'])}/{n_test} at {metric[primary]['total_seconds']['mean']:.1f} full seconds on average. Native CaP-X stacked in {round(n_test*metric['native']['success']['mean'])}/{n_test} at {metric['native']['total_seconds']['mean']:.1f} seconds. The paired time difference was {interval(primary_effect,1)} seconds. Fitted Q-learning had the best mean utility of the learned policies. All three pairwise learned-method utility intervals include zero. All policies succeeded on the same eight cases. With six independent test layouts and no discordant endpoints, the empirical success bootstrap has zero width. The data still allow success differences on new layouts or new planner draws.", "",
               "The fixed camera rule interrupted one held-out episode. On shifted layout 205 the camera measured 5.9 cm of target movement. The proposed carry would place red 2.5 cm from the old green position and 8.3 cm from the new one. Both branches eventually stacked and the early call saved 59.7 full seconds. The rule's 3.9-second average saving has a layout-bootstrap interval compatible with a small loss. Validation also contains a third-carry recovery on shifted layout 101. Its absence from test rescues illustrates why an individual successful intervention and supervisor performance need separate estimates. [Shifted 205 native](stale-205-native.json) · [Shifted 205 rule](stale-205-rule.json) · [Shifted 101 fitted Q](stale-101-fitted_q.json)", ""]
    summary.extend(["## Supervisor and objective", "", 'The supervisor observes the pending tool call, gripper pose and camera estimates. After a successful return from the close command, the first lateral carry of at least 4 cm is eligible. A close can return even if the grasp missed. The observation records whether a rigid carry would put red within 3.5 cm of green, outside that tolerance, or whether a cube is occluded. The action history and first-versus-later carry distinguish different stages of the episode. Ground-truth cube poses, shift labels and future feedback are evaluator-only.\n\nThe reward gives one point for a final physical stack and charges 0.1 points per 138.29 seconds, including inference and failures. Both actions were sampled at the first qualifying transport in training, with additional forks when a Replan path reached a second transport. A two-mode hidden Markov model provided a common filtered belief for all methods. Fitted Q-learning estimated action values from the observed transitions using eight ridge-regularized Bellman updates. QMDP used the fitted transition model and assumed the next mode would be observed. FIB backed up values through the fitted observation model. All three defaulted to Continue when either action lacked support from two independent training layouts for the current phase and observation. [Formulation and related work](../../../IMPLEMENTATION_PLAN.md#prior-work-and-the-project-contribution) · [Learning implementation](../transport_learning.py)', ""])
    lines[2:2] = summary
    for row in rows:
        label = "ordinary" if row["case"]=="ordinary" else "shifted"
        if not row["eligible"] or "replan" not in row:
            reason = "no eligible carry" if not row["eligible"] else "branch unavailable"
            lines.append(f"| {row['seed']} | {label} | {row['stage']+1} | {reason} | — | — |")
            continue
        def cell(a):
            r=row[a]
            return f"{'stacked' if r['success'] else 'failed'}, {r['remaining_s']:.1f}"
        symbol=("projected miss <3.5 cm","projected miss ≥3.5 cm","occluded")[row["symbol"]]
        lines.append(f"| {row['seed']} | {label} | {row['stage']+1} | {symbol} | {cell('continue')} | {cell('replan')} |")
    lines.extend(["","The hidden-state model uses two execution modes and three public observation symbols. The table below reports leave-one-training-layout-out negative log likelihood for the next observed symbol or terminal outcome. Smaller values indicate better predictive performance.","",
        "| Training layout held out | Transitions | Hidden-state model | Phase/action baseline |","|---|---:|---:|---:|"])
    lines += [f"| {c['seed']} | {c['n']} | {c['hidden_nll']:.3f} | {c['phase_action_nll']:.3f} |" for c in checks]
    lines += ["","## Validation and held-out test","",
              f"Validation selected **{LABELS[selection['primary_method']]}** at λ = 0.1. The selected baseline was **{LABELS[selection['baseline']]}**. The test contains {len(SPLITS['test'])} independent layouts, each under both conditions. Utility is physical endpoint success minus 0.1 times full wall seconds divided by 138.29. The uncertainty intervals resample paired layouts (10,000 draws, seed 238).",
              "", "| Policy | Mean validation utility |", "|---|---:|"]
    lines += [f"| {LABELS[arm]} | {selection['means'][arm]:.3f} |" for arm in LABELS]
    lines += ["","| Policy | Test condition | Stacked | Mean seconds | Early / automatic calls per episode | Δ utility vs selected baseline [95% interval] |","|---|---|---:|---:|---:|---:|"]
    for group,arms in results.items():
        n=len(SPLITS["test"])*len(group.split("+"))
        for arm,r in arms.items():
            du=r["delta_utility"]
            lo,hi=du["interval"]
            lines.append(f"| {LABELS[arm]} | {group.replace('stale','shifted')} | {round(n*r['success']['mean'])}/{n} | {r['total_seconds']['mean']:.1f} | {r['early_calls']['mean']:.2f} / {r['automatic_calls']['mean']:.2f} | {du['mean']:+.3f} [{lo:+.3f}, {hi:+.3f}] |")
    fig,ax=plt.subplots(figsize=(7,4.7),layout="constrained")
    for marker,(arm,r) in zip(("o","s","^","D","x","+"),results["ordinary+stale"].items()):
        x,y=r["total_seconds"]["mean"],r["success"]["mean"]
        ax.scatter(x,100*y,marker=marker,s=72,label=LABELS[arm],alpha=.85)
    ax.set_xlabel("Mean full episode time (seconds, including failures)")
    ax.set_ylabel("Physical endpoint success (%)")
    ax.set_ylim(-4,104)
    ax.grid(alpha=.22)
    ax.legend(loc="best",fontsize=9)
    fig.savefig(ROOT/"held-out-tradeoff.png",dpi=180)
    plt.close(fig)
    lines += ["","![Held-out policy success and time](held-out-tradeoff.png)","",
              "All decisions used public camera and gripper history. Both conditions and all policy arms used the same saved native initial program per layout. Prefix replays charge the original service latency. Success and task completion are scored at the native endpoint, including final feedback. Small samples and stochastic planner responses limit precision. The previous repeat on layout 34 reversed the original rescue. Both outcomes are retained in the [replication record](../paired_transport_results/RESULTS.md#independent-planner-draw-on-both-actions).",
              ""]
    lines.extend(paired_tables(comparisons))
    lines += ["", "## Reproducing the analysis", "",
              "Use the project and pinned CaP-X checkout on PYTHONPATH with the simulator environment. These commands read the archived responses and episodes. The audit checks the generated Python, provider response IDs, request digests and episode accounting.", "",
              "```bash", "python -m experiments.supervisor.transport_audit", "python -m experiments.supervisor.transport_report", "```", "",
              f"The validation selection records the frozen model SHA-256 as `{selection['model_sha256']}`. The generation bank for training and held-out evaluation contains {len(list((ROOT/'generations').glob('*.json')))} reservations. The paired replication has a separate bank. The protocol records training allocation, stage ceilings and seed order.", "",
              "[Study protocol](PROTOCOL.md) · [Simulator setup](../../../CAPX_GUIDE.md) · [Frozen selection](validation_selection.json) · [Model parameters](policies.json) · [Condition-level test intervals](test-summary.json) · [All paired cases and intervals](test-comparisons.json) · [Generation bank](generations/)"]
    lines.extend(["", "Ordinary and shifted trials share the same starting layout and initial program. The native grasp sampler can return different poses on a new draw even before the scheduled shift. Each policy comparison within a condition shares its reference prefix through the first different action. Between-condition differences include sampler variability.",
                  "", "[Matched simulator videos from the exploratory pilot](MEDIA.md) · [Training sources and screen](training_freeze.json) · [Study provenance](study-provenance.json)"])
    lines.extend(time_components(SPLITS["test"]))
    (ROOT/"RESULTS.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Report incomplete test coverage and complete-layout estimates")
    if parser.parse_args().partial:
        partial_report()
    else:
        main()
