"""Complete affordable paired evaluations, then replay native blocks for outcome labels."""
import fcntl

from .block_labels import collect
from .expanded_supervisor import ROOT, TEST, read
from .failure_report import main as failure_report
from .expanded_report import main as episode_report
from .opportunity_pilot import StudyBudget
from .run_expanded import cases, count, controller, output, run


def main():
    with (ROOT / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        models = {n: read(ROOT/name) for n,name in (("risk","risk-freeze.json"),("revised","freeze.json"),
                                                   ("calibrated_risk","calibrated-risk-freeze.json"))}
        for seed in TEST:
            for case in cases(seed):
                if not output(case,seed,"continue").exists():
                    continue
                names=("revised","risk","fitted_q","rule","calibrated_risk")
                for arm in names:
                    if output(case,seed,arm).exists():
                        continue
                    others=["continue",*(a for a in names if a!=arm and output(case,seed,a).exists())]
                    model=models.get(arm)
                    if count()>=300:
                        # At the cap, only dispatch complete known choices along a saved trajectory.
                        for other in others:
                            choose = controller(arm,model)
                            if all(choose(d["observation"])==d["choice"]
                                   for d in read(output(case,seed,other))["decisions"]):
                                break
                        else:
                            continue
                    try:
                        run(case,seed,arm,300,model,others)
                    except StudyBudget:
                        pass
        collect("test")
        episode_report()
        failure_report()


if __name__=="__main__":
    main()
