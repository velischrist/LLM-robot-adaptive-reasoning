"""Resume the fixed-seed transport experiment under the preregistered stage ceilings."""
import json
import subprocess
import sys
from collections import defaultdict
from statistics import mean
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).with_name("sequential_results")


def run(module, *args):
    command = [sys.executable, "-m", "experiments.supervisor." + module, *map(str, args)]
    subprocess.run(command, check=True)


def reservations():
    return sum(1 for _ in (ROOT / "generations").glob("*.json"))


def training_screen():
    from .transport_summary import training as paired_rows
    groups = defaultdict(lambda: defaultdict(list))
    for row in paired_rows():
        if "delta_utility" in row:
            program = json.loads((ROOT / f"{row['case']}-{row['seed']}-native.json").read_text())["initial_program"]
            program_id = sha256(program.encode()).hexdigest()
            groups[(row["stage"],row["symbol"])][program_id].append(row["delta_utility"])
    screen = []
    for (stage,symbol), programs in sorted(groups.items()):
        averages = {program:mean(deltas) for program,deltas in programs.items()}
        wins = sum(d > 0 for d in averages.values())
        screen.append(dict(carry=stage+1, symbol=symbol, programs=len(averages), replan_wins=wins,
                           equal_program_mean_delta_utility=mean(averages.values()),
                           by_program=averages))
    return screen


def fit_and_freeze():
    training = [40, 41, 42, 43]
    run("sequential_study", "--stage", "training", "--seeds", *training, "--limit", 90)
    for seed in (44, 45):
        started = any(ROOT.glob(f"*-{seed}-*")) or any((ROOT / "generations").glob(f"initial-{seed}-*"))
        if reservations() > 70 and not started:
            break
        training.append(seed)
        try:
            run("sequential_study", "--stage", "training", "--seeds", seed, "--limit", 90)
        except subprocess.CalledProcessError:
            if reservations() != 90:
                raise
            print(f"Training reservation ceiling reached on layout {seed}; retaining completed paths.", flush=True)
            break
    run("transport_learning", "--seeds", *training)
    sources = {}
    for seed in training:
        for path in sorted(ROOT.glob(f"*-{seed}-*.json")):
            if path.stem.rsplit("-", 1)[-1] in {"continue", "first", "twice"}:
                sources[path.name] = sha256(path.read_bytes()).hexdigest()
    manifest = dict(training_seeds=training, training_reservations=reservations(),
                    training_trajectory_sha256=sources, training_screen=training_screen(),
                    model_sha256=sha256((ROOT / "policies.json").read_bytes()).hexdigest())
    (ROOT / "training_freeze.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main():
    freeze = ROOT / "training_freeze.json"
    manifest = json.loads(freeze.read_text()) if freeze.exists() else fit_and_freeze()
    assert manifest["model_sha256"] == sha256((ROOT / "policies.json").read_bytes()).hexdigest()
    train_count = manifest["training_reservations"]
    assert train_count <= 90
    if not (ROOT / "validation_selection.json").exists():
        run("transport_evaluation", "validation", "--limit", train_count + 50)
    # A recorded host change can require re-timing a partially completed layout.
    # Keep every original endpoint and reuse its archived stochastic service tape.
    replay = ROOT / "runtime-replay.json"
    if replay.exists():
        spec = json.loads(replay.read_text())
        archive = ROOT / "original-host-timings"
        if not (archive / "archived.json").exists():
            import numpy
            if not str(Path(numpy.__file__).resolve()).startswith(spec["numpy_directory"] + "/"):
                raise RuntimeError("Run with the verified local NumPy mirror to retime the interrupted layout")
            archive.mkdir(exist_ok=True)
            for case in ("ordinary", "stale"):
                for arm in ("native", "continue", "rule", "fitted_q", "qmdp", "fib"):
                    path = ROOT / f"{case}-{spec['seed']}-{arm}.json"
                    original = archive / path.name
                    if path.exists() and not original.exists():
                        path.rename(original)
            files = sorted(p.name for p in archive.glob("*.json"))
            (archive / "archived.json").write_text(json.dumps(files)+"\n")
    run("transport_evaluation", "test", "--limit", train_count + 130)
    run("transport_audit", "--save")
    run("transport_report")


if __name__ == "__main__":
    main()
