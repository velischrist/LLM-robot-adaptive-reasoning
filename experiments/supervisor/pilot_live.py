"""Prepare checkpoint prompts, obtain independent Gemini samples, and run matched arms."""

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from itertools import product
import fcntl
import json
from pathlib import Path
import time

from .gemini import generate
from .pilot import CASES, TRAIN_SEEDS, CallLimit, digest, environment, run_arm, save


class Captured(Exception):
    pass


class Bank:
    """Reserve each HTTP submission once, including interrupted requests."""
    def __init__(self, directory, limit):
        self.directory = directory / "generations"
        self.directory.mkdir(exist_ok=True, parents=True)
        self.limit = limit

    def get(self, key, messages, effort, *, submit, raw=False):
        path = self.directory / f"{key}.json"
        signature = digest(messages)
        with (self.directory / "reservations.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if path.exists():
                item = json.loads(path.read_text())
                if item["prompt_hash"] != signature or item["effort"] != effort:
                    raise RuntimeError(f"Different prompt for {key}")
                if "program" not in item:
                    raise RuntimeError(f"Unresolved submission {key}")
                return item
            reservations = list(self.directory.glob("*.json"))
            is_extra = key.startswith("baseline-") or "-follow-" in key
            extras = sum(p.stem.startswith("baseline-") or "-follow-" in p.stem for p in reservations)
            if not submit or len(reservations) >= self.limit or (is_extra and extras >= 48):
                raise CallLimit(key)
            item = dict(prompt_hash=signature, effort=effort)
            save(path, item)
        response = generate(messages, effort, raw=raw)
        item.update(asdict(response))
        save(path, item)
        return item


def prepare(directory, scratch):
    scratch.mkdir(exist_ok=True, parents=True)
    for seed in TRAIN_SEEDS:
        for case in CASES:
            env = environment(case, seed, archived_prompt=True)
            try:
                def capture(effort, messages, _):
                    save(scratch / f"{case}-{seed}.json", messages)
                    raise Captured
                try:
                    run_arm(env, case, seed, "fast", directory, capture, live_protocol=True)
                except Captured:
                    print("captured", case, seed, flush=True)
            finally:
                env.low_level_env.robosuite_env.close()


def sample(bank, scratch, repeats):
    jobs = []
    for rep in range(repeats):
        for case_i, case in enumerate(CASES):
            for seed in TRAIN_SEEDS:
                key = f"{case}-{seed}"
                messages = json.loads((scratch / f"{key}.json").read_text())
                efforts = ("low", "high") if (rep+seed+case_i) % 2 else ("high", "low")
                for effort in efforts:
                    name = f"{key}-{rep}-{effort}"
                    jobs.append((name, messages, effort))
    def request(job):
        name, messages, effort = job
        result = bank.get(name, messages, effort, submit=True)
        print(name, result["seconds"], flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(request, jobs))


def run(directory, bank, repeats):
    for rep, case, seed in product(range(repeats), CASES, TRAIN_SEEDS):
        env = environment(case, seed, archived_prompt=True)
        try:
            path = directory / f"{case}-{seed}-live.json"
            rows = json.loads(path.read_text()) if path.exists() else []
            actions = ["continue", "fast", "deep"]
            order = (rep+seed) % 3
            for action in actions[order:] + actions[:order]:
                if any(r["repeat"] == rep and r["action"] == action for r in rows):
                    continue
                if action != "continue":
                    suffix = "low" if action == "fast" else "high"
                    source = bank.directory / f"{case}-{seed}-{rep}-{suffix}.json"
                    while not source.exists() or "program" not in json.loads(source.read_text()):
                        time.sleep(2)
                n = 0
                def response(effort, messages, _):
                    nonlocal n
                    key = f"{case}-{seed}-{rep}-{effort}"
                    if n or action == "continue":
                        key = f"{case}-{seed}-{rep}-{action}-follow-{n}"
                    n += 1
                    before = time.monotonic()
                    answer = bank.get(key, messages, effort, submit="-follow-" in key)
                    elapsed = time.monotonic()-before
                    check_program(answer["program"])
                    # Charge the measured model wait once for live and
                    # cached answers; ignore bank access overhead here.
                    return answer["program"], answer["seconds"] - elapsed, answer["response_id"]
                try:
                    row = run_arm(env, case, seed, action, directory, response, live_protocol=True)
                except CallLimit:
                    print("call limit", case, seed, rep, action, flush=True)
                    continue
                rows.append(dict(repeat=rep, **row))
                save(path, rows)
                print(case, seed, rep, action, row["status"], flush=True)
        finally:
            env.low_level_env.robosuite_env.close()


def check_program(code):
    """Accept numerical CaP-X programs for the simulator worker."""
    allowed = {"get_object_pose", "sample_grasp_pose", "open_gripper", "close_gripper",
               "goto_pose", "home_pose", "range", "len", "float", "int", "abs", "sum",
               "min", "max", "list", "tuple", "enumerate", "zip", "print", "isinstance",
               "ValueError", "RuntimeError", "Exception", "bool", "round"}
    methods = {"array", "asarray", "copy", "tolist", "append", "extend", "linalg", "norm",
               "sqrt", "clip", "zeros", "ones", "mean", "max", "min", "argmax", "abs",
               "shape", "pi", "sin", "cos", "cross", "dot", "concatenate", "array_equal",
               "allclose", "all", "any", "float64", "float32", "astype", "flatten", "reshape"}
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            allowed.add(node.name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(n.name != "numpy" for n in node.names):
            raise ValueError(f"Review imports before execution: {ast.unparse(node)}")
        if isinstance(node, (ast.ImportFrom, ast.ClassDef, ast.With, ast.AsyncFunctionDef)):
            raise ValueError(f"Review before execution: {ast.unparse(node)}")
        if isinstance(node, ast.Attribute) and node.attr not in methods:
            raise ValueError(f"Review attribute before execution: {node.attr}")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise ValueError("Unexpected internal name in generated code")
        if isinstance(node, ast.Call) and not (isinstance(node.func, ast.Attribute) or
                isinstance(node.func, ast.Name) and node.func.id in allowed):
            raise ValueError(f"Review call before execution: {ast.unparse(node.func)}")


def late_deep(directory, bank, repeats):
    """Run late missed-grasp answers to first exit without making further requests."""
    path = directory / "missed-deep-extended.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    for seed in TRAIN_SEEDS:
        env = environment("missed", seed, archived_prompt=True)
        try:
            for rep in range(repeats):
                if any(r["repeat"] == rep and r["seed"] == seed for r in rows):
                    continue
                def saved(effort, messages, _):
                    start = time.monotonic()
                    answer = bank.get(f"missed-{seed}-{rep}-high", messages, effort, submit=False)
                    check_program(answer["program"])
                    return answer["program"], answer["seconds"] - (time.monotonic() - start), answer["response_id"]
                row = run_arm(env, "missed", seed, "deep", directory, saved, live_protocol=True,
                              horizon_s=240, allow_followups=False)
                rows.append(dict(repeat=rep, **row))
                save(path, rows)
                print(seed, rep, row["status"], flush=True)
        finally:
            env.low_level_env.robosuite_env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "sample", "run", "late-deep"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.phase == "prepare":
        prepare(args.directory, args.scratch)
    else:
        bank = Bank(args.directory, args.limit)
        if args.phase == "sample":
            sample(bank, args.scratch, args.repeats)
        elif args.phase == "late-deep":
            late_deep(args.directory, bank, args.repeats)
        else:
            run(args.directory, bank, args.repeats)


if __name__ == "__main__":
    main()
