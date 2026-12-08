"""Verify the sequential study's provenance, matching, timings and reservation ledger."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import platform
import subprocess
from pathlib import Path

from .transport_learning import ROOT as ORIGINAL_ROOT


def main():
    from capx.utils.launch_utils import _extract_code, _parse_multi_turn_decision
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Save the final provenance report")
    parser.add_argument("--directory", type=Path, default=ORIGINAL_ROOT)
    parser.add_argument("--prefix-archive", type=Path, action="append", default=[],
                        help="Additional read-only generation bank for a matched historical prefix")
    args = parser.parse_args()
    root = args.directory
    initial = {}
    matched_controls = 0
    responses = set()
    verified = 0
    count = 0
    for path in sorted(root.glob("*-*.json")):
        if path.name.endswith("-tape.json"):
            continue
        episode = json.loads(path.read_text())
        if "initial_id" not in episode:
            continue
        tape = json.loads(path.with_name(path.stem+"-tape.json").read_text())
        assert tape["turns"] == episode["turns"]
        signature = episode["start"],episode["initial_id"],episode["initial_program"]
        seed = episode["seed"]
        assert initial.setdefault(seed,signature) == signature
        assert abs(episode["total_s"] - episode["measured_s"] - sum(episode["replay_adjustment_s"].values())) < 1e-5
        if episode["arm"] == "continue":
            prefix = root / f"{episode['case']}-{seed}-native"
            native = json.loads(prefix.with_suffix(".json").read_text())
            native_tape = json.loads(prefix.with_name(prefix.name+"-tape.json").read_text())
            assert tape == native_tape
            assert episode["final_state"] == native["final_state"] and episode["success"] == native["success"]
            assert all(d["choice"] == "continue" for d in episode["decisions"])
            matched_controls += 1
        plans = episode.get("plans")
        if plans is not None:
            assert len(plans)==len(tape["turns"])
            total = episode["predecision_s"] + sum(d["charged_s"] for d in episode["decisions"])
            assert abs(total-episode["total_s"]) < 1e-5
            assert all(d["charged_s"]>=0 for d in episode["decisions"])
        for i,t in enumerate(tape["turns"]):
            filename = f"{t['key']}-{t['request']}.json"
            banks = [d/"generations"/filename for d in (root, *args.prefix_archive)]
            item = next((p for p in banks if p.is_file()), None)
            assert item is not None, (path, filename)
            raw = json.loads(item.read_text())
            assert raw["sha256"]==t["request"] and raw["reply"]["id"]==t["id"]
            assert raw["seconds"]==t["seconds"]
            responses.add(t["id"])
            content=raw["reply"]["choices"][0]["message"]["content"]
            if i==0:
                code="\n".join(_extract_code(content))
                assert code==episode["initial_program"]
            else:
                choice,body=_parse_multi_turn_decision(content)
                code=None if choice=="finish" else "\n".join(_extract_code(body))
            if plans is not None:
                assert plans[i]["program"]==code,(path,i)
                verified+=code is not None
        count+=1
    records = [json.loads(p.read_text()) for p in (root / "generations").glob("*.json")]
    report = dict(episodes=count, layouts=len(initial), native_controls_matched=matched_controls,
                  distinct_initial_programs=len({r[2] for r in initial.values()}),
                  distinct_recorded_responses=len(responses), verified_program_instances=verified,
                  reservations=len(records), responses_received=sum("reply" in r for r in records))
    host_archive = root / "original-host-timings"
    if (host_archive / "archived.json").exists():
        retimed = {}
        for name in json.loads((host_archive / "archived.json").read_text()):
            old = json.loads((host_archive / name).read_text())
            new = json.loads((root / name).read_text())
            for key in ("start", "initial_id", "initial_program", "turns", "success", "final_state"):
                assert old[key] == new[key], (name, key)
            assert [d["choice"] for d in old["decisions"]] == [d["choice"] for d in new["decisions"]]
            retimed[name] = dict(original_s=old["total_s"], local_numpy_s=new["total_s"])
        report["matched_retimed_episodes"] = retimed
    if args.save:
        import capx
        checkout = Path(capx.__file__).resolve().parents[1]
        def revision(directory):
            return subprocess.check_output(["git", "-C", str(directory), "rev-parse", "HEAD"], text=True).strip()
        packages = {}
        for name in ("numpy","mujoco","torch","robosuite","jax","scipy"):
            try:
                packages[name] = version(name)
            except PackageNotFoundError:
                pass
        report.update(python=platform.python_version(), dependencies=packages, capx=revision(checkout),
                      robosuite=revision(checkout / "capx/third_party/robosuite"),
                      camera_patch_sha256=sha256(Path(__file__).with_name("capx-camera.patch").read_bytes()).hexdigest(),
                      provider_models=sorted({r["reply"]["model"] for r in records if "reply" in r}),
                      training_freeze=(sha256((root / "freeze.json").read_bytes()).hexdigest()
                                       if (root / "freeze.json").is_file() else
                                       json.loads((root / "training_freeze.json").read_text())["model_sha256"]))
        (root / "study-provenance.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
