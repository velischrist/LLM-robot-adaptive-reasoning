"""Replay the 15 updated-prompt continuations and index their verified films."""

import json

from ..updated_matched import CHECKPOINTS, OUT
from .record_targeted import film


def main():
    rows = json.loads((OUT / "summary.json").read_text())
    directory = OUT / "videos"
    sections = []
    for label, *_ in CHECKPOINTS:
        sections.append(f"<h2>{label.capitalize()}</h2><ul>")
        for row in rows:
            if row["checkpoint"] != label:
                continue
            action = row["action"].replace("_", " ").title()
            name = row["report"].replace(".json", ".mp4")
            if not (directory / name).exists():
                film(row["case"], row["seed"], (row["decision"], row["action"]),
                     f"{label.capitalize()} | {action} {row['repeat']}",
                     bank_dir=OUT, repeat=row["repeat"])
            result = "stacked" if row["physically_stacked"] else "stack incomplete"
            sections.append(f'<li><a href="{name}">{action}, attempt {row["repeat"]}</a>'
                            f' · {result} · {row["seconds"]:.1f} s from checkpoint</li>')
        sections.append("</ul>")
    (directory / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><title>Matched continuation videos</title>'
        '<style>body{font:18px/1.6 system-ui;max-width:48rem;margin:2rem auto;padding:0 1rem}'
        'li{margin:.4rem 0}h2{margin-bottom:.2rem}</style><h1>Matched continuation videos</h1>'
        '<p>Each replay starts with the original program. The caption marks the matched checkpoint. '
        'Playback skips model waits. The times below include those waits and automatic feedback.</p>'
        + "\n".join(sections))


if __name__ == "__main__":
    main()
