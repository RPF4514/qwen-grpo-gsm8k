"""Summarize both reward rules on identical samples from each training step."""
import csv
import json
import math
from statistics import mean

from src.prepare import root


def metrics(rows):
    if len(rows) != 16 or len({r["id"] for r in rows}) != 4:
        raise ValueError("Expected four questions with four answers each")
    tied = format_only = wrong_with_format = active_tied = 0
    for offset in range(0, 16, 4):
        group = rows[offset:offset + 4]
        if len({r["id"] for r in group}) != 1:
            raise ValueError("Mixed questions in a group")
        answers = {r["correct"] for r in group}
        formats = {r["format_ok"] for r in group}
        tied += len(answers) == 1
        format_only += len(answers) == 1 and len(formats) > 1
        wrong_with_format += answers == {0} and 1 in formats
        active_tied += len({r["reward"] for r in group}) == 1
    return dict(answer_reward=mean(r["correct"] for r in rows),
                format_rate=mean(r["format_ok"] for r in rows),
                reward=mean(r["reward"] for r in rows),
                mean_tokens=mean(r["tokens"] for r in rows),
                truncation_rate=mean(r["truncated"] for r in rows),
                active_tie_rate=active_tied / 4, answer_tie_rate=tied / 4,
                combined_tie_rate=(tied - format_only) / 4,
                format_only_signal_rate=format_only / 4,
                all_wrong_with_format_rate=wrong_with_format / 4)


def training_rows(folder, grpo=False):
    history = json.loads((folder / "log.json").read_text())
    rows = []
    for entry in history:
        if "loss" not in entry:
            continue
        row = {key: entry[key] for key in ("step", "loss", "grad_norm")}
        if row["step"] != len(rows) + 1 or not all(map(math.isfinite, row.values())):
            raise ValueError(f"Invalid training history in {folder}")
        if grpo:
            data = json.loads((folder / "rewards" / f"{row['step']:03}.json").read_text())
            row.update(metrics(data["completions"]))
            if data["step"] != row["step"] or row["active_tie_rate"] * 4 != data["tied_groups"]:
                raise ValueError("Reward and trainer logs disagree")
        rows.append(row)
    if not rows:
        raise ValueError("No training steps")
    return rows


def export(folder, grpo=False):
    rows = training_rows(folder, grpo)
    pending = folder / "metrics.csv.pending"
    with pending.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    pending.replace(folder / "metrics.csv")


if __name__ == "__main__":
    export(root / "runs/formal/sft")
    for arm in "CD":
        export(root / "runs/grpo" / arm, grpo=True)
