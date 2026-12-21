"""Join frozen blinded annotations with the held-out C/D group key."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from src.grpo import sha256, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="P5 runs/test directory")
    parser.add_argument("--review", type=Path, required=True, help="P6 analysis directory")
    args = parser.parse_args()
    folder = args.review
    manifest = dict(line.split() for line in (folder / "blind-notes.sha256").read_text().splitlines())
    for name in ("blind-review.json", "blind-notes.csv"):
        if manifest.get(sha256(folder / name)) != name:
            raise ValueError(f"Frozen review differs from receipt: {name}")
    masked = json.loads((folder / "blind-review.json").read_text())
    key = json.loads((folder / "review-key.json").read_text())
    records = {}
    for arm in "CD":
        rows = map(json.loads, (args.input / f"{arm}.jsonl").read_text().splitlines())
        records[arm] = {row["id"]: row for row in rows}
    with (folder / "blind-notes.csv").open(encoding="utf-8", newline="") as source:
        notes = list(csv.DictReader(source))
    if len(notes) != 2 * len(masked):
        raise ValueError("Expected two notes per sampled question")
    strata = Counter()
    categories = {arm: Counter() for arm in "CD"}
    joined = []
    for sample, item in enumerate(masked, 1):
        item_id = item["id"]
        order = key[item_id]
        if order not in ("CD", "DC"):
            raise ValueError(f"Invalid answer order for {item_id}")
        c, d = (records[arm][item_id] for arm in "CD")
        if c["correct"] != d["correct"]:
            stratum = "正误分歧"
        elif not c["parsed"] or not d["parsed"]:
            stratum = "至少一组无法解析"
        elif not c["correct"]:
            stratum = "两组均可解析且答错"
        else:
            raise ValueError(f"Sample does not belong to a review stratum: {item_id}")
        strata[stratum] += 1
        for slot, arm in enumerate(order, 1):
            note = notes[len(joined)]
            result = records[arm][item_id]
            if (int(note["sample"]), note["id"], int(note["slot"])) != (sample, item_id, slot):
                raise ValueError(f"Annotation order differs for {item_id}")
            if item["gold"] != result["gold"] or item["answers"][slot - 1] != result["response"]:
                raise ValueError(f"Masked answer differs from official result for {item_id}")
            categories[arm][note["label"]] += 1
            joined.append(dict(**note, arm=arm, stratum=stratum, gold=item["gold"],
                               correct=result["correct"], fmt=result["fmt"],
                               parsed=result["parsed"], truncated=result["truncated"]))
    pending = folder / "reviewed-errors.csv.pending"
    with pending.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=joined[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(joined)
    pending.replace(folder / "reviewed-errors.csv")
    write_json(folder / "review-summary.json",
               dict(questions=len(masked), responses=len(joined), strata=strata, by_arm=categories))


if __name__ == "__main__":
    main()
