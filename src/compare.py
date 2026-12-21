"""Recompute test metrics, paired uncertainty and blinded error samples."""
import argparse
import json
import random
from pathlib import Path
from statistics import mean

from src.final_eval import prediction, test_rows
from src.grpo import sha256, write_json
from src.prepare import cfg, root

SEED = 42
DRAWS = 2000


def paired_metric(c, d, field):
    differences = [y[field] - x[field] for x, y in zip(c, d)]
    rng = random.Random(SEED)
    draws = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                   for _ in range(DRAWS))
    return dict(difference=mean(differences), ci95=[draws[49], draws[1949]],
                gains=differences.count(1), losses=differences.count(-1),
                both_positive=sum(x[field] and y[field] for x, y in zip(c, d)),
                both_negative=sum(not x[field] and not y[field] for x, y in zip(c, d)))


def paired(c, d):
    if not c or len(c) != len(d) or any(x["id"] != y["id"] for x, y in zip(c, d)):
        raise ValueError("Unpaired results")
    delta = [y["correct"] - x["correct"] for x, y in zip(c, d)]
    both = [v for x, y, v in zip(c, d, delta) if x["parsed"] and y["parsed"]]
    return dict(**paired_metric(c, d, "correct"), format=paired_metric(c, d, "fmt"),
                both_parsed_count=len(both), both_parsed_difference=mean(both) if both else None,
                both_parsed_correct=[sum(x["correct"] for x, y in zip(c, d) if x["parsed"] and y["parsed"]),
                                     sum(y["correct"] for x, y in zip(c, d) if x["parsed"] and y["parsed"])],
                gains_after_truncation=sum(v == 1 and x["truncated"] for x, v in zip(c, delta)),
                losses_with_truncation=sum(v == -1 and y["truncated"] for y, v in zip(d, delta)),
                gains_after_parse_failure=sum(v == 1 and not x["parsed"] for x, v in zip(c, delta)),
                losses_with_parse_failure=sum(v == -1 and not y["parsed"] for y, v in zip(d, delta)))


def load_results(path, rows):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    if len(records) != len(rows):
        raise ValueError(f"Incomplete predictions in {path}")
    for result, row in zip(records, rows):
        if result != prediction(row, result["response"], result["tokens"], result["truncated"]):
            raise ValueError(f"Question order or scoring mismatch in {path}")
    return records


def blind_sample(rows, results):
    rng = random.Random(SEED)
    strata = [[], [], []]
    for row, c, d in zip(rows, results["C"], results["D"]):
        if c["correct"] != d["correct"]:
            category = 0
        elif not c["parsed"] or not d["parsed"]:
            category = 1
        elif not c["correct"]:
            category = 2
        else:
            continue
        strata[category].append((row, c, d))
    population = [len(group) for group in strata]
    for group in strata:
        rng.shuffle(group)
    review, key = [], {}
    while any(strata) and len(review) < 30:
        for group in strata:
            if not group or len(review) == 30:
                continue
            row, c, d = group.pop()
            order = rng.choice(["CD", "DC"])
            key[row["id"]] = order
            answers = {"C": c["response"], "D": d["response"]}
            question = row["prompt"][0]["content"].removesuffix("\n" + cfg["instruction"])
            review.append(dict(id=row["id"], question=question, gold=row["gold"],
                               answers=[answers[arm] for arm in order]))
    return review, key, population


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=root / "runs/test")
    parser.add_argument("--output", type=Path, help="Directory for generated analysis files")
    parser.add_argument("--validation", type=Path, help="Verify the P5 receipt before reading results")
    args = parser.parse_args()
    output = args.output or args.input
    freeze = args.input / "freeze.json"
    receipt = None
    if args.validation:
        receipt = json.loads(args.validation.read_text())
        for name, expected in receipt["file_sha256"].items():
            relative = Path(name).relative_to("runs/test")
            if sha256(args.input / relative) != expected:
                raise ValueError(f"P5 result digest mismatch: {relative}")
        if sha256(freeze) != receipt["freeze_sha256"]:
            raise ValueError("P5 freeze digest mismatch")
    policy = json.loads(freeze.read_text())
    if (policy["data"] != sha256(root / "data/raw/test.jsonl")
            or policy["scorer"] != sha256(root / "src/score.py")
            or policy["evaluator"] != sha256(root / "src/final_eval.py")
            or policy["instruction"] != cfg["instruction"]):
        raise ValueError("Local data, code or prompt differs from the freeze")
    rows = test_rows()
    results = {arm: load_results(args.input / f"{arm}.jsonl", rows) for arm in "ABCD"}
    summary = {"bootstrap": dict(seed=SEED, draws=DRAWS, unit="test question", method="paired percentile")}
    for arm, records in results.items():
        summary[arm] = {field: mean(row[field] for row in records)
                        for field in ("correct", "fmt", "parsed", "tokens", "truncated")}
        summary[arm]["n"] = len(records)
        summary[arm]["counts"] = {field: sum(row[field] for row in records)
                                  for field in ("correct", "fmt", "parsed", "truncated")}
        replay = load_results(args.input / "replay" / f"{arm}.jsonl", rows[:20])
        summary[arm]["replay_n"] = len(replay)
        summary[arm]["replay_mismatch_ids"] = [r["id"] for r, s in zip(records, replay) if r != s]
        if receipt:
            summary[arm]["wall_batch_s"] = receipt["arms"][arm]["wall_batch_s"]
            summary[arm]["cuda_peak_bytes"] = receipt["arms"][arm]["cuda_peak_bytes"]
    for left, right in ("CD", "BC", "AB"):
        summary[f"{right}-{left}"] = paired(results[left], results[right])
    review, key, population = blind_sample(rows, results)
    summary["blind_sample"] = dict(n=len(review), eligible=dict(zip(
        ("accuracy_discordant", "parse_failure_after_discordant", "both_wrong_and_parsed"), population)))
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "summary.json", summary)
    write_json(output / "blind-review.json", review)
    write_json(output / "review-key.json", key)


if __name__ == "__main__":
    main()
