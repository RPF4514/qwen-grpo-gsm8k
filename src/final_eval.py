"""Greedy evaluation of frozen A–D models on GSM8K, with resumable batches."""
import argparse
import json
import time
from pathlib import Path

from src.grpo import WEIGHTS, sha256, write_json
from src.prepare import cfg, read, root
from src.score import number, parse, score


def test_rows():
    rows = []
    for key, _, _, question, raw in read("test"):
        gold = str(number(raw["answer"].rsplit("#### ", 1)[1]))
        prompt = [{"role": "user", "content": question + "\n" + cfg["instruction"]}]
        rows.append(dict(id=key, gold=gold, prompt=prompt))
    if len(rows) != 1319 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Incomplete or duplicate test questions")
    return rows


def prediction(row, response, tokens, truncated):
    correct, fmt = score(response, row["gold"], truncated)
    parsed = not truncated and parse(response)[0] is not None
    return dict(id=row["id"], gold=row["gold"], response=response, tokens=tokens,
                truncated=truncated, correct=correct, fmt=fmt, parsed=parsed)


def frozen_models():
    runs = root / "runs"
    adapters = {"B": runs / "formal/sft/adapter"}
    hashes = {"B": (root / "reports/B.sha256").read_text().split()[0]}
    for arm in "CD":
        folder = runs / "grpo" / arm
        config = json.loads((folder / "run.json").read_text())
        done = json.loads((folder / "done.json").read_text())
        if config["parent_sha256"] != hashes["B"] or done["steps"] != 250:
            raise ValueError("GRPO parent or update count mismatch")
        if config.pop("group") != arm or config.pop("format_weight") != (0.1 if arm == "D" else 0):
            raise ValueError("Unexpected reward configuration")
        if arm == "C":
            common = config
        elif config != common:
            raise ValueError("C and D have different experimental conditions")
        adapters[arm] = folder / "adapter"
        hashes[arm] = done["adapter_sha256"]
    hashes["A"] = common["base_sha256"]
    for arm in "ABCD":
        path = root / "base/model.safetensors" if arm == "A" else adapters[arm] / WEIGHTS
        if sha256(path) != hashes[arm]:
            raise ValueError(f"Changed weights for {arm}")
    return adapters, hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=list("ABCD"))
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    adapters, hashes = frozen_models()
    output = root / "runs/test"
    output.mkdir(exist_ok=True)
    freeze = output / "freeze.json"
    policy = dict(weights=hashes, seed=42, greedy=True, limit=384, batch=20,
                  scorer=sha256(root / "src/score.py"), evaluator=sha256(Path(__file__)),
                  data=sha256(root / "data/raw/test.jsonl"), instruction=cfg["instruction"])
    if freeze.exists() and json.loads(freeze.read_text()) != policy:
        raise ValueError("Frozen evaluation settings changed")
    write_json(freeze, policy)
    rows = test_rows()
    if args.replay:
        if not all((output / f"{arm}.jsonl").exists() for arm in "ABCD"):
            raise ValueError("Finish all four test runs before replay")
        rows = rows[:20]
        output = output / "replay"
    batches = output / args.arm
    batches.mkdir(parents=True, exist_ok=True)
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(root / "base", padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(root / "base", torch_dtype=torch.bfloat16)
    if args.arm in adapters:
        model = PeftModel.from_pretrained(model, adapters[args.arm])
    model.cuda().eval()
    eos = model.generation_config.eos_token_id
    stops = set(eos if isinstance(eos, list) else [eos])
    results = []
    with torch.inference_mode():
        for start in range(0, len(rows), policy["batch"]):
            batch = rows[start:start + policy["batch"]]
            path = batches / f"{start:04}.json"
            if not path.exists():
                torch.cuda.reset_peak_memory_stats()
                begin = time.monotonic()
                prompts = [tokenizer.apply_chat_template(row["prompt"], tokenize=False,
                            add_generation_prompt=True) for row in batch]
                inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to("cuda")
                ids = model.generate(**inputs, do_sample=False, max_new_tokens=384,
                                     pad_token_id=tokenizer.pad_token_id)[:, inputs.input_ids.shape[1]:].tolist()
                records = []
                for row, tokens in zip(batch, ids):
                    stop = next((i for i, token in enumerate(tokens) if token in stops), None)
                    tokens = tokens if stop is None else tokens[:stop + 1]
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    records.append(prediction(row, text, len(tokens), stop is None))
                write_json(path, dict(rows=records, seconds=time.monotonic() - begin,
                                      peak_bytes=torch.cuda.max_memory_allocated()))
            records = json.loads(path.read_text())["rows"]
            if [r["id"] for r in records] != [r["id"] for r in batch]:
                raise ValueError(f"Unexpected records in {path}")
            results.extend(records)
    pending = output / f"{args.arm}.pending"
    pending.write_text("".join(json.dumps(row) + "\n" for row in results))
    pending.replace(output / f"{args.arm}.jsonl")


if __name__ == "__main__":
    main()
