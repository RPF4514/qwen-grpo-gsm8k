"""Run one formal GRPO arm from the verified B adapter."""

import argparse
import hashlib
import json
import math
import subprocess
import time
from pathlib import Path

from src.prepare import cfg, root
from src.diagnostics import export
from src.score import score

WEIGHTS = "adapter_model.safetensors"
SAVE_STEPS = 50
UPDATES = 250


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    pending = path.with_name(path.name + ".pending")
    pending.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    pending.replace(path)


def score_batch(ids, gold, completions, tokens, *, eos, limit, group_size, expected_ids, weight):
    size = len(expected_ids) * group_size
    if not len(ids) == len(gold) == len(completions) == len(tokens) == size:
        raise ValueError("Unexpected number of completions")
    if ids != [question_id for question_id in expected_ids for _ in range(group_size)]:
        raise ValueError("Unexpected GRPO question order or grouping")
    rows = []
    for question_id, answer, messages, token_ids in zip(ids, gold, completions, tokens):
        text = messages[-1]["content"]
        truncated = len(token_ids) >= limit and eos not in token_ids
        correct, format_ok = score(text, answer, truncated)
        rows.append(dict(id=question_id, correct=correct, format_ok=format_ok,
                         reward=correct + weight * format_ok, tokens=len(token_ids), truncated=truncated))
    tied = sum(len({r["reward"] for r in rows[i:i + group_size]}) == 1
               for i in range(0, size, group_size))
    return rows, tied


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("C", "D"))
    parser.add_argument("--stop-at", type=int, choices=range(SAVE_STEPS, UPDATES + 1, SAVE_STEPS),
                        default=UPDATES, help="Pause at this absolute update and preserve its checkpoint")
    args = parser.parse_args()

    import torch
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig, GRPOTrainer

    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Expected one visible BF16 GPU")
    subprocess.run(["bash", "gate.sh", "B"], cwd=root, check=True)
    parent = root / "runs/formal/sft/adapter"
    reports = root / "reports"
    parent_hash = sha256(parent / WEIGHTS)
    if parent_hash != (reports / "B.sha256").read_text().split()[0]:
        raise ValueError("B adapter differs from the verified result")
    data_path = root / "data/prepared/grpo.jsonl"
    data_hash = sha256(data_path)
    if data_hash != json.loads((reports / "audit.json").read_text())["sha256"]["grpo"]:
        raise ValueError("GRPO data differs from the audited split")
    base_path = root / "base"
    base_hash = sha256(base_path / "model.safetensors")
    if base_hash != (reports / "hash").read_text().strip():
        raise ValueError("Base model differs from the checked weights")

    grpo = cfg["grpo_options"]
    group_size = grpo["num_generations"]
    questions = grpo["questions_per_update"]
    batch_size = group_size * questions
    data = load_dataset("json", data_files=str(data_path), split="train")
    question_ids = list(data["id"])
    if len(question_ids) != UPDATES * questions or len(set(question_ids)) != len(question_ids):
        raise ValueError("Expected exactly one pass over the 1,000 GRPO questions")
    dest = root / "runs/grpo" / args.group
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "done.json").exists():
        raise FileExistsError("This GRPO arm is already complete")
    weight = cfg["format_weight"] if args.group == "D" else 0.0
    run_config = dict(group=args.group, parent_sha256=parent_hash, base_sha256=base_hash,
                      revision=(reports / "revision").read_text().strip(), data_sha256=data_hash,
                      seed=cfg["seed"], updates=UPDATES, config=grpo, format_weight=weight,
                      trainer_version="0.23.1", shuffle_dataset=False, truncate_scores=True)
    config_path = dest / "run.json"
    if config_path.exists() and json.loads(config_path.read_text()) != run_config:
        raise ValueError("Cannot resume with a different experiment configuration")
    write_json(config_path, run_config)
    checkpoint = get_last_checkpoint(str(dest))
    resumed = 0
    if checkpoint:
        checkpoint = Path(checkpoint)
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        resumed = state["global_step"]
        for name in (WEIGHTS, "optimizer.pt", "scheduler.pt", "rng_state.pth"):
            if not (checkpoint / name).is_file():
                raise RuntimeError(f"Checkpoint is missing {name}: {checkpoint}")
    if args.stop_at <= resumed:
        raise ValueError(f"Choose a stop step after checkpoint {resumed}")

    diagnostics = dest / "rewards"
    diagnostics.mkdir(exist_ok=True)
    for step in range(1, resumed + 1):
        if not (diagnostics / f"{step:03}.json").is_file():
            raise RuntimeError(f"Missing diagnostic record for checkpointed step {step}")
    set_seed(cfg["seed"])
    tokenizer = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base_path, torch_dtype=torch.bfloat16, local_files_only=True)
    model = PeftModel.from_pretrained(model, parent, is_trainable=True)
    model.enable_input_require_grads()
    before = {name: param.detach().cpu().clone() for name, param in model.named_parameters() if param.requires_grad}
    if not before:
        raise RuntimeError("B adapter has no trainable parameters")

    def reward_fn(id, gold, completions, completion_ids, trainer_state, **kwargs):
        step = trainer_state.global_step + 1
        offset = (step - 1) * questions
        rows, tied = score_batch(id, gold, completions, completion_ids, eos=tokenizer.eos_token_id,
                                 limit=grpo["max_completion_length"], group_size=group_size,
                                 expected_ids=question_ids[offset:offset + questions], weight=weight)
        if step == 1:
            write_json(dest / "first-batch.json", [
                dict(row, gold=answer, response=messages[-1]["content"])
                for answer, messages, row in zip(gold, completions, rows)
            ])
        write_json(diagnostics / f"{step:03}.json", dict(step=step, tied_groups=tied, completions=rows))
        return [row["reward"] for row in rows]

    class TrainingControl(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if "loss" in (logs or {}) and not all(math.isfinite(logs[k]) for k in ("loss", "grad_norm")):
                raise RuntimeError(f"Nonfinite loss or gradient norm at update {state.global_step}")

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step >= pause_at:
                control.should_training_stop = True
            return control

    pause_at = args.stop_at
    options = GRPOConfig(
        output_dir=str(dest), seed=cfg["seed"], data_seed=cfg["seed"], bf16=True, report_to="none",
        max_steps=UPDATES, logging_steps=1, logging_nan_inf_filter=False, lr_scheduler_type="constant",
        save_strategy="steps", save_steps=SAVE_STEPS, save_total_limit=2, max_grad_norm=1.0,
        gradient_checkpointing=False, gradient_accumulation_steps=batch_size, per_device_train_batch_size=1,
        learning_rate=grpo["lr"], generation_batch_size=batch_size, num_generations=group_size,
        max_completion_length=grpo["max_completion_length"], temperature=grpo["temperature"],
        top_p=grpo["top_p"], beta=grpo["beta"], shuffle_dataset=False, remove_unused_columns=False,
    )
    trainer = GRPOTrainer(model=model, processing_class=tokenizer, args=options, train_dataset=data,
                          reward_funcs=reward_fn, callbacks=[TrainingControl()])
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    result = trainer.train(resume_from_checkpoint=str(checkpoint) if checkpoint else None)
    torch.cuda.synchronize()
    if result.global_step != pause_at or not math.isfinite(result.training_loss):
        raise RuntimeError(f"Unexpected training result at update {result.global_step}")
    losses = [entry["loss"] for entry in trainer.state.log_history if "loss" in entry]
    if len(losses) != pause_at or not all(map(math.isfinite, losses)):
        raise RuntimeError("Missing or invalid per-step loss")
    write_json(dest / "log.json", trainer.state.log_history)
    export(dest, grpo=True)
    write_json(dest / f"session-{resumed:03}-{pause_at:03}.json",
               dict(seconds=time.monotonic() - start, peak_bytes=torch.cuda.max_memory_allocated(),
                    gpu=torch.cuda.get_device_name()))
    if pause_at < UPDATES:
        return
    if not any(not torch.equal(before[name], param.detach().cpu())
               for name, param in model.named_parameters() if name in before):
        raise RuntimeError("The final training session did not update any adapter parameters")
    model.save_pretrained(dest / "adapter")
    write_json(dest / "done.json", dict(steps=UPDATES, adapter_sha256=sha256(dest / "adapter" / WEIGHTS)))


if __name__ == "__main__":
    main()
