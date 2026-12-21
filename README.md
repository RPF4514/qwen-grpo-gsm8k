# Qwen2.5-1.5B SFT/GRPO on GSM8K

A controlled experiment on exact-answer reward with and without an additional format reward of 0.1. C and D were initialized independently from the same B adapter and trained for 250 steps. All four frozen arms evaluated the same 1,319 GSM8K test questions. Independent reloads reproduced all 80 sampled outputs.

| Metric | C | D | Paired D − C, 95% interval |
|---|---:|---:|---:|
| Numeric accuracy | 51.71% | 51.63% | −0.08 pp [−1.74, +1.59] |
| Format compliance | 98.71% | 99.01% | +0.30 pp [−0.30, +0.91] |

Intervals use question-level paired bootstrap resampling with 2,000 draws and seed 42. Both intervals include zero. The offline report includes a 30-question blinded error review and the raw review artifacts.

## Restore and reproduce

Download `Qwen-complete-backup.tgz` from [experiment-v1.0-archive](https://github.com/RPF4514/qwen-grpo-gsm8k/releases/tag/experiment-v1.0-archive). Verify it with `Qwen-complete-backup.tgz.sha256` from this repository, then extract it. The inner `SHA256SUMS` covers these three packages.

| Asset | Contents |
|---|---|
| `Qwen-training-state.tgz` | Audited raw and prepared data, B/C/D adapters, complete C/D step-250 checkpoints, tokenizer, configuration and training logs |
| `Qwen-P5.tgz` | Full predictions, independent replays and evaluation freeze |
| `Qwen-P6-repro.tgz` | Offline evaluator, paired analysis, blinded annotations, plots and report |

For offline P6, unpack `Qwen-P6-repro.tgz` and run `bash reproduce.sh` in its root. Python 3.9 or newer suffices. Plot generation is optional and uses Matplotlib 3.9.4.

For a future model run, extract the training state and fetch [the pinned Qwen2.5-1.5B-Instruct base](https://www.modelscope.cn/Qwen/Qwen2.5-1.5B-Instruct/resolve/3c3787b7c81927cc64ad45dc32ff1c9ce2a5de34/model.safetensors) into `base/model.safetensors`. Confirm SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. The size is 3,087,467,144 bytes. The base binaries can be downloaded by revision. GPU environment and generation policy are included in the assets.

B supports new runs from its frozen LoRA adapter. C and D retain the adapter, optimizer, scheduler, RNG, tokenizer and trainer state at step 250. An extension requires an independent run directory and an explicit new training plan.

GSM8K data are distributed under the accompanying [MIT license](GSM8K-LICENSE).
