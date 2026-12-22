# Qwen2.5-1.5B SFT/GRPO on GSM8K

A controlled experiment on exact-answer reward with and without an additional format reward of 0.1. C and D were initialized independently from the same B adapter and trained for 250 steps. All four frozen arms evaluated the same 1,319 GSM8K test questions. Independent reloads reproduced all 80 sampled outputs.

| Metric | C | D | Paired D − C, 95% interval |
|---|---:|---:|---:|
| Numeric accuracy | 51.71% | 51.63% | −0.08 pp [−1.74, +1.59] |
| Format compliance | 98.71% | 99.01% | +0.30 pp [−0.30, +0.91] |

Intervals use question-level paired bootstrap resampling with 2,000 draws and seed 42. Both intervals include zero. The offline report includes a 30-question blinded error review and the raw review artifacts.

## Follow-up: final-answer regrading

A later regrade read the final numeric answer in each archived response to the same 1,319 test questions. It accepted clearly equivalent expressions and counted unambiguous answers given before truncation. The regrade measures the final answer only.

| Arm | Frozen scoring | Final-answer regrade |
|---|---:|---:|
| A · Base model | 310/1,319 (23.50%) | 900/1,319 (68.23%) |
| B · LoRA SFT | 671/1,319 (50.87%) | 673/1,319 (51.02%) |
| C · Numeric-reward GRPO | 682/1,319 (51.71%) | 684/1,319 (51.86%) |
| D · Numeric-reward GRPO + format reward | 681/1,319 (51.63%) | 681/1,319 (51.63%) |

SFT raised strict format compliance from 29.19% to 98.56%. On the same saved outputs, B scored 17.21 percentage points below A under the final-answer regrade (paired 95% interval [−20.17, −14.18]). The regraded differences for C − B (+0.83 pp, [−0.83, +2.50]) and D − C (−0.23 pp, [−1.90, +1.44]) had intervals spanning zero. These results cover one training seed and one dataset. The GRPO comparison had no equal-budget continued-SFT control.

## P7: answer delivery on Mac (paused)

P7 tested whether prompt changes or a better parser could help the service deliver correct base-model answers. The four arms ran on the same 500 development questions with the pinned weights, Apple M5/PyTorch MPS, BF16, eager attention, batch size 20, greedy decoding and a 384-new-token cap. Both parsers scored the same generated text for each arm.

| Arm | Correct delivery, original parser | Correct delivery, revised parser | Answers read by revised parser | Final answers correct | Truncated |
|---|---:|---:|---:|---:|---:|
| A0 · Base + original prompt | 70 | 207 | 435 | 216 | 41 |
| B0 · Saved SFT adapter + original prompt | 187 | 184 | 493 | 187 | 0 |
| E1 · Base + stricter final-line instruction | 68 | 197 | 456 | 205 | 19 |
| E2 · E1 + a format example | 82 | 189 | 435 | 201 | 42 |

All counts are out of 500. Correct delivery requires the parser to extract a number that matches the gold answer. Final-answer regrading can credit a clearly stated answer given before truncation.

- **The revised parser delivered 137 more correct A0 answers on the same text.** A0 with the revised parser had the highest correct-delivery count in this run.
- **E1 reduced truncation from 41 to 19.** The estimated final-answer difference vs. A0 was −2.20 pp (paired 95% interval [−6.40, +2.00]). Replaying the 19 truncated E1 cases at a 768-token cap let 18 finish and recovered zero correct answers. E2 delivered fewer correct answers than E1 with the revised parser.
- **The historical CUDA and Mac scores differed.** Using the original parser on the same questions and weights, the CUDA archive scored 123/500 and 314/500 for A0 and B0, versus 70/500 and 187/500 on Mac. The recorded setups differ in GPU backend and batch size, and the CUDA script left attention selection at its default. In a separate matched-batch Mac test on eight deliberately selected questions, MPS BF16 scored 2/8 and FP32 scored 7/8. That test shows precision can affect answers in those cases. It cannot estimate the full-set gain or explain the whole CUDA–MPS gap. The four-arm P7 comparison used a common Mac setup throughout.

The development gate required at least 490 answers read, at most five truncations, and at least 201 correct final answers (within 15 of A0's 216). No candidate passed all three checks. The 800-question confirmation set was never run. P7 is paused after local inference, with no additional SFT or cloud GPU rental.

The release linked below predates the final-answer regrade and P7. Its archived results use the original scoring protocol.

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
