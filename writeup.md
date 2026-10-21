# At Q4, my fine-tune kept 104% of its gain

**Experiment 049 · Tech in General · Verdict: DISPROVEN for the full preregistered hypothesis.**

The headline estimate is **104%** retained at Q4_K_M, with a paired-bootstrap 95% confidence interval of [96.7, 112.3]%.

## Results

Same 1,000 AG News test articles at every precision. Gain is fine-tuned accuracy minus base accuracy, in percentage points; retention divides this by the BF16 gain. Intervals use 10,000 paired item bootstraps.

| Precision | Base accuracy | Fine-tuned accuracy | Gain, pp (95% CI) | Gain retained (95% CI) | Threshold verdict |
|---|---:|---:|---:|---:|---|
| BF16 | 70.2% | 91.1% | +20.9 [18.2, 23.7] | 100% (reference) | reference |
| Q8_0 | 70.5% | 90.9% | +20.4 [17.7, 23.2] | 97.6% [93.5, 101.6] | INCONCLUSIVE |
| Q4_K_M | 68.8% | 90.6% | +21.8 [18.9, 24.8] | 104.3% [96.7, 112.3] | PROVEN |
| Q3_K_M | 63.3% | 90.4% | +27.1 [24.1, 30.2] | 129.7% [117.1, 144.1] | DISPROVEN |
| NF4 | 63.5% | 90.4% | +26.9 [23.9, 29.9] | 128.7% [117.8, 141.0] | descriptive |

At Q4, base accuracy changed by -1.4 points relative to BF16, while fine-tuned accuracy changed by -0.5 points. Retention above 100% means the gap between fine-tuned and base models grew after quantization; absolute accuracies show whether either model improved.

![Main results table](figures/table.png)

![AG News accuracy](figures/accuracy.png)

![Retained gain](figures/gain_retention.png)

## Size and speed

Sizes are actual weight-file bytes in decimal GB, including serialized NF4 quantization state. Speed is one warmed, greedy 128-token request, including prompt processing but excluding model loading; EOS is suppressed for the benchmark to enforce the same output length. These are single-run timing observations, not confidence intervals.

| Precision | Base / FT size, GB | Base / FT tokens/s | AG evaluation base / FT tokens/s |
|---|---:|---:|---:|
| BF16 | 16.38 / 16.38 | 14.9 / 14.8 | 38.9 / 38.2 |
| Q8_0 | 8.71 / 8.71 | 29.1 / 29.3 | 23.0 / 23.0 |
| Q4_K_M | 5.03 / 5.03 | 46.9 / 47.4 | 26.9 / 27.1 |
| Q3_K_M | 4.12 / 4.12 | 50.0 / 51.8 | 26.7 / 27.0 |
| NF4 | 6.07 / 6.07 | 10.5 / 10.2 | 33.2 / 33.4 |

Evaluation throughput includes prompt processing and uses batches of 8 (BF16), 16 (NF4), or 8 concurrent llama.cpp requests. It is not comparable to single-request decoding speed. Different runtimes and batch sizes confound precision-only speed comparisons.

## General-skill guard

Same 200 GSM8K test problems, zero-shot, non-thinking mode, up to 256 output tokens. FT vs BF16 compares the same fine-tuned model across precisions with paired item-bootstrap CIs; it is descriptive, not an additional preregistered hypothesis test. Answers use the last number after `####`, falling back to the final number if that marker is absent; invalid answers count as wrong.

| Precision | Base (95% CI) | Fine-tuned (95% CI) | Change, pp (95% CI) | FT vs BF16, pp (95% CI) | Base / FT at 256 tokens |
|---|---:|---:|---:|---:|---:|
| BF16 | 77.0% [71.0, 82.5] | 91.0% [87.0, 94.5] | +14.0 [8.5, 19.5] | +0.0 [0.0, 0.0] | 50 / 14 |
| Q8_0 | 74.5% [68.5, 80.5] | 89.0% [84.5, 93.0] | +14.5 [8.5, 20.0] | -2.0 [-4.0, -0.5] | 54 / 18 |
| Q4_K_M | 79.5% [74.0, 85.0] | 87.5% [82.5, 92.0] | +8.0 [3.0, 13.5] | -3.5 [-7.0, 0.0] | 50 / 20 |
| Q3_K_M | 76.5% [70.5, 82.0] | 83.0% [78.0, 88.0] | +6.5 [2.0, 11.5] | -8.0 [-12.5, -3.5] | 37 / 16 |
| NF4 | 75.0% [69.0, 81.0] | 87.0% [82.0, 91.5] | +12.0 [7.0, 17.0] | -4.0 [-8.0, -0.5] | 59 / 21 |

![Model size, throughput and general-skill guard](figures/size_speed_guard.png)

## Two-sentence takeaway

Fine-tuning raised news-classification accuracy from 70.2% to 91.1%, and the four-bit model scored 90.6%. On the separate math test, the four-bit model scored 87.5% versus 91.0% before compression, so preserving the news-task gain did not preserve every measured score.

## What I ran

Qwen/Qwen3-8B revision `b968826d9c46dd6066d109eabc6255188de91218`, QLoRA rank 16 / alpha 32 on all seven attention/MLP projection types, one epoch over 8,000 fixed AG News training articles, seed 49, learning rate 2e-4, effective batch 32, max sequence 384. Only assistant label tokens were supervised. There were 43,646,976 trainable parameters and 65.4 training minutes. I merged into the original BF16 model, then independently quantized base and merged weights to GGUF Q8_0, Q4_K_M, Q3_K_M and bitsandbytes NF4. CUDA llama.cpp was compiled on the Colab VM; exact versions and commit are in `results/`.

Hardware: NVIDIA L4. Session cost: approximately 4.16 CU, calculated from its elapsed billable lifetime at 1.54 CU/hour; the account was shared with another experiment, so account-wide balance changes are not used as this experiment's cost.

Timing: estimated 210 min vs actual 172 min (setup 12, GPU run 162, eval 85 overlapping the GPU run, writeup 6); NVIDIA L4; 4.16 CU. Reconstructed post hoc from session logs; timing.json was omitted before the run.

## Caveats

- One training seed, model and task. Item-bootstrap intervals describe uncertainty over test items, not retraining variability. This is not a universal claim about quantization.
- Retention is a ratio of accuracy differences, not retention of model weights or knowledge. It can exceed 100%, turn negative, or become unstable when the BF16 gain is small. Zero-denominator bootstrap draws and nonpositive-denominator counts are saved in `analysis.json`.
- The full hypothesis was Q8/Q4 retention at least 95% and Q3 retention below 80%. Each threshold uses a separate nominal 95% CI; no multiple-comparison adjustment. A CI crossing a threshold is INCONCLUSIVE, not evidence of equivalence.
- BF16/NF4 use Transformers; GGUF uses llama.cpp. Prompts, weights, greedy decoding and item IDs match, but kernels and numerical arithmetic differ. A BF16 GGUF control was not evaluated, so format/runtime effects are bundled with GGUF quantization.
- AG News requires a category digit; malformed outputs count as errors. GSM8K is capped at 256 tokens and only 200 problems, limiting inference about broader reasoning. Counts at exactly 256 generated tokens are reported consistently across runtimes; they can include a natural EOS at the boundary, and a capped completion may still contain a correct answer. The GGUF server changed its response field to `stop_type`, so original GGUF `truncated` flags are unreliable and were not used for this table. Exact historical GGUF stop reasons cannot be recovered from saved completions. Changes in answer length and cap frequency can affect math scores, so this guard does not isolate intrinsic reasoning ability.
- The setup requested Transformers 4.57.1, while converter dependencies resolved the final global environment to 4.57.6; the final package dump and independent subprocess probe are saved. An isolated 4.57.1 import probe did not establish the controller version. The already-running training process has no separate package dump.
- Transformers emitted a saved-tokenizer regex warning. An independent clean-process audit found identical token IDs for all 1,200 exact evaluation prompts before and after the tokenizer round-trip (`results/tokenizer_audit.json`).
- Public benchmarks may have appeared in the model's pretraining. Dataset membership and model provenance cannot rule out contamination. No private data or paid inference APIs were used.

## Artifacts and sources

`results/*_ag.jsonl` and `*_gsm.jsonl` contain all per-item generations, predictions, labels and timing. `results/data.json` fixes the exact public subsets. `scripts/analyze.py` regenerates the paired bootstrap analysis and publication figures; `scripts/report.py` regenerates this report after all measurements exist. `figures/colab_run.txt` contains hardware and execution evidence.

Primary references: [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B), [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [llama.cpp](https://github.com/ggml-org/llama.cpp).

Resume audit: the complete saved run was revalidated without repeating model measurements. A duplicate L4 setup session was mistakenly provisioned before discovering the completed artifacts, then terminated; this added approximately 0.04–0.13 CU beyond the measured-run estimate above. Total including this overhead is approximately 4.20–4.29 CU. See `results/resume_audit_20261017.json`; original protocol and all predictions were preserved.
