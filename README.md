# Does a fine-tune survive quantization?

Question: How much of an AG News fine-tune's accuracy improvement survives weight quantization of Qwen/Qwen3-8B?

## Preregistered setup (before measurement)
- Public Hugging Face datasets: ag_news and openai/gsm8k (main). Fixed seed 49; 8,000 shuffled training examples, 1,000 shuffled AG News test items, 200 shuffled GSM8K test items. No test-driven training or prompt selection.
- QLoRA rank 16, alpha 32, all attention and MLP linear projections; NF4 double quantization, BF16 compute; one epoch, learning rate 2e-4. Train only assistant answers, max sequence length 384; seed 49. Merge adapter into original BF16 weights, not quantized training weights.
- Compare base versus merged fine-tune in BF16, bitsandbytes NF4, GGUF Q8_0, Q4_K_M, Q3_K_M. CUDA llama.cpp compiled on Colab for GGUF. Same explicit non-thinking Qwen chat prompts and greedy decoding across runtimes. AG News outputs one digit (1–4); GSM8K max 256 generated tokens, final numeric answer extraction. Invalid answers count as wrong. Record truncations.
- Report accuracy and paired FT-minus-base gain. Retention = 100*(FT_quant-base_quant)/(FT_BF16-base_BF16), allowing negative or >100% values; never clip.
- 10,000 paired nonparametric item bootstraps, seed 49; 95% percentile CIs. Shared sampled AG indices across all precisions. Denominator must have positive lower 95% CI; otherwise all retention verdicts INCONCLUSIVE. Undefined bootstrap ratios are reported, not hidden.
- Hypothesis: Q8_0 and Q4_K_M retain >=95%; Q3_K_M retains <80%. For each threshold, PROVEN if the entire retention CI satisfies it; DISPROVEN if entire CI violates it; otherwise INCONCLUSIVE. Overall hypothesis PROVEN only if all three are PROVEN, DISPROVEN if any is DISPROVEN, otherwise INCONCLUSIVE. These are separate nominal 95% CIs, not familywise-adjusted.
- GSM8K is a descriptive general-skill guard, evaluated at every precision; report paired change and CI without treating nonsignificance as equivalence.
- Sizes: actual GGUF file bytes, BF16 weight bytes, and NF4 logical resident parameter storage (not equivalent to a packaged file). Throughput: measured generated tokens / evaluation wall time, including prompt processing, excluding model load; also report a common 128-token decoding benchmark. Runtime differences prevent attributing speed differences solely to precision.

## Execution and reproducibility
I used detached, checkpointed Colab jobs and copied raw results locally throughout the run. No paid APIs were used. The GPU session was stopped after completion.

Implementation clarification before evaluation: long training prompts retain the final 12 chat-template tokens when truncated, so the assistant header remains intact. NF4 will also be serialized locally on the VM; its reported size will be the actual safetensors weight-shard bytes including quantization state (logical resident parameter bytes are saved separately).

Primary software/data references: [Qwen3-8B model card](https://huggingface.co/Qwen/Qwen3-8B), [AG News](https://huggingface.co/datasets/fancyzhx/ag_news), [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [llama.cpp CUDA build instructions](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md).

## Resuming an interrupted run
The scripts use the Colab session name `finetune-quantization` and remote directory `/content/finetune-quantization`. Run local commands from this repository with the Colab CLI configured.

1. `bash scripts/check.sh` checks remote logs and item counts.
2. `bash scripts/sync.sh` retrieves the atomic snapshot produced every 45 seconds. A dropped connection does not imply that the detached job failed.
3. The remote `pipeline.py` skips completed stages and item IDs; training resumes the newest checkpoint. Check for a running controller and the `train.lock` lock before restarting to avoid duplicate training.
4. After `results/COMPLETE`, sync and run `python scripts/validate_results.py`, `python scripts/analyze.py`, and `python scripts/report.py` locally. These use saved results without a GPU.

## Software provenance clarification
The bootstrap requested Transformers 4.57.1; installing llama.cpp conversion requirements resolved the global environment to 4.57.6 (recorded in `results/pip-freeze.txt` and a fresh subprocess probe in `results/current_python_runtime.json`). `results/hf_runtime_info.json` is an isolated 4.57.1 import probe, not evidence that the controller used that isolated directory. No per-stage package dump was captured for the already-running training process. The final global environment and exact remote scripts are preserved.

Measurement deviation: the installed llama.cpp completion API returns `stop_type`, not the legacy `stopped_limit` boolean used by the worker. Original GGUF `truncated` flags therefore defaulted to false. `results/gguf_response_schema_probe.json` demonstrates the schema. The published cap table counts completions with exactly 256 generated tokens for every runtime, including any natural EOS exactly at that boundary; it does not claim exact historical GGUF truncation counts. Classification accuracy, extracted math answers, sizes and retention calculations are unaffected.

## Completed execution
All 12,000 predictions (1,000 AG News + 200 GSM8K, base and merged fine-tuned at five precisions) passed `scripts/validate_results.py`. No exact train/test article overlaps. GPU: NVIDIA L4 (23,034 MiB); session `finetune-quantization` terminated at 2026-10-17T13:38:04Z. Estimated use: 4.16 CU over 2.70 hours at 1.54 CU/hour. Start time is approximate, and the account is shared, so this is a lifetime-based estimate rather than an isolated billing measurement.

Overall fixed-rule verdict: **DISPROVEN**. Q4 retained 104.3% of the AG News gain (95% CI 96.7–112.3%). Q8 is inconclusive at the 95% threshold; Q4 clears it; Q3 contradicts the predicted >20% loss. See `writeup.md`, `results/analysis.json` and `figures/table.png`.

Timing: estimated 210 min vs actual 172 min (setup 12, GPU run 162, eval 85 overlapping the GPU run, writeup 6); NVIDIA L4; 4.16 CU. Reconstructed post hoc from session and stage logs; `results/timing.json` was omitted by the earlier controller before the run.

Regenerate locally: `python scripts/validate_results.py`, then `scripts/analyze.py`, then `scripts/report.py` with the same interpreter. No GPU is needed for analysis. All long GPU work was detached on the Colab VM, and survived control-channel disconnections.

Resume audit on 17 October: all 12,000 existing predictions were independently revalidated and the 10,000-draw bootstrap analysis reproduced exactly. The original protocol was verified in initial commit `1499002`. A duplicate L4 setup session was mistakenly provisioned before the completed local artifacts were discovered, then terminated; no model measurements were repeated. This added approximately 0.04–0.13 CU, giving approximately 4.20–4.29 CU including overhead. The 172-minute timing and 4.16-CU estimate above describe the original measured run. See `results/resume_audit_20261017.json`; the original protocol and predictions are preserved.

## Follow-up evidence

The [paired error audit](paired-error-audit/README.md) adds parser ablations, broken/repaired-answer counts, paired change intervals and output-length sensitivity using the original saved generations. The [frozen plan](PLAN.md) distinguishes these post-hoc analyses from a [pending same-runtime banking replication](colab/README.md). No new GPU measurements are claimed. [Issue notes](issues-found/README.md) record confounds and implementation fixes.
