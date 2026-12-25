# Same-runtime banking-intent replication

Status: specified, not executed. No GPU results are available.

`banking_quantization.py` implements the GPU design in [PLAN.md](../PLAN.md): pinned Qwen3-1.7B, pinned Banking77, three training seeds, 3,080 paired test items per seed, BF16-GGUF versus Q4_K_M and Q3_K_M. `requirements.txt` pins the Python environment (intended for Python 3.12; on a Python 3.13 Colab runtime the publication instructions install the same pins into a `uv`-created Python 3.12 virtualenv and run every script with its interpreter). The separate publication GPU instructions contain the ordered Colab cells, Drive layout, installs, build, resume commands and downloads.

Training uses QLoRA FP16 compute on T4. Merge reloads the original BF16 weights on CPU. Training/merge completion markers are written only after saving; per-item outputs append with flush/fsync. The main entry point enforces a ten-hour elapsed cap from the persisted budget clock, including installation time. Pilots may stop an infeasible run without changing its statistical rule.

`analyze_banking.py` rejects incomplete arms and inconsistent IDs/gold labels. It resamples seeds and shared items separately, retaining pairing. Support noninferiority only when the lower nominal 95% bound exceeds -1 pp; fail if the upper bound is below -1 pp; otherwise inconclusive. Q4 is primary. Three seeds provide a weak estimate of training variance. The optional math guard is descriptive and cannot block primary analysis when omitted.

`check_analysis.py` validates the analyzer on synthetic records. `checks/analysis.json` records successful zero-effect, missing-guard, incomplete-arm and mismatched-label checks. These checks are not GPU measurements and do not verify end-to-end installation or model execution.

Budget estimate: 4–8 T4 hours, 7.2–14.4 CU at 1.8 CU/hour; hard cap 10 hours / approximately 18 CU. Check the displayed billing rate and reduce the time cap if necessary. Do not leave an idle runtime attached after completion or failure.

Dependency-source evidence for the actual pinned build is `checks/pinned_dependency_sources.json`. `checks/dependency_sources.json` records an inspected alternative build, which is not used. The instructions install the pinned build's legacy conversion requirements, not its umbrella Embedding Gemma Torch pin. NumPy, Transformers and Protobuf pins match those requirements. This is a source-level compatibility check, not a completed Colab installation.
