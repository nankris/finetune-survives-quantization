# Follow-up plan: fine-tuning under compression

## 2026-10-24 — frozen before follow-up scoring

The original results have already been inspected. These are explicitly post-hoc analyses of an existing sample, not new independent model trials. Original predictions and analyses remain untouched.

### CPU: paired errors and scoring ablation
Hypothesis: the smaller fine-tuned accuracy loss reflects fewer correct-to-wrong transitions, rather than a cancellation of many new errors or an answer-format artifact.
Use all 1,000 paired AG News items, both models, all five saved precisions. Primary comparisons Q4_K_M and Q3_K_M against each model's BF16. Save correct-to-wrong, wrong-to-correct, prediction flips, and full category confusion counts. Re-score with whitespace-stripped exact digit only and, separately, one unambiguous category digit anywhere in the answer. Neither parser consults gold labels. Compare both with historical scoring. This ablates scoring, not training or model weights.
Decision: formatting explanation is unsupported on this sample if every answer is an exact valid digit and parser changes recover zero errors. Call FT less sensitive on this sample if the paired 95% interval of (FT accuracy change minus base accuracy change) lies above zero. Otherwise report inconclusive. Report all categories without selecting a favorable subgroup.
Use 20,000 paired item bootstraps, seed 20261024; keep all arms together. Report nominal 95% percentile intervals, no simultaneous claims. Also apply a retrospective deployment margin of -1 percentage point: lower bound above -1 supports noninferiority; upper bound below -1 fails; otherwise inconclusive. This margin was not part of the original registration.
Sample/power: no new items can be generated from saved outputs. At 3% discordance and n=1,000, SE is approximately 0.55 pp, so a 1 pp margin is difficult to establish. Bootstrap draws reduce Monte Carlo noise, not sampling uncertainty. Pilot first 40 paired items/200 resamples only for timing and integrity; then score full fixed sample regardless of pilot result. Expected compute <2 CPU minutes, <300 MB, two threads.
Headline change: if net stability hides extensive churn, lead with broken/repaired answers; if parsing changes explain the difference, withdraw claims about category robustness.

### CPU: math boundary sensitivity
Hypothesis: the 256-token boundary can account for the apparent math gain from news fine-tuning; the saved records cannot identify intrinsic math improvement.
Use all 200 paired GSM8K items at each precision. Save boundary counts, wrong boundary counts, marker presence, output-length summaries, and correctness transitions. Compute two sensitivity analyses: paired deltas on the common subset where both compared outputs are below 256 tokens (selection-biased, descriptive), and full-sample bounds when boundary answers may be wrong or right while non-boundary scores stay fixed. Also report monotone-repair bounds (only wrong boundary answers can improve).
Decision: if monotone-repair bounds span zero, longer completions could erase or reverse the apparent gain under those assumptions. This is a possibility statement, not proof of truncation or a confidence interval. No missing answers are imputed into reported accuracy. Bootstrap common-subset deltas for description only, 20,000 draws; no causal conclusion from selecting on length.
Sample/power: n=200 is fixed; changing 2 answers moves accuracy by 1 pp. This is identification/sensitivity analysis, not a powered model trial. Pilot and budget as above, combined CPU runtime expected <3 minutes.
Headline change: withdraw any math-skill claim if sensitivity bounds include zero; retain raw scores only as descriptive.

### GPU pending: a harder task with runtime held fixed
Qwen3-1.7B, Banking77, 8,000 training items, 3 LoRA seeds (17, 29, 43), all 3,080 official test items. Compare merged fine-tunes at BF16-GGUF, Q4_K_M, Q3_K_M in the same pinned llama.cpp build. Base BF16-GGUF is descriptive context. Primary: mean paired FT Q4 minus BF16 accuracy; secondary Q3. Two-level bootstrap resamples seeds and shared test IDs (20,000 draws). Noninferiority at -1 pp: support if lower 95% bound > -1; failure if upper bound < -1; otherwise inconclusive. Secondary reported separately. Exact-digit intent IDs; invalid answers wrong. No prompt tuning on test.
At 3% discordance, per-seed item SE ~0.31 pp; treating repeated seeds as independent items would exaggerate power. Shared-item difficulty and unknown seed variance prevent a defensible >95% power claim. Three seeds only weakly identify training variance; report each effect and seed SD. GSM8K 500 fixed items, 1,024-token cap, descriptive only, budget permitting after primary completion; any omission must be explicit.
CPU execution is infeasible within 3 GB RAM for training and full inference. Provide a runnable Colab script and exact instructions. Budget estimate 4–8 T4 hours (7.2–14.4 CU), hard stop 10 hours / 18 CU; checkpoint every training stage and every evaluated item. Pilot before full scoring and stop if projection exceeds cap. No GPU measurements are claimed until outputs exist.
Headline change: a failed or inconclusive primary blocks a claim of task-general preservation; success supports only these tested tasks/models/seeds.

## 2026-10-24 — continuation and artifact validation

The planned CPU pilot and full analyses are complete; preserve their outputs. Finish the publication using those measurements, not a new sample. Independently validate hashes, paired transitions, parser outcomes and sensitivity bounds; add a deterministic bootstrap reproduction in a separate verification directory. No decision rule or sample changes. The implementation keeps arms paired within each contrast; separate contrasts use successive random draws rather than one globally shared bootstrap matrix. This does not change individual nominal intervals, but these are not simultaneous intervals.

Review the pending GPU script for restart safety and validate its analysis with synthetic paired records. These are software checks, not GPU measurements. Correct incomplete-stage markers and remove non-executable notebook placeholders before release. GPU results remain pending.

## 2026-10-24 — completed continuation

The full CPU summary reproduced exactly in a separate verification directory; independent transition, parser and boundary-formula checks passed. All original predictions and earlier summaries remain unchanged. Publication now includes the scoring ablation and math sensitivity, explicitly without new inference or precision-only causal claims.

The pending GPU handoff uses completion markers for training/merge saves. Shared dependency pins were aligned to the pinned converter's legacy requirements; its unrelated Embedding Gemma Torch requirement is not installed. Synthetic analysis checks passed; end-to-end GPU execution is still pending. No statistical decision rule, sample size or headline threshold changed.
