# Paired errors and output-length sensitivity

Two follow-up analyses of existing generations, not new inference or independent replications. The frozen hypotheses, decision rules, sample/power reasoning and pending GPU design are in [PLAN.md](../PLAN.md).

- News: 1,000 shared articles, base and fine-tuned models, five precisions. Re-score exact digits and unambiguous digits; count broken/repaired answers and category confusions. Paired percentile bootstrap: 20,000 draws, seed 20261024.
- Math: 200 shared problems. Compare common below-cap subsets and bound changes if wrong boundary answers could be repaired. These bounds are assumptions, not confidence intervals or longer-generation measurements.

`pilot/` preserves the 40-item, 200-draw timing pilot. `results/` preserves the original full follow-up outputs. `verification/` independently reproduces the deterministic summary and records source-hash/count checks. Full analysis took 2.18 seconds and 67.9 MiB peak RSS. No GPU inference was run for these analyses.

Main findings: fine-tuned Q3 breaks 15 correct answers and repairs eight; base Q3 breaks 99 and repairs 30. Fine-tuned Q4 breaks six and repairs one. All 10,000 news outputs are valid exact digits; neither parser changes any score. Q3's difference in accuracy changes is +6.2 pp [3.9, 8.6]. Q4 and Q3 both remain inconclusive against a retrospective -1 pp margin. The new Q4 percentile lower endpoint is -1.0 pp, versus -1.1 in the historical 10,000-draw analysis: Monte Carlo variation on a discrete distribution, not changed predictions.

At BF16 the observed math advantage is +14 pp. Repairing only wrong boundary answers permits -5.5 to +19.0 pp; it does not identify a skill gain. The common nonboundary subset has 147 problems and a +0.68 pp difference, but selection on model output length prevents causal interpretation.

## Reproduce without overwriting

```bash
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python paired-error-audit/analyze.py --output /tmp/quantization-audit-fresh
```

The output directory must not already contain a summary. Raw source files remain in `results/`; their SHA-256 hashes are in each summary. Derived per-item evidence is `rescored_items.csv` and `math_items.jsonl`. `verify.py` checks the saved reproduction and writes a fresh checks file (refuses overwrite).

Publication figures are generated from saved JSON by `render.py`. Each contrast preserves item pairing; contrasts use successive random draws, so intervals are nominal, not simultaneous. Category analyses are exploratory. No claim about training-seed variance or the causal effect of precision is possible here.
