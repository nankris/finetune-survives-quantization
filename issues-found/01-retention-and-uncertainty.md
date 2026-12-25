# Retention can rise while both models lose accuracy

**What:** The registered ratio measures the fine-tune's advantage over a moving base, not preservation of its own accuracy. A small observed loss also does not establish a deployment tolerance.

**Evidence:** `results/analysis.json`: BF16 advantage 20.9 pp; Q3 advantage 27.1 pp; retention 129.7%. `paired-error-audit/results/summary.json`: Q3 fine-tuned change -0.7 pp [-1.7, +0.2]. Q4 -0.5 [-1.0, 0.0], versus historical [-1.1, 0.0]. The difference in the discrete Q4 bootstrap endpoint comes from resampling count/seed, not changed predictions.

**Impact:** A retention headline invites a false improvement interpretation. Both Q4 and Q3 are inconclusive under the retrospective strict lower-bound > -1 pp rule.

**Fix/status:** Publication leads with absolute changes, transitions and uncertainty. Preserve the original registration and verdict. No reinterpretation of the retrospective margin as preregistered.
