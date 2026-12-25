# Runtime confound remains; formatting explanation tested

**What:** Transformers BF16 versus llama.cpp GGUF changes runtime and precision together. Category accuracy could also have mixed label selection and output-format compliance.

**Evidence:** Original README and worker implementation; `paired-error-audit/results/rescored_items.csv` and `summary.json`: all 10,000 news outputs are exact valid digits. Strict and relaxed scoring match historical scores. Q3 fine-tune breaks 15 and repairs eight answers, versus 99 and 30 for the base.

**Impact:** Formatting failures do not explain the observed asymmetry. The results still cannot identify a causal precision-only effect or a weight-level mechanism. One training seed does not measure training variability.

**Fix/status:** Disclosed in publication. `colab/banking_quantization.py` specifies three seeds on a second model/task with BF16-GGUF and compressed conditions in one runtime. Pending GPU execution; not a repair of the original comparison.
