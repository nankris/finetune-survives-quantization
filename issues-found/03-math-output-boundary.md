# Math scores mix correctness and available output length

**What:** A 256-token limit binds differently across conditions. The original GGUF worker read a legacy truncation flag rather than `stop_type`.

**Evidence:** `results/gguf_response_schema_probe.json`; `paired-error-audit/results/summary.json` and `math_items.jsonl`. At BF16, base/fine-tune boundary counts are 50/14; wrong boundary counts 39/10. The apparent +14 pp gain permits -5.5 to +19 pp when only wrong boundary answers may improve. The common nonboundary subset has 147 items and +0.68 pp [-2.04, 3.40].

**Impact:** Boundary counts do not prove truncation. The selected subset is not a causal correction. Saved outputs do not establish a math-skill gain.

**Fix/status:** Publish sensitivity assumptions and descriptive scores. Historical stop reasons cannot be recovered. Pending GPU guard uses 1,024 tokens and explicit stop reasons, budget permitting, on the new model/task. Bounds are not confidence intervals.
