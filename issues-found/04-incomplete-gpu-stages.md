# Completion checks could accept interrupted model saves

**What:** The pending replication script treated an adapter configuration or merged configuration file as a complete saved model. Configuration files can appear before weight writing finishes. Instructions also contained a non-executable placeholder cell.

**Evidence:** The initial `train` guard checked `adapter_config.json`; `merge` checked `config.json` even though evaluation required `MERGE_COMPLETE`.

**Impact:** Resuming an interrupted save could skip required work or fail later with incomplete weights. No GPU measurements were produced by this script.

**Fix/status:** Training and merge now skip only after explicit completion markers written after weights/tokenizer/metrics. Merge requires completed training and loads the original weights in BF16. Removed the placeholder. Python syntax and synthetic analysis checks pass in `colab/checks/analysis.json`; full GPU execution and installation compatibility remain untested. Version pins and feasibility pilots are specified; do not interpret estimates as measured runtime.

**Dependency correction:** Fetching the pinned llama.cpp requirement files exposed incompatible initial pins: its legacy converter requires NumPy 2.2.x, Transformers 4.57.6 and Protobuf below 5, while the umbrella file pins Torch 2.11 for Embedding Gemma. Updated shared pins to NumPy 2.2.6, Transformers 4.57.6 and Protobuf 4.25.8; install the checked-out GGUF package and legacy Qwen conversion dependencies with constraints. Retain Torch 2.8 for this Qwen experiment instead of installing unrelated Embedding Gemma requirements. Full GPU compatibility remains untested. Source checks are saved separately from synthetic statistical checks.
