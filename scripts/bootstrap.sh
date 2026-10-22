#!/bin/bash
set -euo pipefail
cd /content/finetune-quantization
nvidia-smi > results/nvidia-smi.txt
python -m pip install -q 'transformers==4.57.1' 'peft==0.17.1' 'accelerate==1.10.1' 'bitsandbytes==0.48.1' datasets sentencepiece matplotlib pandas requests
if [ ! -d llama.cpp ]; then git clone --depth 1 https://github.com/ggml-org/llama.cpp.git; fi
cmake -S llama.cpp -B llama.cpp/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF
cmake --build llama.cpp/build --config Release -j 6 --target llama-server llama-quantize llama-bench
python -m pip install -q -r llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python -m pip freeze > results/pip-freeze.txt
git -C llama.cpp rev-parse HEAD > results/llama-revision.txt
python -u pipeline.py
