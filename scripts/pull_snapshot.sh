#!/bin/bash
# Download the atomic archive produced by the detached VM snapshotter.
set -euo pipefail
source "${SETUP_SH:-$HOME/tools/setup.sh}"  # optional local environment setup
cd "$(dirname "${BASH_SOURCE[0]}")/.."
timeout -k 5s 45s colab download -s finetune-quantization /content/finetune-quantization/results.tar.gz results/snapshot.tar.gz
tar -tzf results/snapshot.tar.gz >/dev/null
tar -xzf results/snapshot.tar.gz
rm results/snapshot.tar.gz
"${PYTHON:-python}" - <<'PY'
import pathlib,json
r=pathlib.Path('results')
lines=(r/'run.log').read_text(errors='replace').replace('\r','\n').splitlines()
print('\n'.join([x for x in lines if x.strip()][-3:]))
print('Predictions:',sum(sum(1 for _ in p.open()) for p in r.glob('*_ag.jsonl'))+sum(sum(1 for _ in p.open()) for p in r.glob('*_gsm.jsonl')),'/12000; COMPLETE:',(r/'COMPLETE').exists())
PY
