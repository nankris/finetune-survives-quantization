#!/bin/bash
# The VM snapshotter atomically replaces results.tar.gz every 45 seconds.
# Reading it avoids interrupting GPU work or relying on the notebook websocket.
set -euo pipefail
cd /workspace/work/tig/049-finetune-survives-quantization
bash scripts/pull_snapshot.sh
