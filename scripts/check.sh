#!/bin/bash
source "${SETUP_SH:-$HOME/tools/setup.sh}"  # optional local environment setup
cd "$(dirname "${BASH_SOURCE[0]}")/.."
timeout -k 5s 40s colab exec -s finetune-quantization --timeout 25 -f scripts/status.py > results/latest_status.txt 2>&1
check_status=$?
if [ "$check_status" -eq 0 ]; then
  cat results/latest_status.txt
else
  echo "Control poll failed (exit $check_status); detached GPU work is unaffected. Details: results/latest_status.txt"
  tail -1 results/latest_status.txt
fi
