#!/bin/bash
# The VM snapshotter atomically replaces results.tar.gz every 45 seconds.
# Reading it avoids interrupting GPU work or relying on the notebook websocket.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
bash scripts/pull_snapshot.sh
