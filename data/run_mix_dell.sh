#!/usr/bin/env bash
# Run data/build_mix.py on the shared Dell without hurting its other services.
#   - memory: a systemd user scope with a hard cap; if exceeded, only this job is OOM-killed, not the other services
#   - CPU:    nice 19, so every service process wins the CPU (cgroup CPU control isn't delegated to users)
#   - disk:   ionice idle class, and all output under /home (separate disk from the root volume)
# Usage (inside tmux so it survives SSH disconnects):
#   tmux new -s mix 'bash data/run_mix_dell.sh --workers 40 2>&1 | tee -a mix_build.log'
# Extra args go straight to build_mix.py; defaults to the full build into ~/llmbook/data_cache/fineweb_mix.
set -euo pipefail
cd "$(dirname "$0")/.."
MEM_MAX="${MEM_MAX:-24G}"
exec systemd-run --user --scope --quiet -p MemoryMax="$MEM_MAX" -p MemorySwapMax=0 \
  nice -n 19 ionice -c3 \
  .venv/bin/python -u data/build_mix.py --config configs/data_mix.yaml --out data_cache/fineweb_mix "$@"
