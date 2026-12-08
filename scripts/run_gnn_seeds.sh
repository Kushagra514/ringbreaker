#!/usr/bin/env bash
# Re-run the GNN + hybrid pipeline for extra seeds (seed 7 is the original run in reports/).
# Each seed: ~5 min main GNN + ~10 min out-of-fold GNNs + hybrid LightGBMs, on one RTX 3050.
set -euo pipefail
RAW=${RAW:-data/raw/HI-Small_Trans.csv}
for seed in "$@"; do
  out=reports/seeds/s${seed}
  mkdir -p "$out"
  [ -f "$out/HI-Small_Trans.gnn.json" ] && { echo "seed $seed done, skipping"; continue; }
  systemd-run --user --scope -q -p MemoryMax=9G .venv/bin/ringbreaker gnn --raw "$RAW" --out "$out" --epochs 20 --seed "$seed"
done
echo ALL_SEEDS_DONE
