#!/usr/bin/env bash
set -euo pipefail

# End-to-end iSCSI ML pipeline:
# 1) Collect telemetry data
# 2) Train CVAE
# 3) Train GAT
# 4) Train World Model
# 5) Train MAPPO

SNAPSHOTS=10000
DATA_DIR="data"
SAVE_DIR="weights"
CVAE_EPOCHS=100
CVAE_BATCH_SIZE=128
GAT_EPISODES=5000
WORLD_STEPS=50000
MAPPO_STEPS=200000

usage() {
    cat <<'EOF'
Usage:
  scripts/run_iscsi_data_and_train.sh [options]

Options:
  --snapshots N        Number of data snapshots for collect_data (default: 10000)
  --data-dir DIR       Output/input data directory (default: data)
  --save-dir DIR       Model output directory (default: weights)
  --cvae-epochs N      CVAE epochs (default: 100)
  --cvae-batch-size N  CVAE batch size (default: 128)
  --gat-episodes N     GAT training episodes (default: 5000)
  --world-steps N      World model train steps (default: 50000)
  --mappo-steps N      MAPPO train steps (default: 200000)
  -h, --help           Show this help

Example:
  scripts/run_iscsi_data_and_train.sh --snapshots 2000 --data-dir data --save-dir weights
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --snapshots)
            SNAPSHOTS="$2"
            shift 2
            ;;
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --save-dir)
            SAVE_DIR="$2"
            shift 2
            ;;
        --cvae-epochs)
            CVAE_EPOCHS="$2"
            shift 2
            ;;
        --cvae-batch-size)
            CVAE_BATCH_SIZE="$2"
            shift 2
            ;;
        --gat-episodes)
            GAT_EPISODES="$2"
            shift 2
            ;;
        --world-steps)
            WORLD_STEPS="$2"
            shift 2
            ;;
        --mappo-steps)
            MAPPO_STEPS="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            usage
            exit 1
            ;;
    esac
done

mkdir -p "$DATA_DIR" "$SAVE_DIR"

run_step() {
    local title="$1"
    shift
    echo
    echo "============================================================"
    echo "[PIPELINE] $title"
    echo "[CMD] $*"
    echo "============================================================"
    "$@"
}

run_step "Collect iSCSI data" \
    env PYTHONPATH=. python3 -m model_iscsi.collect_data \
    --output-dir "$DATA_DIR" \
    --snapshots "$SNAPSHOTS"

run_step "Train CVAE" \
    env PYTHONPATH=. python3 -m model_iscsi.train_cvae \
    --epochs "$CVAE_EPOCHS" \
    --batch-size "$CVAE_BATCH_SIZE" \
    --data-dir "$DATA_DIR" \
    --save-dir "$SAVE_DIR"

run_step "Train GAT" \
    env PYTHONPATH=. python3 -m model_iscsi.train_gat \
    --episodes "$GAT_EPISODES" \
    --data-dir "$DATA_DIR" \
    --save-dir "$SAVE_DIR"

run_step "Train World Model" \
    env PYTHONPATH=. python3 -m model_iscsi.train_world_model \
    --steps "$WORLD_STEPS" \
    --data-dir "$DATA_DIR" \
    --save-dir "$SAVE_DIR"

run_step "Train MAPPO" \
    env PYTHONPATH=. python3 -m model_iscsi.train_mappo \
    --steps "$MAPPO_STEPS" \
    --save-dir "$SAVE_DIR"

echo

echo "Pipeline complete. Outputs:"
echo "  Data dir:    $DATA_DIR"
echo "  Weights dir: $SAVE_DIR"
