#!/usr/bin/env bash
set -euo pipefail

# End-to-end NFS ML pipeline:
# 1) Collect telemetry data
# 2) Train predictor
# 3) Train VAE
# 4) Train DQN
# 5) Train server selector

SNAPSHOTS=10000
DATA_DIR="data"
SAVE_DIR="weights"

usage() {
    cat <<'EOF'
Usage:
  scripts/run_nfs_data_and_train.sh [options]

Options:
  --snapshots N   Number of data snapshots for collect_data (default: 10000)
  --data-dir DIR  Output/input data directory (default: data)
  --save-dir DIR  Model output directory (default: weights)
  -h, --help      Show this help

Example:
  scripts/run_nfs_data_and_train.sh --snapshots 2000 --data-dir data --save-dir weights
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

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR_ABS="$ROOT_DIR/$DATA_DIR"
SAVE_DIR_ABS="$ROOT_DIR/$SAVE_DIR"

mkdir -p "$DATA_DIR_ABS" "$SAVE_DIR_ABS"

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

run_step "Collect NFS data" \
    env PYTHONPATH="$ROOT_DIR" python3 -m model.collect_data \
    --output-dir "$DATA_DIR_ABS" \
    --snapshots "$SNAPSHOTS"

run_train_in_save_dir() {
    local title="$1"
    shift
    echo
    echo "============================================================"
    echo "[PIPELINE] $title"
    echo "[CMD] (cd $SAVE_DIR_ABS && PYTHONPATH=$ROOT_DIR python3 $*)"
    echo "============================================================"
    (
        cd "$SAVE_DIR_ABS"
        env PYTHONPATH="$ROOT_DIR" python3 "$@"
    )
}

run_train_in_save_dir "Train predictor" -m model.train --data-dir "$DATA_DIR_ABS"
run_train_in_save_dir "Train VAE" -m model.run_vae --data-dir "$DATA_DIR_ABS"
run_train_in_save_dir "Train DQN" -m model.run_dqn --data-dir "$DATA_DIR_ABS"
run_train_in_save_dir "Train server selector" -m model.run_server_selector --data-dir "$DATA_DIR_ABS"

echo

echo "Pipeline complete. Outputs:"
echo "  Data dir:    $DATA_DIR_ABS"
echo "  Weights dir: $SAVE_DIR_ABS"
