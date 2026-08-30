#!/usr/bin/env bash
set -euo pipefail

# Top-level ML pipeline wrapper:
# 1) Run NFS data collection + training pipeline
# 2) Run iSCSI data collection + training pipeline

RUN_NFS=1
RUN_ISCSI=1

NFS_SNAPSHOTS=10000
NFS_DATA_DIR="data/nfs"
NFS_SAVE_DIR="weights/nfs"

ISCSI_SNAPSHOTS=10000
ISCSI_DATA_DIR="data/iscsi"
ISCSI_SAVE_DIR="weights/iscsi"

# iSCSI training knobs
ISCSI_CVAE_EPOCHS=100
ISCSI_CVAE_BATCH_SIZE=128
ISCSI_GAT_EPISODES=5000
ISCSI_WORLD_STEPS=50000
ISCSI_MAPPO_STEPS=200000

usage() {
    cat <<'EOF'
Usage:
  scripts/run_all_data_and_train.sh [options]

Pipeline control:
  --only-nfs                Run only the NFS pipeline
  --only-iscsi              Run only the iSCSI pipeline

NFS options:
  --nfs-snapshots N         NFS data snapshots (default: 10000)
  --nfs-data-dir DIR        NFS data directory (default: data/nfs)
  --nfs-save-dir DIR        NFS weights directory (default: weights/nfs)

iSCSI options:
  --iscsi-snapshots N       iSCSI data snapshots (default: 10000)
  --iscsi-data-dir DIR      iSCSI data directory (default: data/iscsi)
  --iscsi-save-dir DIR      iSCSI weights directory (default: weights/iscsi)
  --iscsi-cvae-epochs N     CVAE epochs (default: 100)
  --iscsi-cvae-batch-size N CVAE batch size (default: 128)
  --iscsi-gat-episodes N    GAT episodes (default: 5000)
  --iscsi-world-steps N     World model steps (default: 50000)
  --iscsi-mappo-steps N     MAPPO steps (default: 200000)

General:
  -h, --help                Show this help

Examples:
  scripts/run_all_data_and_train.sh
  scripts/run_all_data_and_train.sh --only-nfs --nfs-snapshots 2000
  scripts/run_all_data_and_train.sh --nfs-data-dir data/n --iscsi-data-dir data/i
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --only-nfs)
            RUN_NFS=1
            RUN_ISCSI=0
            shift
            ;;
        --only-iscsi)
            RUN_NFS=0
            RUN_ISCSI=1
            shift
            ;;
        --nfs-snapshots)
            NFS_SNAPSHOTS="$2"
            shift 2
            ;;
        --nfs-data-dir)
            NFS_DATA_DIR="$2"
            shift 2
            ;;
        --nfs-save-dir)
            NFS_SAVE_DIR="$2"
            shift 2
            ;;
        --iscsi-snapshots)
            ISCSI_SNAPSHOTS="$2"
            shift 2
            ;;
        --iscsi-data-dir)
            ISCSI_DATA_DIR="$2"
            shift 2
            ;;
        --iscsi-save-dir)
            ISCSI_SAVE_DIR="$2"
            shift 2
            ;;
        --iscsi-cvae-epochs)
            ISCSI_CVAE_EPOCHS="$2"
            shift 2
            ;;
        --iscsi-cvae-batch-size)
            ISCSI_CVAE_BATCH_SIZE="$2"
            shift 2
            ;;
        --iscsi-gat-episodes)
            ISCSI_GAT_EPISODES="$2"
            shift 2
            ;;
        --iscsi-world-steps)
            ISCSI_WORLD_STEPS="$2"
            shift 2
            ;;
        --iscsi-mappo-steps)
            ISCSI_MAPPO_STEPS="$2"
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

run_step() {
    local title="$1"
    shift
    echo
    echo "============================================================"
    echo "[WRAPPER] $title"
    echo "[CMD] $*"
    echo "============================================================"
    "$@"
}

if [[ "$RUN_NFS" -eq 1 ]]; then
    run_step "Run NFS pipeline" \
        "$ROOT_DIR/scripts/run_nfs_data_and_train.sh" \
        --snapshots "$NFS_SNAPSHOTS" \
        --data-dir "$NFS_DATA_DIR" \
        --save-dir "$NFS_SAVE_DIR"
fi

if [[ "$RUN_ISCSI" -eq 1 ]]; then
    run_step "Run iSCSI pipeline" \
        "$ROOT_DIR/scripts/run_iscsi_data_and_train.sh" \
        --snapshots "$ISCSI_SNAPSHOTS" \
        --data-dir "$ISCSI_DATA_DIR" \
        --save-dir "$ISCSI_SAVE_DIR" \
        --cvae-epochs "$ISCSI_CVAE_EPOCHS" \
        --cvae-batch-size "$ISCSI_CVAE_BATCH_SIZE" \
        --gat-episodes "$ISCSI_GAT_EPISODES" \
        --world-steps "$ISCSI_WORLD_STEPS" \
        --mappo-steps "$ISCSI_MAPPO_STEPS"
fi

echo

echo "All requested pipelines completed."
if [[ "$RUN_NFS" -eq 1 ]]; then
    echo "  NFS data:    $NFS_DATA_DIR"
    echo "  NFS weights: $NFS_SAVE_DIR"
fi
if [[ "$RUN_ISCSI" -eq 1 ]]; then
    echo "  iSCSI data:    $ISCSI_DATA_DIR"
    echo "  iSCSI weights: $ISCSI_SAVE_DIR"
fi
