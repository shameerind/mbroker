"""Centralized constants and hyperparameters for the iSCSI model package."""

from __future__ import annotations

# ─── Topology ─────────────────────────────────────────────────────────────────
NUM_ISCSI_TARGETS = 4
NUM_MOUNT_PODS = 4
NUM_COMPUTE_PODS = 8
NUM_LUNS_PER_TARGET = 8

# ─── CVAE Anomaly Detector ────────────────────────────────────────────────────
CVAE_INPUT_DIM = 16              # iSCSI telemetry dimensions
CVAE_CONDITION_DIM = 6           # Ownership context dimensions
CVAE_LATENT_DIM = 10
CVAE_BETA = 0.5
CVAE_THRESHOLD_PERCENTILE = 99.0
CVAE_WEIGHTS_FILE = "cvae_weights.h5"
CVAE_THRESHOLD_FILE = "cvae_threshold.txt"

# iSCSI telemetry feature names
ISCSI_TELEMETRY_FEATURES = [
    "read_iops",
    "write_iops",
    "read_throughput_mbps",
    "write_throughput_mbps",
    "avg_latency_us",
    "p99_latency_us",
    "queue_depth",
    "scsi_error_count",
    "session_state",           # 0=active, 1=degraded, 2=failed
    "multipath_active_count",
    "retransmit_rate",
    "connection_timeout_count",
    "lun_ready_count",
    "copy_up_pending",
    "whiteout_count",
    "overlay_upper_usage_pct",
]

# Ownership context features (condition vector for CVAE)
OWNERSHIP_CONTEXT_FEATURES = [
    "override_uid_active",      # 0 or 1
    "owner_uid_mismatch",       # 0 or 1 (lower layer owner != current user)
    "mount_pod_id_norm",        # normalized pod identifier
    "lun_count_norm",           # normalized LUN count
    "selinux_enforcing",        # 0 or 1
    "capability_dac_override",  # 0 or 1 (CAP_DAC_OVERRIDE present)
]

# ─── MAPPO (Multi-Agent PPO) ─────────────────────────────────────────────────
# Mount Pod Agent
MOUNT_POD_STATE_DIM = 20
MOUNT_POD_ACTION_DIM = 8        # Continuous action dimensions

MOUNT_POD_ACTION_NAMES = [
    "iscsi_session_prefetch_rate",
    "lun_export_count",
    "multipath_weight_primary",
    "multipath_weight_secondary",
    "connection_pool_size",
    "queue_depth_limit",
    "readahead_kb",
    "cache_flush_interval_s",
]

# Compute Pod Agent (sandbox/overlay)
COMPUTE_POD_STATE_DIM = 22
COMPUTE_POD_ACTION_DIM = 7      # Continuous action dimensions

COMPUTE_POD_ACTION_NAMES = [
    "copy_up_batch_size",
    "overlay_gc_threshold",
    "metacopy_enabled",         # 0-1 continuous, thresholded to bool
    "redirect_dir_enabled",     # 0-1 continuous, thresholded to bool
    "whiteout_cleanup_rate",
    "sandbox_prealloc_count",
    "upper_layer_size_limit_gb",
]

# Shared MAPPO hyperparameters
MAPPO_GAMMA = 0.99
MAPPO_GAE_LAMBDA = 0.95
MAPPO_CLIP_EPS = 0.2
MAPPO_ENTROPY_COEF = 0.01
MAPPO_VALUE_COEF = 0.5
MAPPO_LEARNING_RATE = 3e-4
MAPPO_BATCH_SIZE = 256
MAPPO_EPOCHS_PER_UPDATE = 10
MAPPO_WEIGHTS_FILE_MOUNT = "mappo_mount_pod.pt"
MAPPO_WEIGHTS_FILE_COMPUTE = "mappo_compute_pod.pt"

# Shared reward weights
MAPPO_REWARD_WEIGHTS = {
    "e2e_latency": 0.30,
    "failure_rate": 0.25,
    "copy_up_efficiency": 0.20,
    "resource_utilization": 0.15,
    "permission_errors": 0.10,
}

# ─── Graph Attention Network ─────────────────────────────────────────────────
GAT_NODE_FEATURE_DIM = 12       # Per-node feature vector
GAT_EDGE_FEATURE_DIM = 4        # Per-edge feature vector
GAT_HIDDEN_DIM = 64
GAT_NUM_HEADS = 4
GAT_NUM_LAYERS = 3
GAT_OUTPUT_DIM = NUM_MOUNT_PODS  # Route to one of N mount pods
GAT_WEIGHTS_FILE = "gat_router.pt"

# Node types in the topology graph
NODE_TYPES = [
    "iscsi_target",
    "mount_pod",
    "shared_volume",
    "compute_pod",
    "overlay_sandbox",
]

# ─── World Model (Dreamer-style) ─────────────────────────────────────────────
WM_STATE_DIM = 30               # Deterministic state size
WM_STOCHASTIC_DIM = 20          # Stochastic state size
WM_ACTION_DIM = 7               # Same as COMPUTE_POD_ACTION_DIM
WM_HIDDEN_DIM = 200
WM_IMAGINATION_HORIZON = 15     # Steps to imagine ahead
WM_LEARNING_RATE = 6e-4
WM_WEIGHTS_FILE = "world_model.pt"

# World model sub-component weights
WM_RECON_WEIGHT = 1.0
WM_KL_WEIGHT = 0.1
WM_REWARD_WEIGHT = 1.0

# ─── Training Defaults ────────────────────────────────────────────────────────
DEFAULT_BATCH_SIZE = 64
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_REPLAY_CAPACITY = 200_000
DEFAULT_TRAINING_STEPS = 100_000
