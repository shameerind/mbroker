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

# Per-node-type 12-dimensional feature definitions.
# Each node type uses the same vector length but different semantics.
# Indices correspond to GAT_NODE_FEATURE_DIM = 12.
GAT_NODE_FEATURES_BY_TYPE: dict = {
    "iscsi_target": [
        "read_iops",            # 0 – normalized read IOPS
        "write_iops",           # 1 – normalized write IOPS
        "read_latency",         # 2 – read latency (higher = worse)
        "write_latency",        # 3 – write latency
        "throughput",           # 4 – normalized throughput
        "scsi_errors",          # 5 – SCSI error rate (higher = worse)
        "queue_depth",          # 6 – queue depth utilization
        "active_paths",         # 7 – fraction of multipath paths active
        "path_failures",        # 8 – path failure rate
        "utilization",          # 9 – overall utilization
        "timeout_rate",         # 10 – session timeout rate
        "connection_health",    # 11 – health score [0=failed, 1=healthy]
    ],
    "mount_pod": [
        "mount_latency",        # 0 – NFS/iSCSI mount latency
        "mount_failures",       # 1 – mount failure rate
        "active_mounts",        # 2 – normalized active mount count
        "io_latency",           # 3 – I/O latency through mount
        "io_errors",            # 4 – I/O error rate
        "cpu_usage",            # 5 – CPU utilization
        "memory_usage",         # 6 – memory utilization
        "connection_pool_util", # 7 – connection pool utilization
        "queue_depth",          # 8 – I/O queue depth
        "cache_hit_ratio",      # 9 – read cache hit ratio
        "session_state",        # 10 – iSCSI session state (0=failed, 1=ok)
        "health_score",         # 11 – composite health score
    ],
    "shared_volume": [
        "read_iops",            # 0
        "write_iops",           # 1
        "read_throughput",      # 2
        "write_throughput",     # 3
        "io_latency",           # 4
        "capacity_used",        # 5 – fraction of capacity used
        "io_errors",            # 6
        "queue_depth",          # 7
        "snapshot_overhead",    # 8
        "lun_ready",            # 9 – fraction of LUNs ready
        "multipath_active",     # 10
        "health_score",         # 11
    ],
    "compute_pod": [
        "cpu_usage",            # 0
        "memory_usage",         # 1
        "io_wait",              # 2 – % time in I/O wait
        "sandbox_count",        # 3 – normalized active sandbox count
        "copy_up_pending",      # 4 – normalized copy-up queue depth
        "copy_up_rate",         # 5 – copy-up throughput
        "copy_up_failures",     # 6 – copy-up failure rate
        "upper_layer_usage",    # 7 – OverlayFS upper layer fill %
        "whiteout_count",       # 8 – normalized whiteout count
        "eperm_rate",           # 9 – EPERM rate from override_uid
        "sandbox_latency",      # 10 – sandbox creation latency
        "health_score",         # 11
    ],
    "overlay_sandbox": [
        "creation_latency",     # 0 – sandbox creation time
        "io_latency",           # 1 – overlay I/O latency
        "copy_up_overhead",     # 2 – copy-up cost fraction
        "upper_layer_usage",    # 3 – upper layer fill %
        "lower_layer_reads",    # 4 – fraction reads hitting lower layer
        "eperm_rate",           # 5 – EPERM events per second
        "selinux_denials",      # 6 – SELinux denial rate
        "metadata_ops",         # 7 – metadata op rate
        "whiteout_overhead",    # 8 – whiteout processing cost
        "memory_pressure",      # 9
        "cpu_io_wait",          # 10
        "health_score",         # 11
    ],
}

# Edge feature definitions (shared across all edge types).
# 4-dimensional: [network_latency, connection_count, bandwidth, dependency_strength]
GAT_EDGE_FEATURE_NAMES = [
    "network_latency",      # 0 – normalized round-trip latency
    "connection_count",     # 1 – normalized active connections
    "bandwidth",            # 2 – normalized available bandwidth
    "dependency_strength",  # 3 – strength of dependency (1.0 = hard dependency)
]

# Cascade failure propagation weights between adjacent node types.
# Used during synthetic training-data generation to propagate upstream
# health degradation realistically through the topology.
GAT_CASCADE_WEIGHTS = {
    ("iscsi_target", "mount_pod"):    0.80,  # iSCSI degradation → mount pod
    ("mount_pod", "shared_volume"):   0.65,
    ("shared_volume", "compute_pod"): 0.58,
    ("compute_pod", "overlay_sandbox"): 0.72,
}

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
