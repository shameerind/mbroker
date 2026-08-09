"""AI-OMB iSCSI Model Package.

ML subsystems for predictive filesystem orchestration in iSCSI + overlayfs
environments with cross-pod shared volumes and override_uid sandboxing.

Components:
    - MAPPO: Multi-Agent PPO for mount pod + current pod coordination
    - CVAE: Conditional VAE for ownership-aware anomaly detection
    - GAT: Graph Attention Network for topology-aware routing
    - World Model: Dreamer-style dynamics model for sandbox planning
    - Inference Server: UNIX socket server for daemon integration
"""

from model_iscsi.config import *  # noqa: F401,F403
