"""Simulated environments for iSCSI + overlayfs + override_uid training.

Provides synthetic environments matching the new architecture:
    - iSCSI Target → Mount Pod → Shared Volume → Compute Pod → Overlay Sandbox

Environments produce realistic telemetry and reward signals for:
    - MAPPO agent training (two-pod coordination)
    - World model training (dynamics learning)
    - CVAE training (anomaly detection data generation)
    - GAT training (topology routing)
"""

from __future__ import annotations

import random
from typing import Tuple

import numpy as np

from model_iscsi.config import (
    COMPUTE_POD_ACTION_DIM,
    COMPUTE_POD_STATE_DIM,
    CVAE_CONDITION_DIM,
    CVAE_INPUT_DIM,
    GAT_EDGE_FEATURE_DIM,
    GAT_NODE_FEATURE_DIM,
    MAPPO_REWARD_WEIGHTS,
    MOUNT_POD_ACTION_DIM,
    MOUNT_POD_STATE_DIM,
    NUM_COMPUTE_PODS,
    NUM_ISCSI_TARGETS,
    NUM_MOUNT_PODS,
)


class ISCSIMountPodEnv:
    """Simulated iSCSI mount pod environment.

    Models iSCSI session management, LUN export, multipath configuration,
    and the resulting performance metrics.

    State vector (20 dims):
        [0:4]   iSCSI session states (per-target: 0=healthy, 1=degraded)
        [4:8]   LUN queue depths (per-target, normalized)
        [8:12]  Multipath active path counts (normalized)
        [12:16] Read/write IOPS (normalized)
        [16:18] Cache hit ratio, flush pending count
        [18:20] Connection pool utilization, error rate
    """

    state_dim: int = MOUNT_POD_STATE_DIM
    action_dim: int = MOUNT_POD_ACTION_DIM

    def __init__(self) -> None:
        self.state = np.zeros(self.state_dim, dtype=np.float32)
        self._step_count = 0

    def reset(self) -> np.ndarray:
        """Reset to randomized healthy initial state."""
        self._step_count = 0
        self.state = np.zeros(self.state_dim, dtype=np.float32)

        # iSCSI sessions: mostly healthy
        self.state[0:4] = np.random.rand(4) * 0.2
        # Queue depths: moderate
        self.state[4:8] = np.random.rand(4) * 0.4
        # Multipath: mostly all paths active
        self.state[8:12] = 0.8 + np.random.rand(4) * 0.2
        # IOPS
        self.state[12:16] = np.random.rand(4) * 0.5
        # Cache, flush
        self.state[16] = 0.7 + np.random.rand() * 0.3
        self.state[17] = np.random.rand() * 0.2
        # Pool util, error rate
        self.state[18] = np.random.rand() * 0.6
        self.state[19] = np.random.rand() * 0.05

        return self.state.copy()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """Execute mount pod action.

        Action vector (8 continuous in [-1, 1]):
            0: iscsi_session_prefetch_rate adjustment
            1: lun_export_count adjustment
            2: multipath_weight_primary adjustment
            3: multipath_weight_secondary adjustment
            4: connection_pool_size adjustment
            5: queue_depth_limit adjustment
            6: readahead_kb adjustment
            7: cache_flush_interval adjustment

        Returns:
            (next_state, reward, done, info).
        """
        self._step_count += 1
        action = np.clip(action, -1.0, 1.0)

        # Simulate action effects on iSCSI subsystem
        # Prefetch rate affects queue depth and IOPS
        self.state[4:8] += action[0] * 0.05 * np.random.rand(4)
        self.state[12:16] += action[0] * 0.03

        # Pool size affects utilization
        self.state[18] += action[4] * 0.02

        # Queue depth limit affects latency
        self.state[4:8] = np.clip(self.state[4:8] + action[5] * 0.03, 0, 1)

        # Cache flush interval affects hit ratio
        self.state[16] = np.clip(self.state[16] - action[7] * 0.01, 0, 1)

        # Random degradation events
        if random.random() < 0.02:
            # iSCSI path failure
            target = random.randint(0, 3)
            self.state[target] = min(self.state[target] + 0.3, 1.0)
            self.state[8 + target] = max(self.state[8 + target] - 0.3, 0.0)

        # Error rate evolves
        self.state[19] = np.clip(
            self.state[19] + 0.01 * (self.state[0:4].mean() - 0.3) + np.random.randn() * 0.005,
            0, 1
        )

        # Clip all state
        self.state = np.clip(self.state, 0.0, 1.0)

        # Compute reward
        latency_proxy = self.state[4:8].mean() + self.state[0:4].mean() * 0.5
        error_penalty = self.state[19] * 3.0
        efficiency = self.state[16]  # cache hit ratio
        reward = 1.0 - latency_proxy - error_penalty + efficiency * 0.5

        done = self._step_count >= 500
        info = {"latency_proxy": latency_proxy, "error_rate": self.state[19]}

        return self.state.copy(), reward, done, info


class OverlaySandboxEnv:
    """Simulated compute pod overlay sandbox environment.

    Models sandbox creation with overlayfs over a shared iSCSI volume
    using override_uid. Simulates copy-up behavior, permission handling,
    and the resulting performance.

    State vector (22 dims):
        [0:4]   Shared volume health (from mount pod, observed)
        [4:8]   Copy-up metrics (pending, rate, failed, retried)
        [8:12]  Overlay state (upper_size, whiteout_count, redirect_dir, metacopy)
        [12:16] Permission metrics (EPERM_rate, uid_mismatch, selinux_deny, cap_override)
        [16:20] Sandbox performance (creation_latency, io_latency, throughput, queue)
        [20:22] Resource usage (memory_pressure, cpu_io_wait)
    """

    state_dim: int = COMPUTE_POD_STATE_DIM
    action_dim: int = COMPUTE_POD_ACTION_DIM

    def __init__(self) -> None:
        self.state = np.zeros(self.state_dim, dtype=np.float32)
        self._step_count = 0
        self._override_uid_active = True

    def reset(self) -> np.ndarray:
        """Reset to initial sandbox state."""
        self._step_count = 0
        self.state = np.zeros(self.state_dim, dtype=np.float32)

        # Shared volume health: good
        self.state[0:4] = 0.8 + np.random.rand(4) * 0.2
        # Copy-up: low initial load
        self.state[4] = np.random.rand() * 0.1   # pending
        self.state[5] = np.random.rand() * 0.3   # rate
        self.state[6] = 0.0                       # failed
        self.state[7] = 0.0                       # retried
        # Overlay state
        self.state[8] = np.random.rand() * 0.1   # upper_size
        self.state[9] = 0.0                       # whiteout_count
        self.state[10] = 1.0                      # redirect_dir enabled
        self.state[11] = 1.0                      # metacopy enabled
        # Permission metrics (override_uid scenario)
        self.state[12] = np.random.rand() * 0.05  # EPERM rate
        self.state[13] = 1.0                       # uid_mismatch (always in this arch)
        self.state[14] = np.random.rand() * 0.1   # selinux denials
        self.state[15] = 1.0                       # cap_dac_override present
        # Performance
        self.state[16:20] = np.random.rand(4) * 0.3
        # Resource
        self.state[20:22] = np.random.rand(2) * 0.2

        return self.state.copy()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        """Execute compute pod sandbox action.

        Action vector (7 continuous in [-1, 1]):
            0: copy_up_batch_size adjustment
            1: overlay_gc_threshold adjustment
            2: metacopy_enabled (>0 = enable)
            3: redirect_dir_enabled (>0 = enable)
            4: whiteout_cleanup_rate adjustment
            5: sandbox_prealloc_count adjustment
            6: upper_layer_size_limit adjustment

        Returns:
            (next_state, reward, done, info).
        """
        self._step_count += 1
        action = np.clip(action, -1.0, 1.0)

        # Copy-up batch size affects pending and latency
        batch_effect = action[0] * 0.05
        self.state[4] = np.clip(self.state[4] - batch_effect, 0, 1)
        self.state[5] = np.clip(self.state[5] + abs(batch_effect) * 0.5, 0, 1)

        # GC threshold affects upper layer size
        self.state[8] = np.clip(self.state[8] - action[1] * 0.02, 0, 1)

        # Metacopy/redirect_dir toggles
        self.state[11] = 1.0 if action[2] > 0 else 0.0
        self.state[10] = 1.0 if action[3] > 0 else 0.0

        # Whiteout cleanup
        self.state[9] = np.clip(self.state[9] - action[4] * 0.03, 0, 1)

        # Sandbox preallocation drives upper-layer usage growth.
        # A large prealloc_count accelerates upper-layer fill — this is the
        # Dreamer World Model training signal for delayed ENOSPC prediction:
        # the immediate reward of preallocation looks positive, but the
        # upper layer fills over subsequent steps and causes copy-up failures.
        prealloc_pressure = max(0.0, action[5]) * 0.04
        self.state[8] = np.clip(self.state[8] + prealloc_pressure, 0, 1)

        # upper_layer_size_limit action: raising the limit relieves pressure now
        # but allows the layer to grow larger before GC triggers.
        self.state[8] = np.clip(self.state[8] - action[6] * 0.01, 0, 1)

        # Natural evolution
        # Copy-up failures increase with uid mismatch when metacopy is off
        if self.state[11] < 0.5 and self._override_uid_active:
            self.state[6] = np.clip(self.state[6] + 0.02 * np.random.rand(), 0, 1)
            self.state[12] = np.clip(self.state[12] + 0.01, 0, 1)

        # Upper layer grows naturally as sandboxes write (copy-up)
        natural_growth = self.state[5] * 0.01 + self.state[4] * 0.005
        self.state[8] = np.clip(self.state[8] + natural_growth, 0, 1)

        # ── Delayed ENOSPC cascade ────────────────────────────────────────────
        # When upper_layer_usage (state[8]) exceeds the GC threshold, copy-up
        # starts failing.  This is the delayed-reward scenario the Dreamer
        # World Model must learn to anticipate: an action that looked safe
        # immediately causes ENOSPC several steps later.
        gc_threshold = 0.80 + action[1] * 0.10   # GC threshold action modulates it
        if self.state[8] > gc_threshold:
            overflow = self.state[8] - gc_threshold
            self.state[6] = np.clip(self.state[6] + overflow * 0.8, 0, 1)   # copy_up_failures ↑
            self.state[12] = np.clip(self.state[12] + overflow * 0.5, 0, 1)  # EPERM rate ↑
            # Full: 100% upper layer → hard failure (ENOSPC)
            if self.state[8] > 0.98:
                self.state[6] = 1.0
                self.state[12] = 1.0

        # Shared volume degradation events
        if random.random() < 0.03:
            degraded_idx = random.randint(0, 3)
            self.state[degraded_idx] = max(self.state[degraded_idx] - 0.2, 0.0)
            # Cascade: shared volume degradation → copy-up failures
            self.state[6] = np.clip(self.state[6] + 0.1, 0, 1)

        # Performance evolves based on state
        copy_up_overhead = self.state[4] * 0.3 + self.state[6] * 0.5
        self.state[16] = np.clip(0.2 + copy_up_overhead + np.random.randn() * 0.05, 0, 1)
        self.state[17] = np.clip(self.state[17] + (self.state[8] - 0.5) * 0.01, 0, 1)

        # Resource pressure
        self.state[20] = np.clip(self.state[20] + self.state[4] * 0.01, 0, 1)

        self.state = np.clip(self.state, 0.0, 1.0)

        # Compute reward
        w = MAPPO_REWARD_WEIGHTS
        e2e_latency = self.state[16]
        failure_rate = self.state[6]
        copy_up_eff = 1.0 - self.state[4]  # low pending = good
        resource_util = 1.0 - self.state[20]
        perm_errors = self.state[12]

        reward = (
            w["e2e_latency"] * (1.0 - e2e_latency)
            + w["failure_rate"] * (1.0 - failure_rate)
            + w["copy_up_efficiency"] * copy_up_eff
            + w["resource_utilization"] * resource_util
            + w["permission_errors"] * (1.0 - perm_errors)
        )

        done = self._step_count >= 500
        info = {
            "e2e_latency": e2e_latency,
            "failure_rate": failure_rate,
            "perm_errors": perm_errors,
        }

        return self.state.copy(), reward, done, info


class MultiPodEnv:
    """Combined two-pod environment for MAPPO training.

    Wraps ISCSIMountPodEnv and OverlaySandboxEnv with shared reward
    and cross-pod state observation.
    """

    def __init__(self) -> None:
        self.mount_env = ISCSIMountPodEnv()
        self.sandbox_env = OverlaySandboxEnv()

    def reset(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Reset both environments.

        Returns:
            (mount_state, compute_state, joint_state).
        """
        ms = self.mount_env.reset()
        cs = self.sandbox_env.reset()
        # Cross-pollinate: sandbox observes mount pod health
        cs[0:4] = 1.0 - ms[0:4]  # Convert degradation to health
        return ms, cs, np.concatenate([ms, cs])

    def step(
        self, mount_action: np.ndarray, compute_action: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, bool, dict]:
        """Step both environments with shared reward.

        Returns:
            (mount_state, compute_state, joint_state, shared_reward, done, info).
        """
        ms, mr, md, mi = self.mount_env.step(mount_action)
        cs, cr, cd, ci = self.sandbox_env.step(compute_action)

        # Cross-pod coupling: mount pod health affects sandbox
        cs[0:4] = 1.0 - ms[0:4]

        # Shared reward: weighted combination of both rewards
        shared_reward = 0.4 * mr + 0.6 * cr

        done = md or cd
        joint_state = np.concatenate([ms, cs])

        info = {**mi, **ci, "mount_reward": mr, "compute_reward": cr}
        return ms, cs, joint_state, shared_reward, done, info


def generate_cvae_training_data(
    num_samples: int = 10000, anomaly_ratio: float = 0.05
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic iSCSI telemetry with ownership context for CVAE training.

    Returns:
        (telemetry, conditions, labels) where labels=1 for anomalous samples.
    """
    n_normal = int(num_samples * (1 - anomaly_ratio))
    n_anomaly = num_samples - n_normal

    # Normal telemetry
    normal_telemetry = np.random.randn(n_normal, CVAE_INPUT_DIM).astype(np.float32) * 0.3
    normal_telemetry[:, 0:4] += 0.5   # Baseline IOPS
    normal_telemetry[:, 6] += 0.4     # Baseline queue depth
    normal_telemetry = np.clip(normal_telemetry, 0, 1)

    # Anomalous telemetry (high latency, errors, queue depth)
    anomaly_telemetry = np.random.randn(n_anomaly, CVAE_INPUT_DIM).astype(np.float32) * 0.3
    anomaly_telemetry[:, 4:6] += 0.8   # High latency
    anomaly_telemetry[:, 7] += 0.7     # High SCSI errors
    anomaly_telemetry[:, 6] += 0.9     # High queue depth
    anomaly_telemetry[:, 13] += 0.6    # High copy-up pending
    anomaly_telemetry = np.clip(anomaly_telemetry, 0, 1)

    telemetry = np.vstack([normal_telemetry, anomaly_telemetry])

    # Conditions: ownership context
    conditions = np.zeros((num_samples, CVAE_CONDITION_DIM), dtype=np.float32)
    # override_uid_active: 80% of samples
    conditions[:, 0] = (np.random.rand(num_samples) > 0.2).astype(np.float32)
    # owner_uid_mismatch: correlated with override_uid
    conditions[:, 1] = conditions[:, 0] * (np.random.rand(num_samples) > 0.3).astype(np.float32)
    # mount_pod_id: uniform
    conditions[:, 2] = np.random.rand(num_samples)
    # lun_count: moderate
    conditions[:, 3] = np.random.rand(num_samples) * 0.5 + 0.2
    # selinux: mostly enforcing
    conditions[:, 4] = (np.random.rand(num_samples) > 0.1).astype(np.float32)
    # capability: mostly present
    conditions[:, 5] = (np.random.rand(num_samples) > 0.2).astype(np.float32)

    labels = np.zeros(num_samples, dtype=np.float32)
    labels[n_normal:] = 1.0

    # Shuffle
    perm = np.random.permutation(num_samples)
    return telemetry[perm], conditions[perm], labels[perm]


def generate_topology_features(
    num_targets: int = NUM_ISCSI_TARGETS,
    num_mount_pods: int = NUM_MOUNT_PODS,
    num_compute_pods: int = NUM_COMPUTE_PODS,
    inject_cascade: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate realistic per-node-type features for GAT training.

    Each node has a 12-dimensional feature vector whose semantics match
    the domain-specific definitions in config.GAT_NODE_FEATURES_BY_TYPE:

    iSCSI target (12):  read_iops, write_iops, read_latency, write_latency,
                        throughput, scsi_errors, queue_depth, active_paths,
                        path_failures, utilization, timeout_rate,
                        connection_health
    Mount pod (12):     mount_latency, mount_failures, active_mounts,
                        io_latency, io_errors, cpu_usage, memory_usage,
                        connection_pool_util, queue_depth, cache_hit_ratio,
                        session_state, health_score
    Shared volume (12): read_iops, write_iops, read_throughput,
                        write_throughput, io_latency, capacity_used,
                        io_errors, queue_depth, snapshot_overhead,
                        lun_ready, multipath_active, health_score
    Compute pod (12):   cpu_usage, memory_usage, io_wait, sandbox_count,
                        copy_up_pending, copy_up_rate, copy_up_failures,
                        upper_layer_usage, whiteout_count, eperm_rate,
                        sandbox_latency, health_score
    Overlay sandbox (12): creation_latency, io_latency, copy_up_overhead,
                          upper_layer_usage, lower_layer_reads, eperm_rate,
                          selinux_denials, metadata_ops, whiteout_overhead,
                          memory_pressure, cpu_io_wait, health_score

    Edge features (4):  network_latency, connection_count, bandwidth,
                        dependency_strength

    When ``inject_cascade=True`` (training default), a random iSCSI target
    is occasionally degraded and its health signal is propagated downstream
    through the topology using the weights in config.GAT_CASCADE_WEIGHTS.
    This teaches the GAT to associate upstream degradation with downstream
    failure probability — the core routing-score and cascade-prediction tasks.

    Returns:
        node_features: (num_nodes, 12) float32 array, ordered
            [targets | mount_pods | shared_volumes | compute_pods].
        edge_features: (num_edges, 4) float32 array.
    """
    num_shared_vols = num_mount_pods
    # Note: overlay sandboxes are ephemeral; they are represented as
    # downstream leaves of compute pods but omitted from the static graph
    # to keep the adjacency matrix stable during training.
    num_nodes = num_targets + num_mount_pods + num_shared_vols + num_compute_pods

    node_features = np.zeros((num_nodes, GAT_NODE_FEATURE_DIM), dtype=np.float32)

    # ── iSCSI targets ────────────────────────────────────────────────────────
    # Indices: 0 .. num_targets-1
    # [read_iops, write_iops, read_lat, write_lat, throughput,
    #  scsi_errors, queue_depth, active_paths, path_failures,
    #  utilization, timeout_rate, connection_health]
    t = node_features[:num_targets]
    t[:, 0] = np.random.rand(num_targets) * 0.6 + 0.2   # read_iops
    t[:, 1] = np.random.rand(num_targets) * 0.5 + 0.1   # write_iops
    t[:, 2] = np.random.rand(num_targets) * 0.3          # read_latency (low=good)
    t[:, 3] = np.random.rand(num_targets) * 0.3          # write_latency
    t[:, 4] = np.random.rand(num_targets) * 0.5 + 0.3   # throughput
    t[:, 5] = np.random.rand(num_targets) * 0.05         # scsi_errors (normally low)
    t[:, 6] = np.random.rand(num_targets) * 0.4 + 0.1   # queue_depth
    t[:, 7] = np.ones(num_targets) * 0.9 + np.random.rand(num_targets) * 0.1  # active_paths
    t[:, 8] = np.random.rand(num_targets) * 0.02         # path_failures
    t[:, 9] = np.random.rand(num_targets) * 0.5 + 0.2   # utilization
    t[:, 10] = np.random.rand(num_targets) * 0.01        # timeout_rate
    t[:, 11] = 1.0 - (t[:, 2] * 0.4 + t[:, 5] * 0.6)  # connection_health

    # ── Mount pods ───────────────────────────────────────────────────────────
    # Indices: num_targets .. num_targets+num_mount_pods-1
    # [mount_latency, mount_failures, active_mounts, io_latency, io_errors,
    #  cpu_usage, memory_usage, connection_pool_util, queue_depth,
    #  cache_hit_ratio, session_state, health_score]
    mp_start = num_targets
    mp_end = mp_start + num_mount_pods
    m = node_features[mp_start:mp_end]
    m[:, 0] = np.random.rand(num_mount_pods) * 0.2       # mount_latency
    m[:, 1] = np.random.rand(num_mount_pods) * 0.05      # mount_failures
    m[:, 2] = np.random.rand(num_mount_pods) * 0.6 + 0.2  # active_mounts
    m[:, 3] = np.random.rand(num_mount_pods) * 0.2       # io_latency
    m[:, 4] = np.random.rand(num_mount_pods) * 0.05      # io_errors
    m[:, 5] = np.random.rand(num_mount_pods) * 0.5 + 0.1  # cpu_usage
    m[:, 6] = np.random.rand(num_mount_pods) * 0.5 + 0.1  # memory_usage
    m[:, 7] = np.random.rand(num_mount_pods) * 0.6 + 0.1  # connection_pool_util
    m[:, 8] = np.random.rand(num_mount_pods) * 0.4       # queue_depth
    m[:, 9] = np.random.rand(num_mount_pods) * 0.3 + 0.6  # cache_hit_ratio
    m[:, 10] = np.ones(num_mount_pods)                   # session_state (ok)
    m[:, 11] = 1.0 - (m[:, 0] * 0.3 + m[:, 1] * 0.4 + m[:, 4] * 0.3)  # health_score

    # ── Shared volumes ────────────────────────────────────────────────────────
    # Indices: mp_end .. mp_end+num_shared_vols-1
    # [read_iops, write_iops, read_throughput, write_throughput, io_latency,
    #  capacity_used, io_errors, queue_depth, snapshot_overhead, lun_ready,
    #  multipath_active, health_score]
    sv_start = mp_end
    sv_end = sv_start + num_shared_vols
    v = node_features[sv_start:sv_end]
    v[:, 0] = np.random.rand(num_shared_vols) * 0.6 + 0.2
    v[:, 1] = np.random.rand(num_shared_vols) * 0.5 + 0.1
    v[:, 2] = np.random.rand(num_shared_vols) * 0.5 + 0.3
    v[:, 3] = np.random.rand(num_shared_vols) * 0.4 + 0.2
    v[:, 4] = np.random.rand(num_shared_vols) * 0.2
    v[:, 5] = np.random.rand(num_shared_vols) * 0.5 + 0.2   # capacity_used
    v[:, 6] = np.random.rand(num_shared_vols) * 0.05
    v[:, 7] = np.random.rand(num_shared_vols) * 0.4
    v[:, 8] = np.random.rand(num_shared_vols) * 0.1
    v[:, 9] = np.ones(num_shared_vols) * 0.95
    v[:, 10] = np.ones(num_shared_vols) * 0.9
    v[:, 11] = 1.0 - (v[:, 4] * 0.4 + v[:, 6] * 0.4 + v[:, 5] * 0.2)

    # ── Compute pods ──────────────────────────────────────────────────────────
    # Indices: sv_end .. sv_end+num_compute_pods-1
    # [cpu_usage, memory_usage, io_wait, sandbox_count, copy_up_pending,
    #  copy_up_rate, copy_up_failures, upper_layer_usage, whiteout_count,
    #  eperm_rate, sandbox_latency, health_score]
    cp_start = sv_end
    c = node_features[cp_start:]
    c[:, 0] = np.random.rand(num_compute_pods) * 0.5 + 0.1
    c[:, 1] = np.random.rand(num_compute_pods) * 0.5 + 0.1
    c[:, 2] = np.random.rand(num_compute_pods) * 0.2        # io_wait
    c[:, 3] = np.random.rand(num_compute_pods) * 0.5 + 0.1  # sandbox_count
    c[:, 4] = np.random.rand(num_compute_pods) * 0.2        # copy_up_pending
    c[:, 5] = np.random.rand(num_compute_pods) * 0.5 + 0.2  # copy_up_rate
    c[:, 6] = np.random.rand(num_compute_pods) * 0.05       # copy_up_failures
    c[:, 7] = np.random.rand(num_compute_pods) * 0.4 + 0.2  # upper_layer_usage
    c[:, 8] = np.random.rand(num_compute_pods) * 0.1        # whiteout_count
    c[:, 9] = np.random.rand(num_compute_pods) * 0.05       # eperm_rate
    c[:, 10] = np.random.rand(num_compute_pods) * 0.2       # sandbox_latency
    c[:, 11] = 1.0 - (c[:, 2] * 0.3 + c[:, 6] * 0.4 + c[:, 9] * 0.3)

    # ── Cascade failure injection ─────────────────────────────────────────────
    # With probability 0.3, degrade a random iSCSI target and propagate the
    # signal downstream through the topology.  This trains the GAT to:
    #  1. Identify healthy vs. degraded paths for routing-score computation.
    #  2. Learn cascade failure propagation probabilities.
    if inject_cascade and random.random() < 0.30:
        bad_target = random.randint(0, num_targets - 1)
        severity = random.uniform(0.4, 1.0)  # how bad the degradation is

        # iSCSI target degradation
        node_features[bad_target, 2] += severity * 0.7    # read_latency ↑
        node_features[bad_target, 5] += severity * 0.8    # scsi_errors ↑
        node_features[bad_target, 6] += severity * 0.5    # queue_depth ↑
        node_features[bad_target, 7] -= severity * 0.6    # active_paths ↓
        node_features[bad_target, 10] += severity * 0.4   # timeout_rate ↑
        node_features[bad_target, 11] -= severity * 0.9   # connection_health ↓

        # Cascade: mount pods served by this target (each target → all mount pods
        # in the simplified all-to-all topology used during training)
        mp_severity = severity * 0.80   # GAT_CASCADE_WEIGHTS["iscsi_target","mount_pod"]
        for mp_idx in range(mp_start, mp_end):
            node_features[mp_idx, 0] += mp_severity * 0.5   # mount_latency ↑
            node_features[mp_idx, 1] += mp_severity * 0.4   # mount_failures ↑
            node_features[mp_idx, 10] -= mp_severity * 0.7  # session_state ↓
            node_features[mp_idx, 11] -= mp_severity * 0.8  # health_score ↓

        sv_severity = mp_severity * 0.65  # → shared volume
        for sv_idx in range(sv_start, sv_end):
            node_features[sv_idx, 4] += sv_severity * 0.5   # io_latency ↑
            node_features[sv_idx, 6] += sv_severity * 0.4   # io_errors ↑
            node_features[sv_idx, 11] -= sv_severity * 0.7

        cp_severity = sv_severity * 0.58  # → compute pods
        for cp_idx in range(cp_start, num_nodes):
            node_features[cp_idx, 2] += cp_severity * 0.6   # io_wait ↑
            node_features[cp_idx, 6] += cp_severity * 0.5   # copy_up_failures ↑
            node_features[cp_idx, 10] += cp_severity * 0.7  # sandbox_latency ↑
            node_features[cp_idx, 11] -= cp_severity * 0.72

    node_features = np.clip(node_features, 0.0, 1.0)

    # ── Edge features ─────────────────────────────────────────────────────────
    # [network_latency, connection_count, bandwidth, dependency_strength]
    # Counts: target→mount (all-to-all), mount→vol (1:1), vol→compute (1:N)
    num_edges = (
        num_targets * num_mount_pods          # iSCSI target → mount pod
        + num_mount_pods                       # mount pod → shared volume
        + num_mount_pods * num_compute_pods    # shared volume → compute pod
    )
    num_edges *= 2  # bidirectional

    edge_features = np.zeros((num_edges, GAT_EDGE_FEATURE_DIM), dtype=np.float32)
    edge_features[:, 0] = np.random.rand(num_edges) * 0.3          # network_latency
    edge_features[:, 1] = np.random.rand(num_edges) * 0.6 + 0.2   # connection_count
    edge_features[:, 2] = np.random.rand(num_edges) * 0.5 + 0.4   # bandwidth
    edge_features[:, 3] = np.ones(num_edges)                        # dependency_strength

    # Hard dependencies carry dependency_strength = 1.0 (default above).
    # Edges to degraded targets get elevated latency and reduced bandwidth.
    if inject_cascade:
        for i in range(num_edges):
            edge_features[i, 0] = np.clip(
                edge_features[i, 0] + np.random.rand() * 0.1, 0, 1
            )

    return node_features, edge_features

