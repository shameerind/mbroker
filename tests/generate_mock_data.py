"""Generate realistic mock training data for all AI-OMB model components.

Creates synthetic NFS telemetry, mount activity sequences, and lifecycle
metrics that mirror production data distributions. Saves datasets as
compressed .npz files under tests/data/.

Usage:
    python -m tests.generate_mock_data
    python tests/generate_mock_data.py
"""

from __future__ import annotations

import os
import numpy as np

# ─── Output directory ─────────────────────────────────────────────────────────

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(DATA_DIR, exist_ok=True)


# ─── Predictor data (LSTM-Transformer) ────────────────────────────────────────

def generate_predictor_data(
    n_samples: int = 500,
    seq_len: int = 288,
    input_dim: int = 16,
    num_outputs: int = 20,
    seed: int = 42,
) -> dict:
    """Generate mock mount activity sequences for the LSTM-Transformer.

    Each sample is a 24-hour window (288 timesteps at 5-min intervals) of
    16-dimensional features representing mount activity patterns. Labels are
    binary vectors indicating which of 20 mount-policy pairs will be needed.

    Features (per timestep):
        0-3:   Mount request counts (total, read, write, metadata)
        4-7:   Latency percentiles (p50, p90, p95, p99)
        8-10:  Error counts (timeout, permission, stale)
        11-13: Storage metrics (used_gb, free_gb, inode_pct)
        14:    Active connections
        15:    Hour-of-day (cyclical, normalized 0-1)
    """
    rng = np.random.RandomState(seed)

    X = np.zeros((n_samples, seq_len, input_dim), dtype=np.float32)

    for i in range(n_samples):
        # Time-of-day pattern (diurnal cycle)
        hours = np.linspace(0, 24, seq_len)
        tod_norm = hours / 24.0

        # Simulate diurnal load pattern: peak at 10am and 2pm
        load_pattern = (
            0.3 * np.sin(2 * np.pi * hours / 24 - np.pi / 3)
            + 0.2 * np.sin(4 * np.pi * hours / 24)
            + 0.5
        )
        load_pattern = np.clip(load_pattern + rng.randn(seq_len) * 0.05, 0.1, 1.0)

        # Mount request counts (correlated with load)
        X[i, :, 0] = load_pattern * rng.uniform(50, 200) + rng.randn(seq_len) * 5
        X[i, :, 1] = X[i, :, 0] * rng.uniform(0.4, 0.6)     # reads
        X[i, :, 2] = X[i, :, 0] * rng.uniform(0.2, 0.4)     # writes
        X[i, :, 3] = X[i, :, 0] * rng.uniform(0.05, 0.15)   # metadata

        # Latency percentiles (increase under load)
        base_latency = rng.uniform(10, 50)
        X[i, :, 4] = base_latency + load_pattern * 30 + rng.randn(seq_len) * 3       # p50
        X[i, :, 5] = X[i, :, 4] * rng.uniform(1.5, 2.5)                              # p90
        X[i, :, 6] = X[i, :, 5] * rng.uniform(1.2, 1.8)                              # p95
        X[i, :, 7] = X[i, :, 6] * rng.uniform(1.3, 2.0)                              # p99

        # Error counts (sparse, occasional spikes)
        for col in [8, 9, 10]:
            errs = rng.poisson(0.3, seq_len).astype(np.float32)
            if rng.rand() < 0.15:  # 15% chance of an error burst
                burst_start = rng.randint(0, seq_len - 12)
                errs[burst_start:burst_start + 12] += rng.randint(2, 10)
            X[i, :, col] = errs

        # Storage metrics
        X[i, :, 11] = rng.uniform(100, 900) + np.cumsum(rng.randn(seq_len) * 0.5)   # used_gb
        X[i, :, 12] = 1000.0 - X[i, :, 11]                                           # free_gb
        X[i, :, 13] = rng.uniform(0.3, 0.95) + rng.randn(seq_len) * 0.01            # inode_pct

        # Active connections
        X[i, :, 14] = load_pattern * rng.uniform(20, 100) + rng.randn(seq_len) * 2

        # Hour-of-day
        X[i, :, 15] = tod_norm

    # Normalize features to ~N(0,1)
    mean = X.reshape(-1, input_dim).mean(axis=0)
    std = X.reshape(-1, input_dim).std(axis=0) + 1e-8
    X = (X - mean) / std

    # Labels: correlated with load patterns (not purely random)
    y = np.zeros((n_samples, num_outputs), dtype=np.float32)
    for i in range(n_samples):
        avg_load = X[i, -48:, 0].mean()  # last 4 hours
        # Higher load → more policies needed
        n_active = int(np.clip(abs(avg_load) * 5 + rng.randint(1, 5), 1, num_outputs))
        active_policies = rng.choice(num_outputs, n_active, replace=False)
        y[i, active_policies] = 1.0

    return {"X": X, "y": y, "feature_mean": mean, "feature_std": std}


# ─── VAE data (NFS telemetry) ────────────────────────────────────────────────

def generate_vae_data(
    n_normal: int = 800,
    n_anomalous: int = 50,
    seed: int = 42,
) -> dict:
    """Generate mock NFS telemetry for VAE anomaly detection training.

    Normal samples follow realistic distributions for each of the 11
    telemetry dimensions. Anomalous samples have exaggerated values
    in one or more dimensions.

    Dimensions:
        0: response_time_ms     — N(50, 15)
        1: throughput_mbps       — N(500, 100)
        2: error_rate            — Beta(2, 50) ≈ 0.04
        3: connection_count      — Poisson(30)
        4: read_ops_per_sec      — N(1000, 200)
        5: write_ops_per_sec     — N(400, 100)
        6: read_bytes_per_sec    — N(5e7, 1e7)
        7: write_bytes_per_sec   — N(2e7, 5e6)
        8: retransmit_count      — Poisson(2)
        9: cache_hit_ratio       — Beta(8, 2) ≈ 0.8
       10: queue_depth           — Poisson(5)
    """
    rng = np.random.RandomState(seed)

    normal = np.zeros((n_normal, 11), dtype=np.float32)
    normal[:, 0] = np.abs(rng.normal(50, 15, n_normal))
    normal[:, 1] = np.abs(rng.normal(500, 100, n_normal))
    normal[:, 2] = rng.beta(2, 50, n_normal)
    normal[:, 3] = rng.poisson(30, n_normal).astype(np.float32)
    normal[:, 4] = np.abs(rng.normal(1000, 200, n_normal))
    normal[:, 5] = np.abs(rng.normal(400, 100, n_normal))
    normal[:, 6] = np.abs(rng.normal(5e7, 1e7, n_normal))
    normal[:, 7] = np.abs(rng.normal(2e7, 5e6, n_normal))
    normal[:, 8] = rng.poisson(2, n_normal).astype(np.float32)
    normal[:, 9] = rng.beta(8, 2, n_normal)
    normal[:, 10] = rng.poisson(5, n_normal).astype(np.float32)

    # Normalize to [0, 1] range using training set stats
    mins = normal.min(axis=0)
    maxs = normal.max(axis=0)
    ranges = maxs - mins + 1e-8
    normal_normed = (normal - mins) / ranges

    # Anomalous: inject spikes
    anomalous = np.zeros((n_anomalous, 11), dtype=np.float32)
    for i in range(n_anomalous):
        base = normal[rng.randint(n_normal)].copy()
        # Corrupt 2-4 dimensions
        n_corrupt = rng.randint(2, 5)
        corrupt_dims = rng.choice(11, n_corrupt, replace=False)
        for d in corrupt_dims:
            if d in [2, 8, 10]:  # error-like dims: spike up
                base[d] *= rng.uniform(5, 20)
            elif d in [1, 4, 5, 9]:  # throughput/ops: drop
                base[d] *= rng.uniform(0.01, 0.2)
            else:  # latency/connections: spike
                base[d] *= rng.uniform(3, 10)
        anomalous[i] = base

    anomalous_normed = (anomalous - mins) / ranges

    return {
        "x_train": normal_normed,
        "x_anomalous": anomalous_normed,
        "raw_normal": normal,
        "raw_anomalous": anomalous,
        "norm_min": mins,
        "norm_range": ranges,
    }


# ─── DQN data (lifecycle state transitions) ──────────────────────────────────

def generate_dqn_episodes(
    n_episodes: int = 50,
    steps_per_episode: int = 20,
    state_dim: int = 18,
    n_actions: int = 12,
    seed: int = 42,
) -> dict:
    """Generate mock state transitions for DQN pre-training / evaluation.

    State vector (18 dims):
        0-2:   Mount counts (active, pending, failed)
        3-5:   Storage (used_pct, free_gb, inode_pct)
        6-8:   Queue metrics (depth, wait_ms, timeout_count)
        9-11:  Latency (p50, p90, p99)
        12-14: Health (cpu_pct, mem_pct, disk_io_pct)
        15:    Connection pool utilization
        16:    Stale mount ratio
        17:    GC pressure score
    """
    rng = np.random.RandomState(seed)

    all_states = []
    all_actions = []
    all_rewards = []
    all_next_states = []
    all_dones = []

    for ep in range(n_episodes):
        state = rng.rand(state_dim).astype(np.float32) * 0.5

        for step in range(steps_per_episode):
            action = rng.randint(n_actions)

            # Simulate state transition with action effects
            delta = rng.randn(state_dim).astype(np.float32) * 0.05
            # Actions have mild directional effects
            if action in [0, 2, 4]:   # increase thresholds
                delta[6:9] *= 0.8     # reduce queue pressure
            elif action in [1, 3, 5]: # decrease thresholds
                delta[6:9] *= 1.2     # increase queue pressure
            elif action == 10:        # force GC
                delta[17] -= 0.1      # reduce GC pressure

            next_state = np.clip(state + delta, 0, 1).astype(np.float32)

            # Reward based on improvement
            latency_score = 1.0 - np.mean(next_state[9:12])
            failure_score = 1.0 - next_state[2] / max(next_state[0], 1e-3)
            storage_score = 1.0 - next_state[3]
            stale_score = 1.0 - next_state[16]
            reward = float(
                0.30 * latency_score
                + 0.25 * np.clip(failure_score, 0, 1)
                + 0.25 * storage_score
                + 0.20 * stale_score
            )

            done = step == steps_per_episode - 1

            all_states.append(state)
            all_actions.append(action)
            all_rewards.append(reward)
            all_next_states.append(next_state)
            all_dones.append(float(done))

            state = next_state

    return {
        "states": np.array(all_states, dtype=np.float32),
        "actions": np.array(all_actions, dtype=np.int32),
        "rewards": np.array(all_rewards, dtype=np.float32),
        "next_states": np.array(all_next_states, dtype=np.float32),
        "dones": np.array(all_dones, dtype=np.float32),
    }


# ─── Server selector data ────────────────────────────────────────────────────

def generate_server_selector_data(
    n_requests: int = 500,
    num_servers: int = 8,
    num_policies: int = 6,
    seed: int = 42,
) -> dict:
    """Generate mock server selection scenarios.

    Each request contains per-server telemetry, load predictions,
    connection counts, and a policy type. Also provides "oracle" labels
    (the server with lowest simulated latency).
    """
    rng = np.random.RandomState(seed)

    telemetry = np.zeros((n_requests, num_servers, 11), dtype=np.float32)
    predicted_load = np.zeros((n_requests, num_servers), dtype=np.float32)
    connections = np.zeros((n_requests, num_servers), dtype=np.float32)
    policy_indices = np.zeros(n_requests, dtype=np.int32)
    oracle_server = np.zeros(n_requests, dtype=np.int32)

    for i in range(n_requests):
        for s in range(num_servers):
            telemetry[i, s, 0] = rng.normal(50, 15)          # response_time_ms
            telemetry[i, s, 1] = rng.normal(500, 100)        # throughput_mbps
            telemetry[i, s, 2] = rng.beta(2, 50)             # error_rate
            telemetry[i, s, 3] = rng.poisson(30)             # connection_count
            telemetry[i, s, 4] = rng.normal(1000, 200)       # read_ops
            telemetry[i, s, 5] = rng.normal(400, 100)        # write_ops
            telemetry[i, s, 6] = rng.normal(5e7, 1e7)        # read_bytes
            telemetry[i, s, 7] = rng.normal(2e7, 5e6)        # write_bytes
            telemetry[i, s, 8] = rng.poisson(2)              # retransmits
            telemetry[i, s, 9] = rng.beta(8, 2)              # cache_hit
            telemetry[i, s, 10] = rng.poisson(5)             # queue_depth

        predicted_load[i] = rng.rand(num_servers).astype(np.float32)
        connections[i] = rng.randint(5, 80, num_servers).astype(np.float32)
        policy_indices[i] = rng.randint(num_policies)

        # Oracle: server with lowest simulated latency
        latencies = (
            200.0
            + predicted_load[i] * 600.0
            + telemetry[i, :, 0] / 50.0 * 200.0
            + connections[i] / 100.0 * 400.0
        )
        oracle_server[i] = int(np.argmin(latencies))

    return {
        "telemetry": telemetry,
        "predicted_load": predicted_load,
        "connections": connections,
        "policy_indices": policy_indices,
        "oracle_server": oracle_server,
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    print("Generating mock training data...")
    print(f"Output directory: {DATA_DIR}\n")

    # Predictor
    pred_data = generate_predictor_data(n_samples=500)
    path = os.path.join(DATA_DIR, "predictor_data.npz")
    np.savez_compressed(path, **pred_data)
    print(f"  predictor_data.npz  — X: {pred_data['X'].shape}, y: {pred_data['y'].shape}")

    # VAE
    vae_data = generate_vae_data(n_normal=800, n_anomalous=50)
    path = os.path.join(DATA_DIR, "vae_data.npz")
    np.savez_compressed(path, **vae_data)
    print(f"  vae_data.npz        — normal: {vae_data['x_train'].shape}, anomalous: {vae_data['x_anomalous'].shape}")

    # DQN
    dqn_data = generate_dqn_episodes(n_episodes=50, steps_per_episode=20)
    path = os.path.join(DATA_DIR, "dqn_data.npz")
    np.savez_compressed(path, **dqn_data)
    print(f"  dqn_data.npz        — transitions: {dqn_data['states'].shape[0]}")

    # Server selector
    sel_data = generate_server_selector_data(n_requests=500)
    path = os.path.join(DATA_DIR, "selector_data.npz")
    np.savez_compressed(path, **sel_data)
    print(f"  selector_data.npz   — requests: {sel_data['telemetry'].shape[0]}, servers: {sel_data['telemetry'].shape[1]}")

    print("\nDone.")


if __name__ == "__main__":
    main()
