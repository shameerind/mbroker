# AI-OMB iSCSI Model Package

ML subsystems for iSCSI + overlayfs + `override_uid` mount architectures with cross-pod shared volumes.

## Architecture

```
iSCSI Target → Mount Pod (block mount) → Shared Volume → Compute Pod → overlayfs(override_uid) → Sandbox
```

## Package Structure

```
model_iscsi/
├── __init__.py              # Package exports
├── config.py                # Constants, hyperparameters, feature definitions
├── cvae.py                  # Conditional VAE for ownership-aware anomaly detection
├── mappo.py                 # Multi-Agent PPO (mount pod + compute pod)
├── gat.py                   # Graph Attention Network for topology routing
├── world_model.py           # Dreamer-style world model for sandbox planning
├── environments.py          # Simulated training environments
├── replay_buffer.py         # Sequence replay buffer for world model
├── inference_server.py      # Production UNIX socket inference server
├── train_mappo.py           # Training script for MAPPO agents
├── train_cvae.py            # Training script for CVAE
├── train_gat.py             # Training script for GAT router
├── train_world_model.py     # Training script for world model
├── requirements.txt         # Python dependencies
└── README.md                # This file
```

## Components

### 1. MAPPO — Multi-Agent PPO (`mappo.py`)

Two cooperating agents with a centralized critic (CTDE):

| Agent | State Dim | Action Dim | Role |
|-------|-----------|------------|------|
| Mount Pod | 20 | 8 (continuous) | iSCSI session, LUN export, multipath, caching |
| Compute Pod | 22 | 7 (continuous) | Overlay sandbox, copy-up, override_uid policy |

Shared reward: `0.3×e2e_latency + 0.25×failure_rate + 0.2×copy_up_efficiency + 0.15×resource_util + 0.1×perm_errors`

### 2. Conditional VAE (`cvae.py`)

Ownership-aware anomaly detection conditioned on:
- `override_uid_active` (bool)
- `owner_uid_mismatch` (bool)
- `mount_pod_id` (normalized)
- `lun_count` (normalized)
- `selinux_enforcing` (bool)
- `capability_dac_override` (bool)

Input: 16 iSCSI telemetry dimensions → Latent(10) → Reconstruction error → Anomaly flag

### 3. Graph Attention Network (`gat.py`)

Topology-aware routing with:
- Multi-head attention (4 heads × 3 layers)
- Edge features (bandwidth, latency, error_rate, capacity)
- Cascade failure prediction per node
- Routing score output for mount pod selection

### 4. World Model (`world_model.py`)

Dreamer-style RSSM for imagination-based planning:
- Deterministic path: GRU (30-dim)
- Stochastic path: Learned prior/posterior (20-dim)
- Observation decoder, Reward predictor, Continue predictor
- 15-step imagination horizon for sandbox action planning

## Quick Start

### Install

```bash
cd model_iscsi
pip install -r requirements.txt
```

### Train all models

```bash
# One-command pipeline (collect + train all iSCSI models)
scripts/run_iscsi_data_and_train.sh --snapshots 10000 --data-dir data --save-dir weights

# iscsi models
# Without collected data (uses synthetic environments)
PYTHONPATH=. python3 -m model_iscsi.train_cvae        --epochs 100  --save-dir weights/
PYTHONPATH=. python3 -m model_iscsi.train_gat         --episodes 5000 --save-dir weights/
PYTHONPATH=. python3 -m model_iscsi.train_world_model --steps 50000 --save-dir weights/
PYTHONPATH=. python3 -m model_iscsi.train_mappo       --steps 200000 --save-dir weights/

# With real Linux-collected data (run collect_data.py first)
PYTHONPATH=. python3 -m model_iscsi.collect_data --output-dir data/ --snapshots 10000
PYTHONPATH=. python3 -m model_iscsi.train_cvae        --data-dir data/ --save-dir weights/
PYTHONPATH=. python3 -m model_iscsi.train_gat         --data-dir data/ --save-dir weights/
PYTHONPATH=. python3 -m model_iscsi.train_world_model --data-dir data/ --save-dir weights/

```

### Start inference server

```bash
python -m model_iscsi.inference_server --socket /run/mrepod/iscsi-model.sock --model-dir model_iscsi/
```

## Inference API

All commands use the same 4-byte length-prefix + JSON wire protocol as the NFS inference server.

### `select_route` — Topology-aware mount pod selection
```json
{
    "cmd": "select_route",
    "params": {
        "node_features": [[...], ...],
        "edge_features": [[...], ...],
        "compute_pod_idx": 0
    }
}
```

### `check_anomaly` — iSCSI telemetry anomaly detection
```json
{
    "cmd": "check_anomaly",
    "params": {
        "telemetry": [[...], ...],
        "conditions": [[1, 1, 0.5, 0.3, 1, 1], ...]
    }
}
```

### `get_mount_action` — Mount pod policy action
```json
{
    "cmd": "get_mount_action",
    "params": {
        "mount_state": [0.1, 0.2, ...],
        "compute_state": [0.3, 0.1, ...]
    }
}
```

### `get_sandbox_action` — Compute pod sandbox action
```json
{
    "cmd": "get_sandbox_action",
    "params": {
        "mount_state": [0.1, 0.2, ...],
        "compute_state": [0.3, 0.1, ...]
    }
}
```

### `imagine_trajectory` — World model planning
```json
{
    "cmd": "imagine_trajectory",
    "params": {
        "observation": [0.1, 0.2, ...],
        "horizon": 15
    }
}
```

### `cascade_risk` — Cascade failure prediction
```json
{
    "cmd": "cascade_risk",
    "params": {
        "node_features": [[...], ...]
    }
}
```

### `health` — Server status check
```json
{"cmd": "health"}
```

## Systemd Service

```ini
[Unit]
Description=AI-OMB iSCSI Inference Server
After=network.target mrepod.service

[Service]
Type=simple
ExecStart=/usr/bin/python3 -m model_iscsi.inference_server \
    --socket /run/mrepod/iscsi-model.sock \
    --model-dir /opt/mrepod/models/iscsi/
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```
