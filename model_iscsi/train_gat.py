"""Training script for Graph Attention Network topology router."""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model_iscsi.config import GAT_WEIGHTS_FILE, NUM_COMPUTE_PODS, NUM_MOUNT_PODS
from model_iscsi.environments import generate_topology_features
from model_iscsi.gat import TopologyGAT, build_topology_graph

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


def train_gat(
    num_episodes: int = 5000,
    save_dir: str = ".",
    data_dir: str | None = None,
) -> None:
    """Train the GAT router on topology scenarios.

    Args:
        data_dir: Directory containing ``gat_topology.npz`` produced by
                  ``collect_data.py``.  When provided, real Linux-collected
                  snapshots are cycled through; once exhausted they wrap around.
    """
    model = TopologyGAT()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    edge_index, num_nodes = build_topology_graph()

    # Pre-load collected snapshots if available
    npz_path = os.path.join(data_dir, "gat_topology.npz") if data_dir else None
    real_nodes = real_edges = None
    if npz_path and os.path.exists(npz_path):
        log.info("Loading GAT topology data from %s", npz_path)
        d = np.load(npz_path)
        real_nodes = d["node_features"]   # (N_snapshots, num_nodes, 12)
        real_edges = d["edge_features"]   # (N_snapshots, num_edges, 4)
        log.info("  %d snapshots available", len(real_nodes))

    best_loss = float("inf")

    for episode in range(num_episodes):
        # Use real snapshot (cycling) or generate synthetic
        if real_nodes is not None:
            idx = episode % len(real_nodes)
            node_features = real_nodes[idx]
            edge_features = real_edges[idx]
        else:
            node_features, edge_features = generate_topology_features()

        x = torch.tensor(node_features, dtype=torch.float32)
        edge_attr = torch.tensor(edge_features, dtype=torch.float32)

        # Compute pod mask (last N nodes)
        compute_pod_mask = torch.zeros(num_nodes, dtype=torch.bool)
        compute_pod_mask[-NUM_COMPUTE_PODS:] = True

        # Forward pass
        routing_scores, cascade_risk = model(x, edge_index, edge_attr, compute_pod_mask)

        # Generate target labels (simulate optimal routing based on metrics)
        # Optimal route: mount pod with lowest load + highest health
        mp_offset = 4  # After iSCSI targets
        mount_pod_health = node_features[mp_offset:mp_offset + NUM_MOUNT_PODS, 0]
        mount_pod_load = node_features[mp_offset:mp_offset + NUM_MOUNT_PODS, 1]
        optimal_scores = mount_pod_health - mount_pod_load
        target_routing = torch.tensor(
            np.tile(optimal_scores, (NUM_COMPUTE_PODS, 1)), dtype=torch.float32
        )

        # Generate cascade labels (nodes with health < 0.3 are at risk)
        cascade_target = torch.tensor(
            (node_features[:, 0] < 0.3).astype(np.float32), dtype=torch.float32
        ).unsqueeze(-1)

        # Loss: routing MSE + cascade BCE
        routing_loss = F.mse_loss(routing_scores, target_routing)
        cascade_loss = F.binary_cross_entropy(cascade_risk, cascade_target)
        total_loss = routing_loss + 0.5 * cascade_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (episode + 1) % 100 == 0:
            log.info(
                "Episode %d | Total Loss: %.4f | Routing: %.4f | Cascade: %.4f",
                episode + 1, total_loss.item(), routing_loss.item(), cascade_loss.item(),
            )

        if total_loss.item() < best_loss:
            best_loss = total_loss.item()
            torch.save(model.state_dict(), os.path.join(save_dir, GAT_WEIGHTS_FILE))

    log.info("Training complete. Best loss: %.4f", best_loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train GAT Router")
    parser.add_argument("--episodes", type=int, default=5000)
    parser.add_argument("--save-dir", default=".")
    parser.add_argument("--data-dir", default=None,
                        help="Directory with gat_topology.npz from collect_data.py")
    args = parser.parse_args()
    train_gat(args.episodes, args.save_dir, args.data_dir)
