"""Graph Attention Network for topology-aware iSCSI routing.

Models the dependency graph:
    iSCSI Target → Mount Pod → Shared Volume → Compute Pod → Overlay Sandbox

Uses multi-head attention to propagate health/load signals across the graph
and predict cascading failures. Outputs routing scores for mount pod selection.

Reference: Veličković et al., "Graph Attention Networks" (ICLR 2018).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_iscsi.config import (
    GAT_EDGE_FEATURE_DIM,
    GAT_HIDDEN_DIM,
    GAT_NODE_FEATURE_DIM,
    GAT_NUM_HEADS,
    GAT_NUM_LAYERS,
    GAT_OUTPUT_DIM,
    NUM_COMPUTE_PODS,
    NUM_ISCSI_TARGETS,
    NUM_MOUNT_PODS,
)


class GATLayer(nn.Module):
    """Single Graph Attention layer with multi-head attention.

    Args:
        in_dim: Input node feature dimension.
        out_dim: Output node feature dimension (per head).
        edge_dim: Edge feature dimension.
        num_heads: Number of attention heads.
        concat: If True, concatenate heads; if False, average them.
        dropout: Attention coefficient dropout rate.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        edge_dim: int = GAT_EDGE_FEATURE_DIM,
        num_heads: int = GAT_NUM_HEADS,
        concat: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.concat = concat

        # Per-head linear transformations
        self.W = nn.Linear(in_dim, out_dim * num_heads, bias=False)

        # Attention mechanism: a^T [Wh_i || Wh_j || e_ij]
        self.attn_src = nn.Parameter(torch.zeros(num_heads, out_dim))
        self.attn_dst = nn.Parameter(torch.zeros(num_heads, out_dim))
        self.attn_edge = nn.Linear(edge_dim, num_heads, bias=False)

        self.leaky_relu = nn.LeakyReLU(0.2)
        self.dropout = nn.Dropout(dropout)

        # Initialize
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features (num_nodes, in_dim).
            edge_index: Edge list (2, num_edges) — [src, dst].
            edge_attr: Edge features (num_edges, edge_dim) or None.

        Returns:
            Updated node features (num_nodes, out_dim * num_heads) if concat,
            else (num_nodes, out_dim).
        """
        num_nodes = x.size(0)

        # Linear transformation: (num_nodes, out_dim * num_heads)
        h = self.W(x).view(num_nodes, self.num_heads, self.out_dim)

        src, dst = edge_index[0], edge_index[1]

        # Compute attention scores
        # Source contribution
        alpha_src = (h[src] * self.attn_src.unsqueeze(0)).sum(dim=-1)  # (num_edges, num_heads)
        # Destination contribution
        alpha_dst = (h[dst] * self.attn_dst.unsqueeze(0)).sum(dim=-1)  # (num_edges, num_heads)

        alpha = alpha_src + alpha_dst

        # Edge feature contribution
        if edge_attr is not None:
            alpha_edge = self.attn_edge(edge_attr)  # (num_edges, num_heads)
            alpha = alpha + alpha_edge

        alpha = self.leaky_relu(alpha)

        # Softmax over neighbors (per destination node)
        alpha = self._sparse_softmax(alpha, dst, num_nodes)
        alpha = self.dropout(alpha)

        # Aggregate: weighted sum of source features
        # (num_edges, num_heads, out_dim)
        messages = h[src] * alpha.unsqueeze(-1)

        # Scatter-add to destination nodes
        out = torch.zeros(num_nodes, self.num_heads, self.out_dim, device=x.device)
        dst_expanded = dst.unsqueeze(-1).unsqueeze(-1).expand_as(messages)
        out.scatter_add_(0, dst_expanded, messages)

        if self.concat:
            return out.view(num_nodes, self.num_heads * self.out_dim)
        else:
            return out.mean(dim=1)

    def _sparse_softmax(
        self, alpha: torch.Tensor, index: torch.Tensor, num_nodes: int
    ) -> torch.Tensor:
        """Compute softmax over edges grouped by destination node."""
        # Subtract max for numerical stability
        alpha_max = torch.zeros(num_nodes, alpha.size(1), device=alpha.device)
        alpha_max.scatter_reduce_(
            0,
            index.unsqueeze(-1).expand_as(alpha),
            alpha,
            reduce="amax",
            include_self=False,
        )
        alpha = alpha - alpha_max[index]
        alpha = alpha.exp()

        # Sum per destination
        alpha_sum = torch.zeros(num_nodes, alpha.size(1), device=alpha.device)
        alpha_sum.scatter_add_(0, index.unsqueeze(-1).expand_as(alpha), alpha)

        return alpha / (alpha_sum[index] + 1e-8)


class TopologyGAT(nn.Module):
    """Multi-layer GAT for iSCSI topology routing.

    Processes the full topology graph and outputs routing scores for
    selecting the best mount pod to route a request through.

    Args:
        node_dim: Input node feature dimension.
        edge_dim: Edge feature dimension.
        hidden_dim: Hidden dimension (per head).
        num_heads: Number of attention heads.
        num_layers: Number of GAT layers.
        output_dim: Number of mount pods (routing targets).
    """

    def __init__(
        self,
        node_dim: int = GAT_NODE_FEATURE_DIM,
        edge_dim: int = GAT_EDGE_FEATURE_DIM,
        hidden_dim: int = GAT_HIDDEN_DIM,
        num_heads: int = GAT_NUM_HEADS,
        num_layers: int = GAT_NUM_LAYERS,
        output_dim: int = GAT_OUTPUT_DIM,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers

        # Input projection
        self.input_proj = nn.Linear(node_dim, hidden_dim)

        # GAT layers
        self.gat_layers = nn.ModuleList()
        self.layer_norms = nn.ModuleList()
        for i in range(num_layers):
            in_dim = hidden_dim if i == 0 else hidden_dim * num_heads
            concat = i < num_layers - 1  # Average on last layer
            out_dim = hidden_dim
            self.gat_layers.append(
                GATLayer(in_dim, out_dim, edge_dim, num_heads, concat=concat)
            )
            norm_dim = hidden_dim * num_heads if concat else hidden_dim
            self.layer_norms.append(nn.LayerNorm(norm_dim))

        # Routing head: aggregate compute pod node features → mount pod scores
        final_dim = hidden_dim  # Last layer averages heads
        self.routing_head = nn.Sequential(
            nn.Linear(final_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

        # Cascade failure prediction head
        self.cascade_head = nn.Sequential(
            nn.Linear(final_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        compute_pod_mask: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through the topology graph.

        Args:
            x: Node features (num_nodes, node_dim).
            edge_index: Edge list (2, num_edges).
            edge_attr: Optional edge features (num_edges, edge_dim).
            compute_pod_mask: Boolean mask indicating compute pod nodes.

        Returns:
            routing_scores: (num_compute_pods, num_mount_pods) routing Q-values.
            cascade_risk: (num_nodes, 1) per-node failure risk probability.
        """
        # Input projection
        h = F.relu(self.input_proj(x))

        # GAT layers with residual connections
        for i in range(self.num_layers):
            h_new = self.gat_layers[i](h, edge_index, edge_attr)
            h_new = self.layer_norms[i](h_new)
            h_new = F.elu(h_new)

            # Residual connection (if dimensions match)
            if h.shape == h_new.shape:
                h = h + h_new
            else:
                h = h_new

        # Extract compute pod node features for routing
        if compute_pod_mask is not None:
            compute_features = h[compute_pod_mask]
        else:
            # Default: assume last NUM_COMPUTE_PODS nodes are compute pods
            compute_features = h[-NUM_COMPUTE_PODS:]

        routing_scores = self.routing_head(compute_features)

        # Cascade failure risk for all nodes
        cascade_risk = self.cascade_head(h)

        return routing_scores, cascade_risk

    def select_route(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor | None = None,
        compute_pod_idx: int = 0,
        compute_pod_mask: torch.Tensor | None = None,
    ) -> dict:
        """Select best mount pod route for a specific compute pod.

        Returns:
            Dict with selected_mount_pod, routing_scores, cascade_risks.
        """
        with torch.no_grad():
            routing_scores, cascade_risk = self.forward(
                x, edge_index, edge_attr, compute_pod_mask
            )

        scores = routing_scores[compute_pod_idx]
        best_pod = int(scores.argmax().item())

        return {
            "selected_mount_pod": best_pod,
            "routing_scores": scores.numpy().tolist(),
            "cascade_risks": cascade_risk.squeeze(-1).numpy().tolist(),
        }


def build_topology_graph(
    num_targets: int = NUM_ISCSI_TARGETS,
    num_mount_pods: int = NUM_MOUNT_PODS,
    num_compute_pods: int = NUM_COMPUTE_PODS,
) -> Tuple[torch.Tensor, int]:
    """Build the static edge_index for the iSCSI topology.

    Topology edges:
        iSCSI target → mount pod (each target connects to all mount pods)
        mount pod → shared volume (1:1, virtual node)
        shared volume → compute pod (each shared vol connects to all compute pods)

    Returns:
        edge_index: (2, num_edges) tensor.
        num_nodes: Total number of nodes.
    """
    # Node layout:
    # [0, num_targets): iSCSI targets
    # [num_targets, num_targets + num_mount_pods): mount pods
    # [num_targets + num_mount_pods, ... + num_mount_pods): shared volumes (1:1 with mount pods)
    # [... , ... + num_compute_pods): compute pods

    t_offset = 0
    mp_offset = num_targets
    sv_offset = mp_offset + num_mount_pods
    cp_offset = sv_offset + num_mount_pods
    num_nodes = cp_offset + num_compute_pods

    edges_src = []
    edges_dst = []

    # iSCSI target → mount pod (fully connected)
    for t in range(num_targets):
        for mp in range(num_mount_pods):
            edges_src.append(t_offset + t)
            edges_dst.append(mp_offset + mp)

    # Mount pod → shared volume (1:1)
    for mp in range(num_mount_pods):
        edges_src.append(mp_offset + mp)
        edges_dst.append(sv_offset + mp)

    # Shared volume → compute pod (fully connected)
    for sv in range(num_mount_pods):
        for cp in range(num_compute_pods):
            edges_src.append(sv_offset + sv)
            edges_dst.append(cp_offset + cp)

    # Add reverse edges for bidirectional message passing
    rev_src = edges_dst[:]
    rev_dst = edges_src[:]
    edges_src.extend(rev_src)
    edges_dst.extend(rev_dst)

    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    return edge_index, num_nodes
