#!/usr/bin/env python3
"""AI-OMB iSCSI Model Inference Sidecar Server.

A UNIX-socket inference server for the iSCSI + overlayfs + override_uid
architecture. Loads all ML models (MAPPO, CVAE, GAT, World Model) and
serves inference requests from the mrepod daemon.

Protocol:
    Same 4-byte big-endian length prefix + JSON payload as the NFS server.

Commands:
    select_route        — Select optimal mount pod route via GAT
    check_anomaly       — Check iSCSI telemetry for anomalies via CVAE
    get_mount_action    — Get mount pod action from MAPPO
    get_sandbox_action  — Get compute pod (sandbox) action from MAPPO
    imagine_trajectory  — Plan ahead using world model
    cascade_risk        — Predict cascade failure probabilities
    health              — Check if the inference server is alive

Socket: /run/mrepod/iscsi-model.sock (default)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import socket
import struct
import sys
import threading
import traceback

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [iscsi-inference] %(levelname)s %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger("iscsi-inference")


# ---------------------------------------------------------------------------
#  Model Registry
# ---------------------------------------------------------------------------


class ISCSIModelRegistry:
    """Loads and holds all iSCSI ML model instances."""

    def __init__(self, model_dir: str) -> None:
        self.model_dir = model_dir
        self.mappo = None             # MAPPOAgent (PyTorch)
        self.cvae = None              # ConditionalVAE (TensorFlow/Keras)
        self.cvae_threshold = None    # float
        self.gat = None               # TopologyGAT (PyTorch)
        self.world_model = None       # WorldModel (PyTorch)
        self.edge_index = None        # Static topology graph edges
        self.num_nodes = None
        self.loaded: dict = {}

    def load_mappo(self) -> None:
        """Load MAPPO agents (mount pod + compute pod + critic)."""
        mount_path = os.path.join(self.model_dir, "mappo_mount_pod.pt")
        compute_path = os.path.join(self.model_dir, "mappo_compute_pod.pt")
        critic_path = os.path.join(self.model_dir, "mappo_critic.pt")

        if not os.path.isfile(mount_path) or not os.path.isfile(compute_path):
            log.warning("MAPPO weights not found — skipping")
            return
        try:
            from model_iscsi.mappo import MAPPOAgent
            agent = MAPPOAgent()
            agent.load(mount_path, compute_path, critic_path)
            agent.mount_actor.eval()
            agent.compute_actor.eval()
            agent.critic.eval()
            self.mappo = agent
            self.loaded["mappo"] = mount_path
            log.info("Loaded MAPPO from %s", mount_path)
        except Exception as e:
            log.error("Failed to load MAPPO: %s", e)

    def load_cvae(self) -> None:
        """Load Conditional VAE anomaly detector."""
        weights_path = os.path.join(self.model_dir, "cvae_weights.h5")
        threshold_path = os.path.join(self.model_dir, "cvae_threshold.txt")

        if not os.path.isfile(weights_path):
            log.warning("CVAE weights not found at %s — skipping", weights_path)
            return
        try:
            import tensorflow as tf
            from model_iscsi.cvae import ConditionalVAE
            from model_iscsi.config import CVAE_CONDITION_DIM, CVAE_INPUT_DIM

            cvae = ConditionalVAE()
            # Build with dummy input
            cvae((tf.zeros((1, CVAE_INPUT_DIM)), tf.zeros((1, CVAE_CONDITION_DIM))))
            cvae.load_weights(weights_path)
            self.cvae = cvae

            if os.path.isfile(threshold_path):
                with open(threshold_path) as f:
                    self.cvae_threshold = float(f.read().strip())
            else:
                self.cvae_threshold = 1.0
                log.warning("CVAE threshold not found; using default %.2f", self.cvae_threshold)

            self.loaded["cvae"] = weights_path
            log.info("Loaded CVAE from %s (threshold=%.4f)", weights_path, self.cvae_threshold)
        except Exception as e:
            log.error("Failed to load CVAE: %s", e)

    def load_gat(self) -> None:
        """Load Graph Attention Network router."""
        weights_path = os.path.join(self.model_dir, "gat_router.pt")

        if not os.path.isfile(weights_path):
            log.warning("GAT weights not found at %s — skipping", weights_path)
            return
        try:
            import torch
            from model_iscsi.gat import TopologyGAT, build_topology_graph

            model = TopologyGAT()
            model.load_state_dict(
                torch.load(weights_path, map_location="cpu", weights_only=True)
            )
            model.eval()
            self.gat = model

            # Build static topology graph
            self.edge_index, self.num_nodes = build_topology_graph()
            self.loaded["gat"] = weights_path
            log.info("Loaded GAT from %s", weights_path)
        except Exception as e:
            log.error("Failed to load GAT: %s", e)

    def load_world_model(self) -> None:
        """Load Dreamer-style world model."""
        weights_path = os.path.join(self.model_dir, "world_model.pt")

        if not os.path.isfile(weights_path):
            log.warning("World model weights not found at %s — skipping", weights_path)
            return
        try:
            import torch
            from model_iscsi.world_model import WorldModel

            model = WorldModel()
            model.load_state_dict(
                torch.load(weights_path, map_location="cpu", weights_only=True)
            )
            model.eval()
            self.world_model = model
            self.loaded["world_model"] = weights_path
            log.info("Loaded world model from %s", weights_path)
        except Exception as e:
            log.error("Failed to load world model: %s", e)

    def load_all(self) -> None:
        """Load all models. Missing weights are non-fatal."""
        self.load_mappo()
        self.load_cvae()
        self.load_gat()
        self.load_world_model()
        log.info(
            "Model loading complete — %d/%d available: %s",
            len(self.loaded), 4, list(self.loaded.keys()),
        )


# ---------------------------------------------------------------------------
#  Request Handlers
# ---------------------------------------------------------------------------


def handle_select_route(registry: ISCSIModelRegistry, params: dict) -> dict:
    """Select optimal mount pod route via GAT.

    Expected params:
        node_features: list of lists (num_nodes × 12) — per-node metrics
        edge_features: list of lists (num_edges × 4) — per-edge metrics (optional)
        compute_pod_idx: int — which compute pod is requesting
    """
    if registry.gat is None:
        return {"error": "gat model not loaded", "fallback": True}

    import torch

    node_features = np.array(params["node_features"], dtype=np.float32)
    x = torch.tensor(node_features, dtype=torch.float32)

    edge_attr = None
    if "edge_features" in params and params["edge_features"]:
        edge_attr = torch.tensor(
            np.array(params["edge_features"], dtype=np.float32)
        )

    compute_pod_idx = params.get("compute_pod_idx", 0)

    # Build compute pod mask
    from model_iscsi.config import NUM_COMPUTE_PODS
    compute_pod_mask = torch.zeros(registry.num_nodes, dtype=torch.bool)
    compute_pod_mask[-NUM_COMPUTE_PODS:] = True

    result = registry.gat.select_route(
        x, registry.edge_index, edge_attr, compute_pod_idx, compute_pod_mask
    )
    return result


def handle_check_anomaly(registry: ISCSIModelRegistry, params: dict) -> dict:
    """Check iSCSI telemetry for anomalies via CVAE.

    Expected params:
        telemetry: list of lists (num_samples × 16) — iSCSI metrics
        conditions: list of lists (num_samples × 6) — ownership context
    """
    if registry.cvae is None:
        return {"error": "cvae model not loaded", "fallback": True}

    import tensorflow as tf

    telemetry = np.array(params["telemetry"], dtype=np.float32)
    conditions = np.array(params["conditions"], dtype=np.float32)

    scores = registry.cvae.compute_anomaly_score(
        tf.constant(telemetry), tf.constant(conditions)
    ).numpy()

    threshold = registry.cvae_threshold
    results = []
    for i, score in enumerate(scores):
        results.append({
            "index": i,
            "score": float(score),
            "threshold": float(threshold),
            "anomalous": bool(score > threshold),
        })

    return {
        "results": results,
        "any_anomalous": any(r["anomalous"] for r in results),
    }


def handle_get_mount_action(registry: ISCSIModelRegistry, params: dict) -> dict:
    """Get mount pod action from MAPPO.

    Expected params:
        mount_state: list (20,) — mount pod observation
        compute_state: list (22,) — compute pod observation (for joint state)
    """
    if registry.mappo is None:
        return {"error": "mappo model not loaded", "fallback": True}

    mount_state = np.array(params["mount_state"], dtype=np.float32)
    compute_state = np.array(params["compute_state"], dtype=np.float32)
    joint_state = np.concatenate([mount_state, compute_state])

    action, log_prob, value = registry.mappo.select_mount_action(mount_state, joint_state)

    from model_iscsi.config import MOUNT_POD_ACTION_NAMES
    action_dict = {
        name: float(action[i]) for i, name in enumerate(MOUNT_POD_ACTION_NAMES)
    }

    return {
        "action": action.tolist(),
        "action_names": action_dict,
        "log_prob": log_prob,
        "value": value,
    }


def handle_get_sandbox_action(registry: ISCSIModelRegistry, params: dict) -> dict:
    """Get compute pod (sandbox) action from MAPPO.

    Expected params:
        mount_state: list (20,) — mount pod observation
        compute_state: list (22,) — compute pod observation
    """
    if registry.mappo is None:
        return {"error": "mappo model not loaded", "fallback": True}

    mount_state = np.array(params["mount_state"], dtype=np.float32)
    compute_state = np.array(params["compute_state"], dtype=np.float32)
    joint_state = np.concatenate([mount_state, compute_state])

    action, log_prob, value = registry.mappo.select_compute_action(compute_state, joint_state)

    from model_iscsi.config import COMPUTE_POD_ACTION_NAMES
    action_dict = {
        name: float(action[i]) for i, name in enumerate(COMPUTE_POD_ACTION_NAMES)
    }

    return {
        "action": action.tolist(),
        "action_names": action_dict,
        "log_prob": log_prob,
        "value": value,
    }


def handle_imagine_trajectory(registry: ISCSIModelRegistry, params: dict) -> dict:
    """Plan ahead using world model imagination.

    Expected params:
        observation: list (30,) — current sandbox observation
        horizon: int (optional, default 15) — steps to imagine
    """
    if registry.world_model is None:
        return {"error": "world_model not loaded", "fallback": True}
    if registry.mappo is None:
        return {"error": "mappo model not loaded (needed as policy for imagination)", "fallback": True}

    import torch

    obs = np.array(params["observation"], dtype=np.float32)
    horizon = params.get("horizon", 15)

    # Encode observation to get initial latent state
    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        obs_embed = registry.world_model.encoder(obs_t)
        det, stoch = registry.world_model.rssm.initial_state(1)
        # Use posterior with current observation
        det = registry.world_model.rssm.deterministic_step(
            det, stoch, torch.zeros(1, registry.world_model.rssm.stoch_dim + 7)
        )
        post_mu, post_logstd = registry.world_model.rssm.posterior(det, obs_embed)
        stoch = post_mu  # Use mean for deterministic planning

        # Imagine using compute actor as policy
        rewards, continues, features = registry.world_model.imagine(
            det, stoch, registry.mappo.compute_actor, horizon
        )

    return {
        "imagined_rewards": rewards.squeeze(-1).squeeze(0).numpy().tolist(),
        "imagined_continues": continues.squeeze(-1).squeeze(0).numpy().tolist(),
        "expected_cumulative_reward": float(rewards.sum().item()),
        "horizon": horizon,
    }


def handle_cascade_risk(registry: ISCSIModelRegistry, params: dict) -> dict:
    """Predict cascade failure probabilities for all topology nodes.

    Expected params:
        node_features: list of lists (num_nodes × 12)
        edge_features: list of lists (num_edges × 4) (optional)
    """
    if registry.gat is None:
        return {"error": "gat model not loaded", "fallback": True}

    import torch
    from model_iscsi.config import (
        NODE_TYPES,
        NUM_COMPUTE_PODS,
        NUM_ISCSI_TARGETS,
        NUM_MOUNT_PODS,
    )

    node_features = np.array(params["node_features"], dtype=np.float32)
    x = torch.tensor(node_features, dtype=torch.float32)

    edge_attr = None
    if "edge_features" in params and params["edge_features"]:
        edge_attr = torch.tensor(
            np.array(params["edge_features"], dtype=np.float32)
        )

    compute_pod_mask = torch.zeros(registry.num_nodes, dtype=torch.bool)
    compute_pod_mask[-NUM_COMPUTE_PODS:] = True

    with torch.no_grad():
        _, cascade_risk = registry.gat(x, registry.edge_index, edge_attr, compute_pod_mask)

    risks = cascade_risk.squeeze(-1).numpy().tolist()

    # Annotate with node types
    node_annotations = []
    idx = 0
    for node_type, count in [
        ("iscsi_target", NUM_ISCSI_TARGETS),
        ("mount_pod", NUM_MOUNT_PODS),
        ("shared_volume", NUM_MOUNT_PODS),
        ("compute_pod", NUM_COMPUTE_PODS),
    ]:
        for i in range(count):
            node_annotations.append({
                "node_type": node_type,
                "node_index": i,
                "cascade_risk": risks[idx] if idx < len(risks) else 0.0,
            })
            idx += 1

    # Identify high-risk nodes
    high_risk = [n for n in node_annotations if n["cascade_risk"] > 0.5]

    return {
        "nodes": node_annotations,
        "high_risk_nodes": high_risk,
        "max_risk": max(risks) if risks else 0.0,
    }


HANDLERS = {
    "select_route": handle_select_route,
    "check_anomaly": handle_check_anomaly,
    "get_mount_action": handle_get_mount_action,
    "get_sandbox_action": handle_get_sandbox_action,
    "imagine_trajectory": handle_imagine_trajectory,
    "cascade_risk": handle_cascade_risk,
}


# ---------------------------------------------------------------------------
#  Wire Protocol (identical to NFS inference server)
# ---------------------------------------------------------------------------


def recv_message(conn: socket.socket) -> dict | None:
    """Read a length-prefixed JSON message from the socket."""
    header = b""
    while len(header) < 4:
        chunk = conn.recv(4 - len(header))
        if not chunk:
            return None
        header += chunk
    length = struct.unpack(">I", header)[0]
    if length > 4 * 1024 * 1024:  # 4 MB hard limit
        raise ValueError(f"Message too large: {length} bytes")
    data = b""
    while len(data) < length:
        chunk = conn.recv(min(length - len(data), 65536))
        if not chunk:
            raise ConnectionError("Connection closed mid-message")
        data += chunk
    return json.loads(data.decode("utf-8"))


def send_message(conn: socket.socket, obj: dict) -> None:
    """Send a length-prefixed JSON message over the socket."""
    payload = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack(">I", len(payload)) + payload)


# ---------------------------------------------------------------------------
#  Server Loop
# ---------------------------------------------------------------------------


def handle_connection(conn: socket.socket, registry: ISCSIModelRegistry) -> None:
    """Handle one client connection."""
    try:
        request = recv_message(conn)
        if request is None:
            return

        cmd = request.get("cmd", "")

        if cmd == "health":
            send_message(conn, {
                "status": "ok",
                "server_type": "iscsi-override-uid",
                "models_loaded": list(registry.loaded.keys()),
            })
            return

        handler = HANDLERS.get(cmd)
        if handler is None:
            send_message(conn, {"error": f"unknown command: {cmd}"})
            return

        params = request.get("params", {})
        result = handler(registry, params)
        send_message(conn, result)

    except Exception as e:
        log.error("Error handling request: %s\n%s", e, traceback.format_exc())
        try:
            send_message(conn, {"error": str(e)})
        except Exception:
            pass
    finally:
        conn.close()


def run_server(sock_path: str, registry: ISCSIModelRegistry, max_threads: int = 4) -> None:
    """Main server loop listening on a UNIX socket."""
    if os.path.exists(sock_path):
        os.unlink(sock_path)

    sock_dir = os.path.dirname(sock_path)
    if sock_dir and not os.path.isdir(sock_dir):
        os.makedirs(sock_dir, mode=0o755, exist_ok=True)

    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(sock_path)
    os.chmod(sock_path, 0o666)
    server.listen(16)
    server.settimeout(1.0)

    log.info("iSCSI inference server listening on %s", sock_path)

    running = True

    def stop(signum, frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    semaphore = threading.Semaphore(max_threads)

    def worker(conn):
        try:
            handle_connection(conn, registry)
        finally:
            semaphore.release()

    while running:
        try:
            conn, _ = server.accept()
        except socket.timeout:
            continue
        except OSError:
            if running:
                log.error("Accept failed", exc_info=True)
            break

        semaphore.acquire()
        t = threading.Thread(target=worker, args=(conn,), daemon=True)
        t.start()

    server.close()
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    log.info("iSCSI inference server stopped")


# ---------------------------------------------------------------------------
#  Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="AI-OMB iSCSI + OverlayFS Inference Server"
    )
    parser.add_argument(
        "--socket", default="/run/mrepod/iscsi-model.sock",
        help="UNIX socket path (default: /run/mrepod/iscsi-model.sock)",
    )
    parser.add_argument(
        "--model-dir", default=None,
        help="Directory containing model weights (default: same as script)",
    )
    parser.add_argument(
        "--max-threads", type=int, default=4,
        help="Max concurrent inference threads (default: 4)",
    )
    args = parser.parse_args()

    model_dir = args.model_dir or os.path.dirname(os.path.abspath(__file__))

    registry = ISCSIModelRegistry(model_dir)
    registry.load_all()

    run_server(args.socket, registry, max_threads=args.max_threads)


if __name__ == "__main__":
    main()
