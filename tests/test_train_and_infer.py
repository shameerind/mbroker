"""End-to-end test: train all AI-OMB models on mock data and run inference.

Exercises the full pipeline for each model component:
  1. LSTM-Transformer Predictor — train on mock sequences, predict policies
  2. VAE Anomaly Detector — train on normal telemetry, detect anomalies
  3. DQN Policy Optimizer — train via simulated environment, select actions
  4. Server Selector — train server selection, pick best server

Uses small hyperparameters (few epochs/episodes) for fast execution.

Usage:
    python -m tests.test_train_and_infer
    python tests/test_train_and_infer.py
"""

from __future__ import annotations

import os
import sys
import tempfile
import shutil

import numpy as np

# Ensure project root is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from tests.generate_mock_data import (
    generate_predictor_data,
    generate_vae_data,
    generate_dqn_episodes,
    generate_server_selector_data,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

class TestResults:
    """Collects pass/fail results for each sub-test."""

    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def record(self, name: str, passed: bool, detail: str = "") -> None:
        status = "PASS" if passed else "FAIL"
        self.results.append((name, passed, detail))
        print(f"  [{status}] {name}" + (f" — {detail}" if detail else ""))

    def summary(self) -> bool:
        n_pass = sum(1 for _, p, _ in self.results if p)
        n_total = len(self.results)
        print(f"\n{'=' * 60}")
        print(f"Results: {n_pass}/{n_total} passed")
        if n_pass < n_total:
            print("Failed tests:")
            for name, passed, detail in self.results:
                if not passed:
                    print(f"  - {name}: {detail}")
        print("=" * 60)
        return n_pass == n_total


# ─── 1. LSTM-Transformer Predictor ───────────────────────────────────────────

def test_predictor(results: TestResults, work_dir: str) -> None:
    """Train predictor on mock data and verify inference output."""
    import torch
    import torch.nn as nn
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader

    from model.predictor import LSTMTransformerForecast
    from model.train import MountForecastDataset, train_one_epoch, validate
    from model.config import PREDICTOR_INPUT_DIM, PREDICTOR_NUM_OUTPUTS

    print("\n" + "=" * 60)
    print("1. LSTM-Transformer Predictor")
    print("=" * 60)

    # Generate small dataset
    data = generate_predictor_data(n_samples=100, seq_len=32, input_dim=PREDICTOR_INPUT_DIM)
    X, y = data["X"], data["y"]

    results.record("predictor_data_shape",
                   X.shape == (100, 32, PREDICTOR_INPUT_DIM) and y.shape == (100, PREDICTOR_NUM_OUTPUTS),
                   f"X={X.shape}, y={y.shape}")

    # Split
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    train_loader = DataLoader(MountForecastDataset(X_train, y_train), batch_size=16, shuffle=True)
    val_loader = DataLoader(MountForecastDataset(X_val, y_val), batch_size=16)

    # Build model (small config for speed)
    device = torch.device("cpu")
    model = LSTMTransformerForecast(
        input_dim=PREDICTOR_INPUT_DIM,
        num_outputs=PREDICTOR_NUM_OUTPUTS,
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=64,
    ).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    n_params = sum(p.numel() for p in model.parameters())
    results.record("predictor_model_init", n_params > 0, f"{n_params:,} parameters")

    # Train 3 epochs
    losses = []
    for epoch in range(1, 4):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss = validate(model, val_loader, criterion, device)
        losses.append(val_loss)
        print(f"    Epoch {epoch}/3 — train_loss={train_loss:.4f}, val_loss={val_loss:.4f}")

    results.record("predictor_training_converges",
                   losses[-1] <= losses[0] * 1.5,  # shouldn't diverge
                   f"loss {losses[0]:.4f} → {losses[-1]:.4f}")

    # Save and reload weights
    weights_path = os.path.join(work_dir, "predictor_test.pt")
    torch.save(model.state_dict(), weights_path)
    model2 = LSTMTransformerForecast(
        input_dim=PREDICTOR_INPUT_DIM, num_outputs=PREDICTOR_NUM_OUTPUTS,
        d_model=32, nhead=2, num_layers=1, dim_feedforward=64,
    )
    model2.load_state_dict(torch.load(weights_path, weights_only=True))
    results.record("predictor_save_load", os.path.exists(weights_path), weights_path)

    # Inference
    model2.eval()
    with torch.no_grad():
        sample = torch.tensor(X_val[:4], dtype=torch.float32)
        logits = model2(sample)
        preds = (torch.sigmoid(logits) > 0.5).int()

    results.record("predictor_inference_shape",
                   logits.shape == (4, PREDICTOR_NUM_OUTPUTS),
                   f"logits={logits.shape}, preds={preds.shape}")
    results.record("predictor_inference_range",
                   bool((preds >= 0).all() and (preds <= 1).all()),
                   f"min={preds.min().item()}, max={preds.max().item()}")


# ─── 2. VAE Anomaly Detector ─────────────────────────────────────────────────

def test_vae(results: TestResults, work_dir: str) -> None:
    """Train VAE on normal telemetry, verify anomaly detection works."""
    import tensorflow as tf

    from model.vae import train_vae_model, reconstruction_errors, fit_threshold, is_anomalous
    from model.config import VAE_INPUT_DIM

    print("\n" + "=" * 60)
    print("2. VAE Anomaly Detector")
    print("=" * 60)

    data = generate_vae_data(n_normal=200, n_anomalous=20)
    x_train = data["x_train"]
    x_anomalous = data["x_anomalous"]

    results.record("vae_data_shape",
                   x_train.shape == (200, VAE_INPUT_DIM),
                   f"normal={x_train.shape}, anomalous={x_anomalous.shape}")

    # Train (2 epochs for speed)
    print("    Training VAE (2 epochs)...")
    vae = train_vae_model(x_train, epochs=2, batch_size=32, learning_rate=1e-3)
    results.record("vae_model_init", vae is not None, "NFSVAE created and trained")

    # Compute threshold
    errors = reconstruction_errors(vae, x_train)
    threshold = fit_threshold(errors, percentile=95.0)
    results.record("vae_threshold",
                   threshold > 0,
                   f"threshold={threshold:.6f}, mean_error={errors.mean():.6f}")

    # Save and reload
    weights_path = os.path.join(work_dir, "vae_test.weights.h5")
    vae.save_weights(weights_path)
    threshold_path = os.path.join(work_dir, "vae_test_threshold.txt")
    with open(threshold_path, "w") as f:
        f.write(str(threshold))
    results.record("vae_save_weights", os.path.exists(weights_path), weights_path)

    # Test anomaly detection on normal samples
    normal_errors = reconstruction_errors(vae, x_train[:20])
    n_normal_flagged = sum(1 for e in normal_errors if e > threshold)

    # Test anomaly detection on anomalous samples
    anom_errors = reconstruction_errors(vae, x_anomalous)
    n_anom_flagged = sum(1 for e in anom_errors if e > threshold)

    results.record("vae_normal_detection",
                   n_normal_flagged <= 5,  # most normals should pass
                   f"{n_normal_flagged}/20 normal flagged as anomalous")
    results.record("vae_anomaly_detection",
                   n_anom_flagged > 0,  # at least some anomalies caught
                   f"{n_anom_flagged}/{len(x_anomalous)} anomalies detected")

    # Single sample test
    err_val, is_anom = is_anomalous(vae, x_anomalous[0], threshold)
    results.record("vae_single_inference",
                   isinstance(err_val, float) and isinstance(is_anom, bool),
                   f"error={err_val:.4f}, anomalous={is_anom}")


# ─── 3. DQN Policy Optimizer ─────────────────────────────────────────────────

def test_dqn(results: TestResults, work_dir: str) -> None:
    """Train DQN in simulated environment and verify action selection."""
    from model.dqn import DQN, MountLifecycleEnv, train_dqn, select_action, get_action_name
    from model.config import DQN_STATE_DIM, DQN_N_ACTIONS

    print("\n" + "=" * 60)
    print("3. DQN Policy Optimizer")
    print("=" * 60)

    # Wrap MountLifecycleEnv with a step limit (original never terminates)
    class BoundedMountEnv(MountLifecycleEnv):
        def __init__(self, max_steps: int = 20):
            super().__init__()
            self.max_steps = max_steps
            self._step_count = 0

        def reset(self):
            self._step_count = 0
            return super().reset()

        def step(self, action):
            self._step_count += 1
            next_state, reward, _, info = super().step(action)
            done = self._step_count >= self.max_steps
            return next_state, reward, done, info

    env = BoundedMountEnv(max_steps=20)
    results.record("dqn_env_init",
                   env.state_dim == DQN_STATE_DIM and env.n_actions == DQN_N_ACTIONS,
                   f"state_dim={env.state_dim}, n_actions={env.n_actions}")

    # Train (10 episodes for speed)
    print("    Training DQN (10 episodes, 20 steps each)...")
    policy_net, target_net = train_dqn(
        env,
        episodes=10,
        batch_size=16,
        epsilon_decay_steps=50,
        verbose=False,
    )
    results.record("dqn_training", policy_net is not None and target_net is not None, "trained")

    # Save and reload
    weights_path = os.path.join(work_dir, "dqn_test.weights.h5")
    policy_net.save_weights(weights_path)
    results.record("dqn_save_weights", os.path.exists(weights_path), weights_path)

    loaded_net = DQN(DQN_STATE_DIM, DQN_N_ACTIONS)
    dummy = np.zeros((1, DQN_STATE_DIM), dtype=np.float32)
    loaded_net(dummy)
    loaded_net.load_weights(weights_path)
    results.record("dqn_load_weights", True, "loaded successfully")

    # Inference
    state = env.reset()
    action = select_action(loaded_net, state)
    action_name = get_action_name(action)
    results.record("dqn_inference",
                   0 <= action < DQN_N_ACTIONS,
                   f"action={action} ({action_name})")

    # Q-values shape
    q_vals = loaded_net(state.reshape(1, -1)).numpy()[0]
    results.record("dqn_q_values_shape",
                   q_vals.shape == (DQN_N_ACTIONS,),
                   f"shape={q_vals.shape}, range=[{q_vals.min():.3f}, {q_vals.max():.3f}]")

    # Batch inference
    batch_states = np.random.randn(8, DQN_STATE_DIM).astype(np.float32)
    batch_q = loaded_net(batch_states).numpy()
    results.record("dqn_batch_inference",
                   batch_q.shape == (8, DQN_N_ACTIONS),
                   f"batch_shape={batch_q.shape}")

    # Test with pre-generated episode data
    dqn_data = generate_dqn_episodes(n_episodes=5, steps_per_episode=10)
    test_states = dqn_data["states"][:10]
    test_q = loaded_net(test_states).numpy()
    test_actions = np.argmax(test_q, axis=1)
    results.record("dqn_mock_data_inference",
                   len(test_actions) == 10 and all(0 <= a < DQN_N_ACTIONS for a in test_actions),
                   f"actions={test_actions.tolist()}")


# ─── 4. Server Selector ──────────────────────────────────────────────────────

def test_server_selector(results: TestResults, work_dir: str) -> None:
    """Train server selector and verify server selection."""
    from model.server_selector import (
        ServerSelectorDQN,
        NFSServerEnv,
        train_server_selector,
    )
    from model.config import SELECTOR_NUM_SERVERS, SELECTOR_NUM_POLICIES

    print("\n" + "=" * 60)
    print("4. Server Selector DQN")
    print("=" * 60)

    env = NFSServerEnv(num_servers=SELECTOR_NUM_SERVERS, num_policies=SELECTOR_NUM_POLICIES)
    results.record("selector_env_init",
                   env.state_dim == 3 * SELECTOR_NUM_SERVERS + SELECTOR_NUM_POLICIES,
                   f"state_dim={env.state_dim}, n_actions={env.n_actions}")

    # Train (10 episodes, 20 steps each)
    print("    Training server selector (10 episodes)...")
    policy_net, target_net = train_server_selector(
        env,
        episodes=10,
        steps_per_episode=20,
        batch_size=16,
        epsilon_decay_steps=100,
        verbose=False,
    )
    results.record("selector_training", policy_net is not None, "trained")

    # Save and reload
    weights_path = os.path.join(work_dir, "selector_test.weights.h5")
    policy_net.save_weights(weights_path)
    results.record("selector_save_weights", os.path.exists(weights_path), weights_path)

    loaded_net = ServerSelectorDQN(env.state_dim, env.n_actions)
    dummy = np.zeros((1, env.state_dim), dtype=np.float32)
    loaded_net(dummy)
    loaded_net.load_weights(weights_path)
    results.record("selector_load_weights", True, "loaded successfully")

    # Inference with mock selector data
    sel_data = generate_server_selector_data(n_requests=10, num_servers=SELECTOR_NUM_SERVERS)
    telemetry = sel_data["telemetry"]
    predicted_load = sel_data["predicted_load"]
    connections = sel_data["connections"]
    policy_indices = sel_data["policy_indices"]

    correct = 0
    for i in range(10):
        # Build state (simplified — no VAE health scoring)
        health_placeholder = telemetry[i, :, 0] / 100.0  # normalized response time as proxy
        conn_norm = connections[i] / max(connections[i].max(), 1.0)
        policy_oh = np.zeros(SELECTOR_NUM_POLICIES, dtype=np.float32)
        policy_oh[policy_indices[i]] = 1.0

        state = np.concatenate([
            health_placeholder,
            predicted_load[i],
            conn_norm,
            policy_oh,
        ]).astype(np.float32)

        q_vals = loaded_net(state.reshape(1, -1)).numpy()[0]
        selected = int(np.argmax(q_vals))

        if selected == sel_data["oracle_server"][i]:
            correct += 1

    results.record("selector_inference",
                   True,  # just verifying it runs
                   f"oracle agreement: {correct}/10")
    results.record("selector_q_values",
                   q_vals.shape == (SELECTOR_NUM_SERVERS,),
                   f"shape={q_vals.shape}")


# ─── 5. Integration: VAE + Server Selector ───────────────────────────────────

def test_vae_selector_integration(results: TestResults, work_dir: str) -> None:
    """Test end-to-end: VAE health scoring feeds into server selection."""
    from model.vae import train_vae_model, reconstruction_errors, fit_threshold
    from model.server_selector import (
        ServerSelectorDQN,
        NFSServerEnv,
        VAEHealthScorer,
        select_server,
        train_server_selector,
    )
    from model.config import SELECTOR_NUM_SERVERS, SELECTOR_NUM_POLICIES

    print("\n" + "=" * 60)
    print("5. Integration: VAE + Server Selector")
    print("=" * 60)

    # Train a minimal VAE
    vae_data = generate_vae_data(n_normal=100, n_anomalous=10)
    print("    Training VAE (1 epoch)...")
    vae = train_vae_model(vae_data["x_train"], epochs=1, batch_size=32)
    errors = reconstruction_errors(vae, vae_data["x_train"])
    threshold = fit_threshold(errors, 95.0)

    # Train a minimal server selector
    env = NFSServerEnv(num_servers=SELECTOR_NUM_SERVERS, num_policies=SELECTOR_NUM_POLICIES)
    print("    Training server selector (5 episodes)...")
    policy_net, _ = train_server_selector(
        env, episodes=5, steps_per_episode=10, batch_size=16,
        epsilon_decay_steps=30, verbose=False,
    )

    # Create VAE health scorer
    scorer = VAEHealthScorer(vae, threshold)

    # Generate a test request
    sel_data = generate_server_selector_data(n_requests=1, num_servers=SELECTOR_NUM_SERVERS)

    # Normalize telemetry to match VAE training range
    raw_telemetry = sel_data["telemetry"][0]  # (8, 11)
    norm_min = vae_data["norm_min"]
    norm_range = vae_data["norm_range"]
    telemetry_normed = (raw_telemetry - norm_min) / norm_range

    pred_load = sel_data["predicted_load"][0]
    conns = sel_data["connections"][0]
    policy_oh = np.zeros(SELECTOR_NUM_POLICIES, dtype=np.float32)
    policy_oh[sel_data["policy_indices"][0]] = 1.0

    # End-to-end selection
    server_idx, q_vals = select_server(
        policy_net, scorer, telemetry_normed, pred_load, conns, policy_oh,
    )

    results.record("integration_select_server",
                   0 <= server_idx < SELECTOR_NUM_SERVERS,
                   f"selected server {server_idx}")
    results.record("integration_q_values",
                   q_vals.shape == (SELECTOR_NUM_SERVERS,),
                   f"q_values range=[{q_vals.min():.3f}, {q_vals.max():.3f}]")

    # Health scores sanity
    health = scorer.score_servers(telemetry_normed.astype(np.float32))
    results.record("integration_health_scores",
                   health.shape == (SELECTOR_NUM_SERVERS,) and (health >= 0).all(),
                   f"health range=[{health.min():.3f}, {health.max():.3f}]")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    results = TestResults()
    work_dir = tempfile.mkdtemp(prefix="mbroker_test_")
    print(f"Work directory: {work_dir}")

    try:
        test_predictor(results, work_dir)
        test_vae(results, work_dir)
        test_dqn(results, work_dir)
        test_server_selector(results, work_dir)
        test_vae_selector_integration(results, work_dir)
    except Exception as e:
        print(f"\nFATAL: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)

    all_passed = results.summary()
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
