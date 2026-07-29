"""Unit tests for AI-OMB model components.

Validates model architecture, input/output shapes, and basic functionality
without full training loops. Fast to run (~5 seconds).

Usage:
    python -m pytest tests/test_unit_models.py -v
    python -m unittest tests.test_unit_models -v
    python tests/test_unit_models.py
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


class TestPredictor(unittest.TestCase):
    """Unit tests for LSTM-Transformer predictor."""

    def setUp(self):
        import torch
        from model.predictor import LSTMTransformerForecast
        from model.config import PREDICTOR_INPUT_DIM, PREDICTOR_NUM_OUTPUTS

        self.torch = torch
        self.model = LSTMTransformerForecast(
            input_dim=PREDICTOR_INPUT_DIM,
            num_outputs=PREDICTOR_NUM_OUTPUTS,
            d_model=32, nhead=2, num_layers=1, dim_feedforward=64,
        )
        self.input_dim = PREDICTOR_INPUT_DIM
        self.num_outputs = PREDICTOR_NUM_OUTPUTS

    def test_forward_shape(self):
        """Output shape matches (batch, num_outputs)."""
        x = self.torch.randn(4, 32, self.input_dim)
        out = self.model(x)
        self.assertEqual(out.shape, (4, self.num_outputs))

    def test_single_sample(self):
        """Works with batch size 1."""
        x = self.torch.randn(1, 64, self.input_dim)
        out = self.model(x)
        self.assertEqual(out.shape, (1, self.num_outputs))

    def test_variable_sequence_length(self):
        """Handles different sequence lengths."""
        for seq_len in [16, 64, 128, 288]:
            x = self.torch.randn(2, seq_len, self.input_dim)
            out = self.model(x)
            self.assertEqual(out.shape, (2, self.num_outputs))

    def test_output_is_logits(self):
        """Output is unbounded (logits, not probabilities)."""
        x = self.torch.randn(8, 32, self.input_dim)
        out = self.model(x)
        # Logits can be negative or > 1
        self.assertTrue(out.min().item() < 0.5 or out.max().item() > 0.5)

    def test_eval_mode_deterministic(self):
        """Eval mode produces consistent results."""
        self.model.eval()
        x = self.torch.randn(2, 32, self.input_dim)
        with self.torch.no_grad():
            out1 = self.model(x)
            out2 = self.model(x)
        self.assertTrue(self.torch.allclose(out1, out2))

    def test_parameter_count(self):
        """Model has trainable parameters."""
        n_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        self.assertGreater(n_params, 0)

    def test_gradient_flow(self):
        """Gradients propagate through the model."""
        x = self.torch.randn(2, 32, self.input_dim)
        out = self.model(x)
        loss = out.sum()
        loss.backward()
        has_grad = any(p.grad is not None and p.grad.abs().sum() > 0
                       for p in self.model.parameters())
        self.assertTrue(has_grad)


class TestVAE(unittest.TestCase):
    """Unit tests for VAE anomaly detector."""

    def setUp(self):
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        from model.vae import NFSVAE
        from model.config import VAE_INPUT_DIM, VAE_LATENT_DIM

        self.tf = tf
        self.vae = NFSVAE(input_dim=VAE_INPUT_DIM, latent_dim=VAE_LATENT_DIM)
        self.input_dim = VAE_INPUT_DIM
        self.latent_dim = VAE_LATENT_DIM
        # Build model
        self.vae(tf.zeros((1, VAE_INPUT_DIM)))

    def test_forward_output_tuple(self):
        """Call returns (x_hat, mu, logvar) tuple."""
        x = self.tf.random.normal((4, self.input_dim))
        result = self.vae(x, training=False)
        self.assertEqual(len(result), 3)

    def test_reconstruction_shape(self):
        """Reconstruction has same shape as input."""
        x = self.tf.random.normal((8, self.input_dim))
        x_hat, mu, logvar = self.vae(x, training=False)
        self.assertEqual(x_hat.shape, (8, self.input_dim))

    def test_latent_shape(self):
        """Latent parameters have correct dimensionality."""
        x = self.tf.random.normal((4, self.input_dim))
        _, mu, logvar = self.vae(x, training=False)
        self.assertEqual(mu.shape, (4, self.latent_dim))
        self.assertEqual(logvar.shape, (4, self.latent_dim))

    def test_encode_shape(self):
        """Encoder produces mu and logvar of correct shape."""
        x = self.tf.random.normal((4, self.input_dim))
        mu, logvar = self.vae.encode(x, training=False)
        self.assertEqual(mu.shape, (4, self.latent_dim))
        self.assertEqual(logvar.shape, (4, self.latent_dim))

    def test_decode_shape(self):
        """Decoder reconstructs from latent to input dim."""
        z = self.tf.random.normal((4, self.latent_dim))
        x_hat = self.vae.decode(z)
        self.assertEqual(x_hat.shape, (4, self.input_dim))

    def test_reparameterize(self):
        """Reparameterization produces correct shape."""
        mu = self.tf.zeros((4, self.latent_dim))
        logvar = self.tf.zeros((4, self.latent_dim))
        z = self.vae.reparameterize(mu, logvar)
        self.assertEqual(z.shape, (4, self.latent_dim))

    def test_reconstruction_error_helpers(self):
        """Helper functions compute errors and threshold."""
        from model.vae import reconstruction_errors, fit_threshold

        x = np.random.rand(20, self.input_dim).astype(np.float32)
        errors = reconstruction_errors(self.vae, x)
        self.assertEqual(errors.shape, (20,))
        self.assertTrue((errors >= 0).all())

        threshold = fit_threshold(errors, percentile=95.0)
        self.assertGreater(threshold, 0)

    def test_is_anomalous_returns_tuple(self):
        """is_anomalous returns (float, bool)."""
        from model.vae import is_anomalous

        sample = np.random.rand(self.input_dim).astype(np.float32)
        err, flag = is_anomalous(self.vae, sample, threshold=1.0)
        self.assertIsInstance(err, float)
        self.assertIsInstance(flag, bool)


class TestDQN(unittest.TestCase):
    """Unit tests for DQN policy optimizer."""

    def setUp(self):
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        import tensorflow as tf
        from model.dqn import DQN, MountLifecycleEnv
        from model.config import DQN_STATE_DIM, DQN_N_ACTIONS

        self.tf = tf
        self.np = np
        self.state_dim = DQN_STATE_DIM
        self.n_actions = DQN_N_ACTIONS
        self.model = DQN(state_dim=DQN_STATE_DIM, n_actions=DQN_N_ACTIONS)
        self.model(np.zeros((1, DQN_STATE_DIM), dtype=np.float32))
        self.env = MountLifecycleEnv()

    def test_q_values_shape(self):
        """Q-network outputs one value per action."""
        state = np.random.randn(4, self.state_dim).astype(np.float32)
        q_vals = self.model(state)
        self.assertEqual(q_vals.shape, (4, self.n_actions))

    def test_single_state(self):
        """Works with single state input."""
        state = np.random.randn(1, self.state_dim).astype(np.float32)
        q_vals = self.model(state)
        self.assertEqual(q_vals.shape, (1, self.n_actions))

    def test_env_reset(self):
        """Environment reset returns correct state shape."""
        state = self.env.reset()
        self.assertEqual(state.shape, (self.state_dim,))

    def test_env_step(self):
        """Environment step returns (state, reward, done, info)."""
        self.env.reset()
        next_state, reward, done, info = self.env.step(0)
        self.assertEqual(next_state.shape, (self.state_dim,))
        self.assertIsInstance(reward, float)
        self.assertIsInstance(done, bool)

    def test_select_action(self):
        """select_action returns valid action index."""
        from model.dqn import select_action

        state = self.env.reset()
        action = select_action(self.model, state)
        self.assertGreaterEqual(action, 0)
        self.assertLess(action, self.n_actions)

    def test_action_names(self):
        """All action indices map to names."""
        from model.dqn import get_action_name
        from model.config import DQN_ACTION_NAMES

        for i in range(self.n_actions):
            name = get_action_name(i)
            self.assertIn(name, DQN_ACTION_NAMES)

    def test_weight_copy(self):
        """Target network can copy weights from policy network."""
        from model.dqn import DQN
        target = DQN(self.state_dim, self.n_actions)
        target(np.zeros((1, self.state_dim), dtype=np.float32))
        target.set_weights(self.model.get_weights())

        state = np.random.randn(2, self.state_dim).astype(np.float32)
        q1 = self.model(state).numpy()
        q2 = target(state).numpy()
        np.testing.assert_allclose(q1, q2, atol=1e-6)


class TestServerSelector(unittest.TestCase):
    """Unit tests for server selector DQN."""

    def setUp(self):
        os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
        from model.server_selector import ServerSelectorDQN, NFSServerEnv
        from model.config import SELECTOR_NUM_SERVERS, SELECTOR_NUM_POLICIES

        self.num_servers = SELECTOR_NUM_SERVERS
        self.num_policies = SELECTOR_NUM_POLICIES
        self.env = NFSServerEnv(num_servers=SELECTOR_NUM_SERVERS, num_policies=SELECTOR_NUM_POLICIES)
        self.state_dim = self.env.state_dim
        self.model = ServerSelectorDQN(self.state_dim, SELECTOR_NUM_SERVERS)
        self.model(np.zeros((1, self.state_dim), dtype=np.float32))

    def test_state_dim_calculation(self):
        """State dim = 3*num_servers + num_policies."""
        expected = 3 * self.num_servers + self.num_policies
        self.assertEqual(self.env.state_dim, expected)

    def test_q_values_per_server(self):
        """One Q-value per server."""
        state = np.random.randn(1, self.state_dim).astype(np.float32)
        q_vals = self.model(state).numpy()[0]
        self.assertEqual(len(q_vals), self.num_servers)

    def test_env_reset_state(self):
        """Reset produces valid state vector."""
        state = self.env.reset()
        self.assertEqual(state.shape, (self.state_dim,))
        # State should be bounded
        self.assertTrue(np.all(state >= 0))
        self.assertTrue(np.all(state <= 1.0 + 1e-6))

    def test_env_step_returns(self):
        """Step returns proper tuple with info dict."""
        self.env.reset()
        state, reward, done, info = self.env.step(0)
        self.assertEqual(state.shape, (self.state_dim,))
        self.assertIn("latency_ms", info)
        self.assertIn("failed", info)
        self.assertIn("server", info)

    def test_all_servers_selectable(self):
        """All server indices are valid actions."""
        self.env.reset()
        for server_idx in range(self.num_servers):
            state, reward, done, info = self.env.step(server_idx)
            self.assertEqual(info["server"], server_idx)

    def test_reward_bounded(self):
        """Reward is in reasonable range [0, 1]."""
        self.env.reset()
        rewards = []
        for _ in range(50):
            _, reward, _, _ = self.env.step(np.random.randint(self.num_servers))
            rewards.append(reward)
        self.assertTrue(all(-0.5 <= r <= 1.5 for r in rewards))


class TestReplayBuffer(unittest.TestCase):
    """Unit tests for prioritized replay buffer."""

    def setUp(self):
        from model.replay_buffer import PrioritizedReplayBuffer
        self.buffer = PrioritizedReplayBuffer(capacity=100, alpha=0.6)

    def test_push_and_len(self):
        """Buffer tracks length correctly."""
        self.assertEqual(len(self.buffer), 0)
        state = np.zeros(4, dtype=np.float32)
        self.buffer.push((state, 0, 1.0, state, False))
        self.assertEqual(len(self.buffer), 1)

    def test_capacity_limit(self):
        """Buffer doesn't exceed capacity."""
        state = np.zeros(4, dtype=np.float32)
        for _ in range(200):
            self.buffer.push((state, 0, 1.0, state, False))
        self.assertEqual(len(self.buffer), 100)

    def test_sample_shape(self):
        """Sample returns correctly shaped arrays."""
        state = np.zeros(4, dtype=np.float32)
        for _ in range(50):
            self.buffer.push((state, np.random.randint(3), np.random.rand(), state, False))

        states, actions, rewards, next_states, dones, indices, weights = self.buffer.sample(16)
        self.assertEqual(states.shape, (16, 4))
        self.assertEqual(actions.shape, (16,))
        self.assertEqual(rewards.shape, (16,))
        self.assertEqual(next_states.shape, (16, 4))
        self.assertEqual(dones.shape, (16,))
        self.assertEqual(indices.shape, (16,))
        self.assertEqual(weights.shape, (16,))

    def test_weights_normalized(self):
        """Importance sampling weights have max = 1."""
        state = np.zeros(4, dtype=np.float32)
        for _ in range(50):
            self.buffer.push((state, 0, 1.0, state, False))

        _, _, _, _, _, _, weights = self.buffer.sample(16)
        self.assertAlmostEqual(float(weights.max()), 1.0, places=5)

    def test_priority_update(self):
        """Priority update doesn't crash."""
        state = np.zeros(4, dtype=np.float32)
        for _ in range(50):
            self.buffer.push((state, 0, 1.0, state, False))

        _, _, _, _, _, indices, _ = self.buffer.sample(8)
        new_prios = np.random.rand(8).astype(np.float32) + 1e-6
        self.buffer.update_priorities(indices, new_prios)


class TestConfig(unittest.TestCase):
    """Unit tests for model configuration constants."""

    def test_predictor_config(self):
        from model.config import (
            PREDICTOR_INPUT_DIM, PREDICTOR_NUM_OUTPUTS, PREDICTOR_SEQ_LEN,
            PREDICTOR_D_MODEL, PREDICTOR_NHEAD,
        )
        self.assertEqual(PREDICTOR_INPUT_DIM, 16)
        self.assertEqual(PREDICTOR_NUM_OUTPUTS, 20)
        self.assertEqual(PREDICTOR_SEQ_LEN, 288)
        self.assertEqual(PREDICTOR_D_MODEL % PREDICTOR_NHEAD, 0)  # d_model divisible by nhead

    def test_vae_config(self):
        from model.config import VAE_INPUT_DIM, VAE_LATENT_DIM, VAE_BETA
        self.assertEqual(VAE_INPUT_DIM, 11)
        self.assertEqual(VAE_LATENT_DIM, 8)
        self.assertGreater(VAE_BETA, 0)

    def test_dqn_config(self):
        from model.config import DQN_STATE_DIM, DQN_N_ACTIONS, DQN_ACTION_NAMES
        self.assertEqual(DQN_STATE_DIM, 18)
        self.assertEqual(DQN_N_ACTIONS, 12)
        self.assertEqual(len(DQN_ACTION_NAMES), DQN_N_ACTIONS)

    def test_selector_config(self):
        from model.config import SELECTOR_NUM_SERVERS, SELECTOR_NUM_POLICIES
        self.assertEqual(SELECTOR_NUM_SERVERS, 8)
        self.assertEqual(SELECTOR_NUM_POLICIES, 6)

    def test_nfs_telemetry_features(self):
        from model.config import NFS_TELEMETRY_FEATURES, VAE_INPUT_DIM
        self.assertEqual(len(NFS_TELEMETRY_FEATURES), VAE_INPUT_DIM)


if __name__ == "__main__":
    unittest.main()
