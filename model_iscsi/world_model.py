"""Dreamer-style World Model for overlay sandbox planning.

Learns the dynamics of the iSCSI → mount pod → overlay chain to enable
imagination-based planning without expensive real rollouts. Particularly
important for predicting delayed cascading failures from override_uid
copy-up operations.

Architecture:
    RSSM (Recurrent State-Space Model):
        - Deterministic path: GRU for temporal coherence
        - Stochastic path: Learned prior/posterior for uncertainty
    Observation Model: Decodes latent state → predicted observations
    Reward Model: Predicts rewards from latent state
    Continue Model: Predicts episode termination probability

Reference: Hafner et al., "Dream to Control" (ICLR 2020),
           "Mastering Diverse Domains with World Models" (2023).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence

from model_iscsi.config import (
    COMPUTE_POD_ACTION_DIM,
    WM_HIDDEN_DIM,
    WM_IMAGINATION_HORIZON,
    WM_KL_WEIGHT,
    WM_LEARNING_RATE,
    WM_RECON_WEIGHT,
    WM_REWARD_WEIGHT,
    WM_STATE_DIM,
    WM_STOCHASTIC_DIM,
)


# ─── RSSM Components ─────────────────────────────────────────────────────────


class RSSM(nn.Module):
    """Recurrent State-Space Model.

    Maintains both deterministic (GRU hidden) and stochastic (sampled)
    latent state for rich dynamics modeling.

    Args:
        obs_dim: Observation embedding dimension.
        action_dim: Action dimension.
        det_dim: Deterministic state dimension (GRU hidden).
        stoch_dim: Stochastic state dimension.
        hidden_dim: MLP hidden layer size.
    """

    def __init__(
        self,
        obs_dim: int = WM_STATE_DIM,
        action_dim: int = COMPUTE_POD_ACTION_DIM,
        det_dim: int = WM_STATE_DIM,
        stoch_dim: int = WM_STOCHASTIC_DIM,
        hidden_dim: int = WM_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.det_dim = det_dim
        self.stoch_dim = stoch_dim

        # Prior: predict stochastic state from deterministic state alone
        self.prior_net = nn.Sequential(
            nn.Linear(det_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),  # mu + log_std
        )

        # Posterior: predict stochastic state from deterministic state + observation
        self.posterior_net = nn.Sequential(
            nn.Linear(det_dim + obs_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, 2 * stoch_dim),  # mu + log_std
        )

        # Deterministic transition: GRU(prev_det, prev_stoch, action)
        self.gru_input = nn.Linear(stoch_dim + action_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, det_dim)

    def initial_state(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return zero initial state.

        Returns:
            (det_state, stoch_state) both zeros.
        """
        device = next(self.parameters()).device
        det = torch.zeros(batch_size, self.det_dim, device=device)
        stoch = torch.zeros(batch_size, self.stoch_dim, device=device)
        return det, stoch

    def prior(self, det_state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute prior distribution from deterministic state.

        Returns:
            (mu, log_std) for the prior.
        """
        out = self.prior_net(det_state)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        return mu, log_std

    def posterior(
        self, det_state: torch.Tensor, obs_embed: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute posterior distribution from deterministic state + observation.

        Returns:
            (mu, log_std) for the posterior.
        """
        inp = torch.cat([det_state, obs_embed], dim=-1)
        out = self.posterior_net(inp)
        mu, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(-5.0, 2.0)
        return mu, log_std

    def deterministic_step(
        self,
        prev_det: torch.Tensor,
        prev_stoch: torch.Tensor,
        action: torch.Tensor,
    ) -> torch.Tensor:
        """Advance deterministic state one step.

        Args:
            prev_det: Previous deterministic state (batch, det_dim).
            prev_stoch: Previous stochastic state (batch, stoch_dim).
            action: Action taken (batch, action_dim).

        Returns:
            New deterministic state (batch, det_dim).
        """
        gru_in = F.elu(self.gru_input(torch.cat([prev_stoch, action], dim=-1)))
        return self.gru(gru_in, prev_det)

    def observe_step(
        self,
        prev_det: torch.Tensor,
        prev_stoch: torch.Tensor,
        action: torch.Tensor,
        obs_embed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """One step with observation (training time).

        Returns:
            (det_state, post_stoch, prior_mu, prior_logstd, post_mu, post_logstd).
        """
        det = self.deterministic_step(prev_det, prev_stoch, action)

        prior_mu, prior_logstd = self.prior(det)
        post_mu, post_logstd = self.posterior(det, obs_embed)

        # Sample from posterior
        post_dist = Normal(post_mu, post_logstd.exp())
        stoch = post_dist.rsample()

        return det, stoch, prior_mu, prior_logstd, post_mu, post_logstd

    def imagine_step(
        self,
        prev_det: torch.Tensor,
        prev_stoch: torch.Tensor,
        action: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """One step without observation (imagination/planning time).

        Returns:
            (det_state, stoch_state) sampled from prior.
        """
        det = self.deterministic_step(prev_det, prev_stoch, action)
        prior_mu, prior_logstd = self.prior(det)
        prior_dist = Normal(prior_mu, prior_logstd.exp())
        stoch = prior_dist.rsample()
        return det, stoch


# ─── Observation & Reward Decoders ────────────────────────────────────────────


class ObservationDecoder(nn.Module):
    """Decodes latent state back to observation space."""

    def __init__(
        self, det_dim: int = WM_STATE_DIM, stoch_dim: int = WM_STOCHASTIC_DIM,
        obs_dim: int = WM_STATE_DIM, hidden_dim: int = WM_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(det_dim + stoch_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, obs_dim),
        )

    def forward(self, det: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
        """Decode to predicted observation."""
        return self.net(torch.cat([det, stoch], dim=-1))


class RewardDecoder(nn.Module):
    """Predicts scalar reward from latent state."""

    def __init__(
        self, det_dim: int = WM_STATE_DIM, stoch_dim: int = WM_STOCHASTIC_DIM,
        hidden_dim: int = WM_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(det_dim + stoch_dim, hidden_dim),
            nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, det: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
        """Predict reward scalar."""
        return self.net(torch.cat([det, stoch], dim=-1))


class ContinueDecoder(nn.Module):
    """Predicts continuation probability (1 - done)."""

    def __init__(
        self, det_dim: int = WM_STATE_DIM, stoch_dim: int = WM_STOCHASTIC_DIM,
        hidden_dim: int = WM_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(det_dim + stoch_dim, hidden_dim // 2),
            nn.ELU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, det: torch.Tensor, stoch: torch.Tensor) -> torch.Tensor:
        """Predict continuation logit."""
        return self.net(torch.cat([det, stoch], dim=-1))


# ─── Observation Encoder ──────────────────────────────────────────────────────


class ObservationEncoder(nn.Module):
    """Encodes raw observations to embedding space for RSSM posterior."""

    def __init__(self, obs_dim: int = WM_STATE_DIM, embed_dim: int = WM_STATE_DIM) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, WM_HIDDEN_DIM),
            nn.ELU(),
            nn.Linear(WM_HIDDEN_DIM, embed_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


# ─── Full World Model ─────────────────────────────────────────────────────────


class WorldModel(nn.Module):
    """Dreamer-style world model for overlay sandbox dynamics.

    Learns to predict:
        - Next observation (iSCSI + overlay state)
        - Reward (end-to-end sandbox performance)
        - Episode continuation

    Used for imagination-based planning: the compute pod agent can
    "dream" multiple steps ahead to evaluate actions before execution.

    Args:
        obs_dim: Raw observation dimension.
        action_dim: Action dimension.
        det_dim: RSSM deterministic state size.
        stoch_dim: RSSM stochastic state size.
        hidden_dim: MLP hidden size.
    """

    def __init__(
        self,
        obs_dim: int = WM_STATE_DIM,
        action_dim: int = COMPUTE_POD_ACTION_DIM,
        det_dim: int = WM_STATE_DIM,
        stoch_dim: int = WM_STOCHASTIC_DIM,
        hidden_dim: int = WM_HIDDEN_DIM,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.det_dim = det_dim
        self.stoch_dim = stoch_dim

        self.encoder = ObservationEncoder(obs_dim, obs_dim)
        self.rssm = RSSM(obs_dim, action_dim, det_dim, stoch_dim, hidden_dim)
        self.obs_decoder = ObservationDecoder(det_dim, stoch_dim, obs_dim, hidden_dim)
        self.reward_decoder = RewardDecoder(det_dim, stoch_dim, hidden_dim)
        self.continue_decoder = ContinueDecoder(det_dim, stoch_dim, hidden_dim)

    def observe_sequence(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
    ) -> dict:
        """Process a sequence of observations for training.

        Args:
            observations: (batch, seq_len, obs_dim).
            actions: (batch, seq_len, action_dim).

        Returns:
            Dict containing all latent states, predictions, and distribution params.
        """
        batch_size, seq_len, _ = observations.shape

        det, stoch = self.rssm.initial_state(batch_size)

        all_det = []
        all_stoch = []
        all_prior_mu = []
        all_prior_logstd = []
        all_post_mu = []
        all_post_logstd = []

        for t in range(seq_len):
            obs_embed = self.encoder(observations[:, t])
            det, stoch, prior_mu, prior_logstd, post_mu, post_logstd = (
                self.rssm.observe_step(det, stoch, actions[:, t], obs_embed)
            )
            all_det.append(det)
            all_stoch.append(stoch)
            all_prior_mu.append(prior_mu)
            all_prior_logstd.append(prior_logstd)
            all_post_mu.append(post_mu)
            all_post_logstd.append(post_logstd)

        # Stack time dimension
        det_seq = torch.stack(all_det, dim=1)       # (batch, seq, det_dim)
        stoch_seq = torch.stack(all_stoch, dim=1)   # (batch, seq, stoch_dim)

        # Decode predictions
        obs_pred = self.obs_decoder(det_seq, stoch_seq)
        reward_pred = self.reward_decoder(det_seq, stoch_seq)
        continue_pred = self.continue_decoder(det_seq, stoch_seq)

        return {
            "det": det_seq,
            "stoch": stoch_seq,
            "obs_pred": obs_pred,
            "reward_pred": reward_pred,
            "continue_pred": continue_pred,
            "prior_mu": torch.stack(all_prior_mu, dim=1),
            "prior_logstd": torch.stack(all_prior_logstd, dim=1),
            "post_mu": torch.stack(all_post_mu, dim=1),
            "post_logstd": torch.stack(all_post_logstd, dim=1),
        }

    def imagine(
        self,
        initial_det: torch.Tensor,
        initial_stoch: torch.Tensor,
        policy: nn.Module,
        horizon: int = WM_IMAGINATION_HORIZON,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Imagine future trajectories using learned dynamics.

        Args:
            initial_det: Starting deterministic state (batch, det_dim).
            initial_stoch: Starting stochastic state (batch, stoch_dim).
            policy: Actor network that maps state → action.
            horizon: Number of steps to imagine.

        Returns:
            (imagined_rewards, imagined_continues, imagined_states)
            Each of shape (batch, horizon, ...).
        """
        det = initial_det
        stoch = initial_stoch

        imagined_rewards = []
        imagined_continues = []
        imagined_features = []

        for _ in range(horizon):
            # Get action from policy
            state_feat = torch.cat([det, stoch], dim=-1)
            imagined_features.append(state_feat)

            with torch.no_grad():
                # Policy outputs (mu, log_std); sample action
                action_mu, action_logstd = policy(
                    torch.cat([det, stoch], dim=-1)
                )
                action = torch.tanh(Normal(action_mu, action_logstd.exp()).rsample())

            # Step dynamics
            det, stoch = self.rssm.imagine_step(det, stoch, action)

            # Predict reward and continuation
            reward = self.reward_decoder(det, stoch)
            cont = torch.sigmoid(self.continue_decoder(det, stoch))

            imagined_rewards.append(reward)
            imagined_continues.append(cont)

        return (
            torch.stack(imagined_rewards, dim=1),
            torch.stack(imagined_continues, dim=1),
            torch.stack(imagined_features, dim=1),
        )

    def compute_loss(
        self,
        observations: torch.Tensor,
        actions: torch.Tensor,
        rewards: torch.Tensor,
        continues: torch.Tensor,
    ) -> Tuple[torch.Tensor, dict]:
        """Compute world model training loss.

        Args:
            observations: (batch, seq_len, obs_dim).
            actions: (batch, seq_len, action_dim).
            rewards: (batch, seq_len, 1).
            continues: (batch, seq_len, 1) — 1 if episode continues, 0 if done.

        Returns:
            (total_loss, metrics_dict).
        """
        result = self.observe_sequence(observations, actions)

        # Reconstruction loss
        recon_loss = F.mse_loss(result["obs_pred"], observations)

        # KL divergence between posterior and prior
        prior_dist = Normal(result["prior_mu"], result["prior_logstd"].exp())
        post_dist = Normal(result["post_mu"], result["post_logstd"].exp())
        kl_loss = kl_divergence(post_dist, prior_dist).sum(dim=-1).mean()

        # Reward prediction loss
        reward_loss = F.mse_loss(result["reward_pred"], rewards)

        # Continue prediction loss (binary cross-entropy)
        continue_loss = F.binary_cross_entropy_with_logits(
            result["continue_pred"], continues
        )

        total_loss = (
            WM_RECON_WEIGHT * recon_loss
            + WM_KL_WEIGHT * kl_loss
            + WM_REWARD_WEIGHT * reward_loss
            + continue_loss
        )

        metrics = {
            "recon_loss": recon_loss.item(),
            "kl_loss": kl_loss.item(),
            "reward_loss": reward_loss.item(),
            "continue_loss": continue_loss.item(),
            "total_loss": total_loss.item(),
        }

        return total_loss, metrics
