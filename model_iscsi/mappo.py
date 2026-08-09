"""Multi-Agent Proximal Policy Optimization (MAPPO) for iSCSI pod coordination.

Two cooperating agents with shared reward:
    - Mount Pod Agent: Manages iSCSI sessions, LUN export, multipath, caching
    - Compute Pod Agent: Manages overlay sandboxes, copy-up, override_uid policy

Both use continuous action spaces with PPO clipped objective and Generalized
Advantage Estimation (GAE). Agents share a centralized critic (CTDE paradigm:
Centralized Training, Decentralized Execution).

Reference: Yu et al., "The Surprising Effectiveness of PPO in Cooperative
Multi-Agent Games" (NeurIPS 2022).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

from model_iscsi.config import (
    COMPUTE_POD_ACTION_DIM,
    COMPUTE_POD_STATE_DIM,
    MAPPO_BATCH_SIZE,
    MAPPO_CLIP_EPS,
    MAPPO_ENTROPY_COEF,
    MAPPO_GAE_LAMBDA,
    MAPPO_GAMMA,
    MAPPO_LEARNING_RATE,
    MAPPO_EPOCHS_PER_UPDATE,
    MAPPO_VALUE_COEF,
    MOUNT_POD_ACTION_DIM,
    MOUNT_POD_STATE_DIM,
)


# ─── Actor Network ───────────────────────────────────────────────────────────


class PPOActor(nn.Module):
    """Gaussian policy network for continuous actions.

    Outputs mean and log_std for a diagonal Gaussian distribution.

    Args:
        state_dim: Observation dimensionality.
        action_dim: Action space dimensionality.
        hidden_dim: Hidden layer size.
    """

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, action_dim)
        self.log_std_head = nn.Linear(hidden_dim, action_dim)

        # Initialize output heads with small weights for stable training
        nn.init.orthogonal_(self.mu_head.weight, gain=0.01)
        nn.init.orthogonal_(self.log_std_head.weight, gain=0.01)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute action distribution parameters.

        Returns:
            (mu, log_std) — both of shape (batch, action_dim).
        """
        h = self.net(state)
        mu = self.mu_head(h)
        log_std = self.log_std_head(h).clamp(-5.0, 2.0)
        return mu, log_std

    def get_distribution(self, state: torch.Tensor) -> Normal:
        """Get action distribution for given state."""
        mu, log_std = self.forward(state)
        return Normal(mu, log_std.exp())

    def sample_action(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample action and compute log probability.

        Returns:
            (action, log_prob) — action in [-1, 1] via tanh squashing.
        """
        dist = self.get_distribution(state)
        raw_action = dist.rsample()
        action = torch.tanh(raw_action)

        # Tanh squashing correction for log prob
        log_prob = dist.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        return action, log_prob

    def evaluate_actions(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log prob and entropy for given state-action pairs."""
        dist = self.get_distribution(state)
        # Inverse tanh to recover raw action
        raw_action = torch.atanh(action.clamp(-0.999, 0.999))
        log_prob = dist.log_prob(raw_action) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        entropy = dist.entropy().sum(dim=-1, keepdim=True)
        return log_prob, entropy


# ─── Centralized Critic ──────────────────────────────────────────────────────


class CentralizedCritic(nn.Module):
    """Value network that observes joint state of both agents (CTDE).

    Args:
        joint_state_dim: Combined observation dimension of both agents.
        hidden_dim: Hidden layer size.
    """

    def __init__(
        self, joint_state_dim: int = MOUNT_POD_STATE_DIM + COMPUTE_POD_STATE_DIM,
        hidden_dim: int = 256,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(joint_state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        # Initialize with orthogonal weights
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))

    def forward(self, joint_state: torch.Tensor) -> torch.Tensor:
        """Compute state value. Returns shape (batch, 1)."""
        return self.net(joint_state)


# ─── Rollout Buffer ──────────────────────────────────────────────────────────


class RolloutBuffer:
    """GAE-based rollout buffer for on-policy PPO training.

    Stores trajectories and computes advantages using Generalized
    Advantage Estimation.
    """

    def __init__(self) -> None:
        self.states: list = []
        self.actions: list = []
        self.log_probs: list = []
        self.rewards: list = []
        self.values: list = []
        self.dones: list = []
        self.joint_states: list = []

    def push(
        self,
        state: np.ndarray,
        action: np.ndarray,
        log_prob: float,
        reward: float,
        value: float,
        done: bool,
        joint_state: np.ndarray,
    ) -> None:
        """Store one transition."""
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.values.append(value)
        self.dones.append(done)
        self.joint_states.append(joint_state)

    def compute_gae(
        self,
        last_value: float,
        gamma: float = MAPPO_GAMMA,
        lam: float = MAPPO_GAE_LAMBDA,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute GAE advantages and returns.

        Returns:
            (advantages, returns) as numpy arrays.
        """
        n = len(self.rewards)
        advantages = np.zeros(n, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(n)):
            if t == n - 1:
                next_value = last_value
                next_non_terminal = 1.0 - float(self.dones[t])
            else:
                next_value = self.values[t + 1]
                next_non_terminal = 1.0 - float(self.dones[t])

            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            advantages[t] = last_gae = delta + gamma * lam * next_non_terminal * last_gae

        returns = advantages + np.array(self.values, dtype=np.float32)
        return advantages, returns

    def get_tensors(
        self, last_value: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute GAE and return all data as tensors.

        Returns:
            (states, actions, old_log_probs, advantages, returns, joint_states).
        """
        advantages, returns = self.compute_gae(last_value)

        states = torch.tensor(np.stack(self.states), dtype=torch.float32)
        actions = torch.tensor(np.stack(self.actions), dtype=torch.float32)
        old_log_probs = torch.tensor(self.log_probs, dtype=torch.float32).unsqueeze(-1)
        advs = torch.tensor(advantages, dtype=torch.float32).unsqueeze(-1)
        rets = torch.tensor(returns, dtype=torch.float32).unsqueeze(-1)
        joint_s = torch.tensor(np.stack(self.joint_states), dtype=torch.float32)

        # Normalize advantages
        advs = (advs - advs.mean()) / (advs.std() + 1e-8)

        return states, actions, old_log_probs, advs, rets, joint_s

    def clear(self) -> None:
        """Clear all stored data."""
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.values.clear()
        self.dones.clear()
        self.joint_states.clear()

    def __len__(self) -> int:
        return len(self.rewards)


# ─── MAPPO Trainer ────────────────────────────────────────────────────────────


class MAPPOAgent:
    """Multi-Agent PPO with centralized critic for two cooperating agents.

    Args:
        mount_state_dim: Mount pod observation dimension.
        mount_action_dim: Mount pod action dimension.
        compute_state_dim: Compute pod observation dimension.
        compute_action_dim: Compute pod action dimension.
        lr: Learning rate.
        clip_eps: PPO clip epsilon.
        entropy_coef: Entropy bonus coefficient.
        value_coef: Value loss coefficient.
    """

    def __init__(
        self,
        mount_state_dim: int = MOUNT_POD_STATE_DIM,
        mount_action_dim: int = MOUNT_POD_ACTION_DIM,
        compute_state_dim: int = COMPUTE_POD_STATE_DIM,
        compute_action_dim: int = COMPUTE_POD_ACTION_DIM,
        lr: float = MAPPO_LEARNING_RATE,
        clip_eps: float = MAPPO_CLIP_EPS,
        entropy_coef: float = MAPPO_ENTROPY_COEF,
        value_coef: float = MAPPO_VALUE_COEF,
    ) -> None:
        self.clip_eps = clip_eps
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef

        # Mount Pod agent
        self.mount_actor = PPOActor(mount_state_dim, mount_action_dim)
        self.mount_buffer = RolloutBuffer()

        # Compute Pod agent
        self.compute_actor = PPOActor(compute_state_dim, compute_action_dim)
        self.compute_buffer = RolloutBuffer()

        # Shared centralized critic
        joint_dim = mount_state_dim + compute_state_dim
        self.critic = CentralizedCritic(joint_dim)

        # Optimizers
        self.actor_mount_opt = torch.optim.Adam(self.mount_actor.parameters(), lr=lr)
        self.actor_compute_opt = torch.optim.Adam(self.compute_actor.parameters(), lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)

    def select_mount_action(
        self, state: np.ndarray, joint_state: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        """Select mount pod action.

        Returns:
            (action, log_prob, value) tuple.
        """
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            js = torch.tensor(joint_state, dtype=torch.float32).unsqueeze(0)
            action, log_prob = self.mount_actor.sample_action(s)
            value = self.critic(js).item()
        return action.squeeze(0).numpy(), log_prob.item(), value

    def select_compute_action(
        self, state: np.ndarray, joint_state: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        """Select compute pod action.

        Returns:
            (action, log_prob, value) tuple.
        """
        with torch.no_grad():
            s = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            js = torch.tensor(joint_state, dtype=torch.float32).unsqueeze(0)
            action, log_prob = self.compute_actor.sample_action(s)
            value = self.critic(js).item()
        return action.squeeze(0).numpy(), log_prob.item(), value

    def update(self, epochs: int = MAPPO_EPOCHS_PER_UPDATE) -> dict:
        """Run PPO update for both agents using collected rollouts.

        Returns:
            Dict of training metrics.
        """
        if len(self.mount_buffer) == 0 or len(self.compute_buffer) == 0:
            return {}

        # Get last value for GAE computation
        with torch.no_grad():
            last_js = torch.tensor(
                self.mount_buffer.joint_states[-1], dtype=torch.float32
            ).unsqueeze(0)
            last_value = self.critic(last_js).item()

        mount_data = self.mount_buffer.get_tensors(last_value)
        compute_data = self.compute_buffer.get_tensors(last_value)

        metrics = {"mount_actor_loss": 0, "compute_actor_loss": 0, "critic_loss": 0}

        for _ in range(epochs):
            # Update mount actor
            m_loss = self._update_actor(
                self.mount_actor, self.actor_mount_opt,
                mount_data[0], mount_data[1], mount_data[2], mount_data[3],
            )
            metrics["mount_actor_loss"] += m_loss

            # Update compute actor
            c_loss = self._update_actor(
                self.compute_actor, self.actor_compute_opt,
                compute_data[0], compute_data[1], compute_data[2], compute_data[3],
            )
            metrics["compute_actor_loss"] += c_loss

            # Update centralized critic (using both agents' returns)
            v_loss = self._update_critic(mount_data[5], mount_data[4])
            metrics["critic_loss"] += v_loss

        # Normalize by epochs
        for k in metrics:
            metrics[k] /= epochs

        self.mount_buffer.clear()
        self.compute_buffer.clear()
        return metrics

    def _update_actor(
        self,
        actor: PPOActor,
        optimizer: torch.optim.Optimizer,
        states: torch.Tensor,
        actions: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
    ) -> float:
        """Single PPO actor update step."""
        log_probs, entropy = actor.evaluate_actions(states, actions)

        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        actor_loss = -torch.min(surr1, surr2).mean() - self.entropy_coef * entropy.mean()

        optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), 0.5)
        optimizer.step()

        return actor_loss.item()

    def _update_critic(
        self, joint_states: torch.Tensor, returns: torch.Tensor
    ) -> float:
        """Single critic update step."""
        values = self.critic(joint_states)
        critic_loss = self.value_coef * F.mse_loss(values, returns)

        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
        self.critic_opt.step()

        return critic_loss.item()

    def save(self, mount_path: str, compute_path: str, critic_path: str = "critic.pt") -> None:
        """Save all model weights."""
        torch.save({
            "actor": self.mount_actor.state_dict(),
        }, mount_path)
        torch.save({
            "actor": self.compute_actor.state_dict(),
        }, compute_path)
        torch.save({
            "critic": self.critic.state_dict(),
        }, critic_path)

    def load(self, mount_path: str, compute_path: str, critic_path: str = "critic.pt") -> None:
        """Load all model weights."""
        mount_ckpt = torch.load(mount_path, map_location="cpu", weights_only=True)
        self.mount_actor.load_state_dict(mount_ckpt["actor"])

        compute_ckpt = torch.load(compute_path, map_location="cpu", weights_only=True)
        self.compute_actor.load_state_dict(compute_ckpt["actor"])

        critic_ckpt = torch.load(critic_path, map_location="cpu", weights_only=True)
        self.critic.load_state_dict(critic_ckpt["critic"])
