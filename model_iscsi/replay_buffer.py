"""Shared replay buffer for off-policy components."""

from __future__ import annotations

from typing import Tuple

import numpy as np


class SequenceReplayBuffer:
    """Replay buffer storing fixed-length trajectory sequences.

    Used by the world model for training on trajectory chunks.

    Args:
        capacity: Maximum number of sequences stored.
        seq_len: Fixed sequence length.
        obs_dim: Observation dimensionality.
        action_dim: Action dimensionality.
    """

    def __init__(
        self, capacity: int = 10_000, seq_len: int = 50,
        obs_dim: int = 30, action_dim: int = 7,
    ) -> None:
        self.capacity = capacity
        self.seq_len = seq_len
        self.pos = 0
        self.full = False

        self.observations = np.zeros((capacity, seq_len, obs_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, seq_len, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, seq_len, 1), dtype=np.float32)
        self.continues = np.zeros((capacity, seq_len, 1), dtype=np.float32)

    def push(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        continues: np.ndarray,
    ) -> None:
        """Store a single sequence."""
        self.observations[self.pos] = observations
        self.actions[self.pos] = actions
        self.rewards[self.pos] = rewards
        self.continues[self.pos] = continues

        self.pos = (self.pos + 1) % self.capacity
        if self.pos == 0:
            self.full = True

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Sample a batch of sequences.

        Returns:
            (observations, actions, rewards, continues) each of shape (batch, seq_len, ...).
        """
        n = self.capacity if self.full else self.pos
        indices = np.random.randint(0, n, size=batch_size)
        return (
            self.observations[indices],
            self.actions[indices],
            self.rewards[indices],
            self.continues[indices],
        )

    def __len__(self) -> int:
        return self.capacity if self.full else self.pos
