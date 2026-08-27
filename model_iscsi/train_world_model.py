"""Training script for the Dreamer-style World Model."""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch
import torch.optim as optim

from model_iscsi.config import WM_LEARNING_RATE, WM_WEIGHTS_FILE
from model_iscsi.environments import OverlaySandboxEnv
from model_iscsi.world_model import WorldModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


def load_or_collect_sequences(
    env: OverlaySandboxEnv,
    num_sequences: int = 500,
    seq_len: int = 50,
    data_dir: str | None = None,
) -> tuple:
    """Load World Model sequences from disk or collect them from the environment.

    Checks for ``<data_dir>/wm_sequences.npz`` (written by ``collect_data.py``).
    Falls back to synthetic rollouts when the file is absent.
    """
    npz_path = os.path.join(data_dir, "wm_sequences.npz") if data_dir else None
    if npz_path and os.path.exists(npz_path):
        log.info("Loading World Model sequences from %s", npz_path)
        d = np.load(npz_path)
        return d["observations"], d["actions"], d["rewards"], d["continues"]

    log.info("Collecting synthetic World Model sequences...")
    return collect_sequences(env, num_sequences, seq_len)


def collect_sequences(
    env: OverlaySandboxEnv, num_sequences: int = 500, seq_len: int = 50
) -> tuple:
    """Collect random trajectory sequences from the environment."""
    obs_dim = env.state_dim
    action_dim = env.action_dim

    all_obs = np.zeros((num_sequences, seq_len, obs_dim), dtype=np.float32)
    all_actions = np.zeros((num_sequences, seq_len, action_dim), dtype=np.float32)
    all_rewards = np.zeros((num_sequences, seq_len, 1), dtype=np.float32)
    all_continues = np.ones((num_sequences, seq_len, 1), dtype=np.float32)

    for i in range(num_sequences):
        obs = env.reset()
        for t in range(seq_len):
            action = np.random.randn(action_dim).astype(np.float32) * 0.5
            action = np.clip(action, -1.0, 1.0)
            next_obs, reward, done, _ = env.step(action)

            all_obs[i, t] = obs
            all_actions[i, t] = action
            all_rewards[i, t, 0] = reward
            all_continues[i, t, 0] = 0.0 if done else 1.0

            obs = next_obs
            if done:
                obs = env.reset()

    return all_obs, all_actions, all_rewards, all_continues


def train_world_model(
    num_steps: int = 50_000,
    batch_size: int = 32,
    seq_len: int = 50,
    save_dir: str = ".",
    data_dir: str | None = None,
) -> None:
    """Train the world model on collected trajectory data.

    Args:
        data_dir: Directory containing ``wm_sequences.npz`` produced by
                  ``collect_data.py``.  When provided, real Linux-collected
                  trajectories are used; otherwise synthetic rollouts are run.
    """
    env = OverlaySandboxEnv()

    log.info("Loading / collecting training sequences...")
    obs, actions, rewards, continues = load_or_collect_sequences(
        env, num_sequences=1000, seq_len=seq_len, data_dir=data_dir
    )
    log.info("Training on %d sequences of length %d", len(obs), seq_len)

    model = WorldModel(obs_dim=env.state_dim, action_dim=env.action_dim)
    optimizer = optim.Adam(model.parameters(), lr=WM_LEARNING_RATE)

    num_sequences = len(obs)
    best_loss = float("inf")

    for step in range(num_steps):
        # Sample batch
        indices = np.random.randint(0, num_sequences, size=batch_size)
        batch_obs = torch.tensor(obs[indices], dtype=torch.float32)
        batch_actions = torch.tensor(actions[indices], dtype=torch.float32)
        batch_rewards = torch.tensor(rewards[indices], dtype=torch.float32)
        batch_continues = torch.tensor(continues[indices], dtype=torch.float32)

        # Compute loss
        loss, metrics = model.compute_loss(batch_obs, batch_actions, batch_rewards, batch_continues)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
        optimizer.step()

        if (step + 1) % 500 == 0:
            log.info(
                "Step %d | Loss: %.4f | Recon: %.4f | KL: %.4f | Reward: %.4f",
                step + 1,
                metrics["total_loss"],
                metrics["recon_loss"],
                metrics["kl_loss"],
                metrics["reward_loss"],
            )

        if metrics["total_loss"] < best_loss:
            best_loss = metrics["total_loss"]
            if (step + 1) % 1000 == 0:
                torch.save(model.state_dict(), os.path.join(save_dir, WM_WEIGHTS_FILE))

    # Final save
    torch.save(model.state_dict(), os.path.join(save_dir, WM_WEIGHTS_FILE))
    log.info("Training complete. Best loss: %.4f", best_loss)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train World Model")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=50)
    parser.add_argument("--save-dir", default=".")
    parser.add_argument("--data-dir", default=None,
                        help="Directory with wm_sequences.npz from collect_data.py")
    args = parser.parse_args()
    train_world_model(args.steps, args.batch_size, args.seq_len, args.save_dir, args.data_dir)
