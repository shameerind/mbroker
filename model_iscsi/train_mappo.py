"""Training script for MAPPO agents (mount pod + compute pod coordination)."""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import torch

from model_iscsi.config import (
    MAPPO_BATCH_SIZE,
    MAPPO_EPOCHS_PER_UPDATE,
    MAPPO_WEIGHTS_FILE_COMPUTE,
    MAPPO_WEIGHTS_FILE_MOUNT,
)
from model_iscsi.environments import MultiPodEnv
from model_iscsi.mappo import MAPPOAgent

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


def train_mappo(
    total_steps: int = 200_000,
    rollout_len: int = 2048,
    save_dir: str = ".",
) -> None:
    """Train MAPPO agents on the multi-pod environment."""
    env = MultiPodEnv()
    agent = MAPPOAgent()

    step = 0
    episode = 0
    best_reward = -float("inf")

    while step < total_steps:
        ms, cs, js = env.reset()
        episode += 1
        ep_reward = 0.0

        for t in range(rollout_len):
            # Select actions
            m_action, m_logp, m_val = agent.select_mount_action(ms, js)
            c_action, c_logp, c_val = agent.select_compute_action(cs, js)

            # Step environment
            ms_next, cs_next, js_next, reward, done, info = env.step(m_action, c_action)

            # Store transitions
            agent.mount_buffer.push(ms, m_action, m_logp, reward, m_val, done, js)
            agent.compute_buffer.push(cs, c_action, c_logp, reward, c_val, done, js)

            ms, cs, js = ms_next, cs_next, js_next
            ep_reward += reward
            step += 1

            if done:
                ms, cs, js = env.reset()

        # PPO update
        metrics = agent.update(epochs=MAPPO_EPOCHS_PER_UPDATE)

        avg_reward = ep_reward / rollout_len
        log.info(
            "Step %d | Episode %d | Avg Reward: %.4f | "
            "Mount Loss: %.4f | Compute Loss: %.4f | Critic Loss: %.4f",
            step, episode, avg_reward,
            metrics.get("mount_actor_loss", 0),
            metrics.get("compute_actor_loss", 0),
            metrics.get("critic_loss", 0),
        )

        if avg_reward > best_reward:
            best_reward = avg_reward
            agent.save(
                os.path.join(save_dir, MAPPO_WEIGHTS_FILE_MOUNT),
                os.path.join(save_dir, MAPPO_WEIGHTS_FILE_COMPUTE),
                os.path.join(save_dir, "mappo_critic.pt"),
            )
            log.info("Saved best model (reward=%.4f)", best_reward)

    log.info("Training complete. Best reward: %.4f", best_reward)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MAPPO agents")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--rollout-len", type=int, default=2048)
    parser.add_argument("--save-dir", default=".")
    args = parser.parse_args()
    train_mappo(args.steps, args.rollout_len, args.save_dir)
