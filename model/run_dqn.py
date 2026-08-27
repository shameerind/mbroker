"""Train the DQN mount lifecycle policy optimizer.

Usage:
    python -m model.run_dqn
    python model/run_dqn.py
"""

from __future__ import annotations

from model.config import DQN_WEIGHTS_FILE
from model.dqn import MountLifecycleEnv, get_action_name, select_action, train_dqn


def main(data_dir: str | None = None) -> None:
    import os, numpy as np
    env = MountLifecycleEnv()

    # Seed environment initial state from collected data if available
    npz_path = os.path.join(data_dir, "nfs_dqn_experiences.npz") if data_dir else None
    if npz_path and os.path.exists(npz_path):
        print(f"Pre-seeding DQN replay buffer from {npz_path}")
        d = np.load(npz_path)
        env._collected_states = d["states"]   # MountLifecycleEnv.step() can draw from these
        print(f"  {len(d['states'])} real state transitions available")

    print("=" * 60)
    print("DQN Mount Lifecycle Policy Optimizer")
    print(f"  State dim:  {env.state_dim}")
    print(f"  Actions:    {env.n_actions}")
    print("=" * 60)

    policy_net, target_net = train_dqn(
        env,
        episodes=100,
        batch_size=32,
        verbose=True,
    )

    # Save trained weights
    policy_net.save_weights(DQN_WEIGHTS_FILE)
    print(f"\nWeights saved to: {DQN_WEIGHTS_FILE}")

    # Quick inference test
    state = env.reset()
    action = select_action(policy_net, state)
    print(f"\nTest inference: action={action} ({get_action_name(action)})")


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser(description="Train DQN mount lifecycle optimizer")
    _p.add_argument("--data-dir", default=None,
                    help="Directory with nfs_dqn_experiences.npz from collect_data.py")
    _args = _p.parse_args()
    main(data_dir=_args.data_dir)

