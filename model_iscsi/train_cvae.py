"""Training script for Conditional VAE anomaly detector."""

from __future__ import annotations

import argparse
import logging
import os

import numpy as np
import tensorflow as tf

from model_iscsi.config import CVAE_THRESHOLD_FILE, CVAE_WEIGHTS_FILE
from model_iscsi.cvae import ConditionalVAE
from model_iscsi.environments import generate_cvae_training_data

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger(__name__)


def train_cvae(
    epochs: int = 100,
    batch_size: int = 128,
    save_dir: str = ".",
    data_dir: str | None = None,
) -> None:
    """Train the Conditional VAE on iSCSI telemetry.

    Args:
        data_dir: Directory containing ``cvae_telemetry.npz`` produced by
                  ``collect_data.py``.  When provided, real Linux-collected
                  data is used instead of synthetic generation.
    """
    npz_path = os.path.join(data_dir, "cvae_telemetry.npz") if data_dir else None
    if npz_path and os.path.exists(npz_path):
        log.info("Loading CVAE data from %s", npz_path)
        d = np.load(npz_path)
        telemetry, conditions, labels = d["telemetry"], d["conditions"], d["labels"]
    else:
        log.info("Generating synthetic CVAE training data...")
        telemetry, conditions, labels = generate_cvae_training_data(num_samples=50_000)

    # Use only normal samples for training (unsupervised anomaly detection)
    normal_mask = labels == 0
    train_x = telemetry[normal_mask]
    train_c = conditions[normal_mask]

    log.info("Training set: %d normal samples", len(train_x))

    # Build dataset
    dataset = tf.data.Dataset.from_tensor_slices(((train_x, train_c),))
    dataset = dataset.shuffle(10_000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

    # Create model
    model = ConditionalVAE()
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3))

    # Build model
    model((tf.zeros((1, model.input_dim)), tf.zeros((1, model.condition_dim))))

    log.info("Starting training for %d epochs...", epochs)
    history = model.fit(dataset, epochs=epochs, verbose=1)

    # Compute threshold on training set
    log.info("Computing anomaly threshold...")
    scores = model.compute_anomaly_score(
        tf.constant(train_x), tf.constant(train_c)
    ).numpy()
    threshold = ConditionalVAE.compute_threshold(scores)
    log.info("Anomaly threshold (99th percentile): %.6f", threshold)

    # Evaluate on anomalous samples
    anomaly_mask = labels == 1
    if anomaly_mask.any():
        anomaly_scores = model.compute_anomaly_score(
            tf.constant(telemetry[anomaly_mask]),
            tf.constant(conditions[anomaly_mask]),
        ).numpy()
        detection_rate = (anomaly_scores > threshold).mean()
        log.info("Anomaly detection rate: %.2f%%", detection_rate * 100)

    # Save weights and threshold
    os.makedirs(save_dir or ".", exist_ok=True)
    weights_path = os.path.join(save_dir, CVAE_WEIGHTS_FILE)
    threshold_path = os.path.join(save_dir, CVAE_THRESHOLD_FILE)

    model.save_weights(weights_path)
    with open(threshold_path, "w") as f:
        f.write(f"{threshold:.8f}\n")

    log.info("Saved weights to %s", weights_path)
    log.info("Saved threshold to %s", threshold_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Conditional VAE")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--save-dir", default=".")
    parser.add_argument("--data-dir", default=None,
                        help="Directory with cvae_telemetry.npz from collect_data.py")
    args = parser.parse_args()
    train_cvae(args.epochs, args.batch_size, args.save_dir, args.data_dir)
