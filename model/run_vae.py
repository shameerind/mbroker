"""Train the VAE NFS anomaly detector and test anomaly detection.

Usage:
    python -m model.run_vae
    python model/run_vae.py
"""

from __future__ import annotations

import numpy as np

from model.config import VAE_THRESHOLD_FILE, VAE_WEIGHTS_FILE
from model.vae import fit_threshold, is_anomalous, reconstruction_errors, train_vae_model


def main(data_dir: str | None = None) -> None:
    print("=" * 60)
    print("NFS VAE Anomaly Detector — Training & Evaluation")
    print("=" * 60)

    # Load real collected data if available, else use synthetic
    import os
    npz_path = os.path.join(data_dir, "nfs_vae_telemetry.npz") if data_dir else None
    if npz_path and os.path.exists(npz_path):
        print(f"Loading VAE data from {npz_path}")
        d = np.load(npz_path)
        # Train only on normal samples (unsupervised)
        normal_mask = d["labels"] == 0
        x_train = d["telemetry"][normal_mask]
        print(f"Loaded {len(x_train)} normal samples from collected data")
    else:
        print("No collected data — generating synthetic NFS telemetry")
        x_train = np.random.rand(5000, 11).astype(np.float32)

    # Train
    print("\nTraining VAE...")
    vae = train_vae_model(x_train, epochs=5)

    # Save weights
    vae.save_weights(VAE_WEIGHTS_FILE)
    print(f"Weights saved to: {VAE_WEIGHTS_FILE}")

    # Fit threshold
    errors = reconstruction_errors(vae, x_train)
    threshold = fit_threshold(errors, 99.0)
    with open(VAE_THRESHOLD_FILE, "w") as f:
        f.write(str(threshold))
    print(f"Threshold: {threshold:.6f} (saved to {VAE_THRESHOLD_FILE})")

    # Test with normal and anomalous samples
    print("\n--- Anomaly Detection Test ---")
    normal_sample = np.random.rand(11).astype(np.float32) * 0.5
    err, flag = is_anomalous(vae, normal_sample, threshold)
    print(f"Normal sample:    error={err:.4f}  anomalous={flag}")

    anomalous_sample = np.ones(11, dtype=np.float32) * 5.0
    err, flag = is_anomalous(vae, anomalous_sample, threshold)
    print(f"Anomalous sample: error={err:.4f}  anomalous={flag}")


if __name__ == "__main__":
    import argparse as _ap
    _p = _ap.ArgumentParser(description="Train NFS VAE anomaly detector")
    _p.add_argument("--data-dir", default=None,
                    help="Directory with nfs_vae_telemetry.npz from collect_data.py")
    _args = _p.parse_args()
    main(data_dir=_args.data_dir)

