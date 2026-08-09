"""Conditional Variational Autoencoder for iSCSI + override_uid anomaly detection.

Learns the distribution of normal iSCSI telemetry conditioned on ownership
context (override_uid state, UID mismatch, capabilities). Flags samples
with high reconstruction error as anomalous, accounting for the fact that
"normal" behavior differs based on ownership configuration.

Architecture:
    Encoder: (input + condition) → 256 → 128 → 64 → (μ, log σ²)
    Decoder: (latent + condition) → 64 → 128 → 256 → input_dim
    Loss:    SSE reconstruction + β · KL divergence
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from model_iscsi.config import (
    CVAE_BETA,
    CVAE_CONDITION_DIM,
    CVAE_INPUT_DIM,
    CVAE_LATENT_DIM,
    CVAE_THRESHOLD_PERCENTILE,
)


class ConditionalVAE(keras.Model):
    """Conditional β-VAE for iSCSI health anomaly detection.

    Unlike a standard VAE, this model conditions on ownership context so that
    different override_uid configurations have different "normal" distributions.

    Args:
        input_dim: Dimensionality of telemetry input (default: 16).
        condition_dim: Dimensionality of condition vector (default: 6).
        latent_dim: Latent space dimensionality (default: 10).
        beta: KL divergence weight (default: 0.5).
    """

    def __init__(
        self,
        input_dim: int = CVAE_INPUT_DIM,
        condition_dim: int = CVAE_CONDITION_DIM,
        latent_dim: int = CVAE_LATENT_DIM,
        beta: float = CVAE_BETA,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.input_dim = input_dim
        self.condition_dim = condition_dim
        self.latent_dim = latent_dim
        self.beta = beta

        enc_input_dim = input_dim + condition_dim

        # Encoder layers
        self.enc_fc1 = layers.Dense(256)
        self.bn1 = layers.BatchNormalization()
        self.enc_fc2 = layers.Dense(128)
        self.bn2 = layers.BatchNormalization()
        self.enc_fc3 = layers.Dense(64)
        self.bn3 = layers.BatchNormalization()
        self.mu_head = layers.Dense(latent_dim)
        self.logvar_head = layers.Dense(latent_dim)

        # Decoder layers (latent + condition → reconstruction)
        self.dec_fc1 = layers.Dense(64, activation="relu")
        self.dec_fc2 = layers.Dense(128, activation="relu")
        self.dec_fc3 = layers.Dense(256, activation="relu")
        self.out_head = layers.Dense(input_dim)

        # Metrics
        self.total_loss_tracker = keras.metrics.Mean(name="loss")
        self.recon_loss_tracker = keras.metrics.Mean(name="recon_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

    def encode(
        self, x: tf.Tensor, c: tf.Tensor, training: bool = False
    ) -> tuple[tf.Tensor, tf.Tensor]:
        """Encode input + condition to latent distribution parameters."""
        xc = tf.concat([x, c], axis=-1)
        h = tf.nn.relu(self.bn1(self.enc_fc1(xc), training=training))
        h = tf.nn.relu(self.bn2(self.enc_fc2(h), training=training))
        h = tf.nn.relu(self.bn3(self.enc_fc3(h), training=training))
        return self.mu_head(h), self.logvar_head(h)

    def reparameterize(self, mu: tf.Tensor, logvar: tf.Tensor) -> tf.Tensor:
        """Sample from latent distribution using reparameterization trick."""
        eps = tf.random.normal(shape=tf.shape(mu))
        return mu + tf.exp(0.5 * logvar) * eps

    def decode(self, z: tf.Tensor, c: tf.Tensor) -> tf.Tensor:
        """Decode latent vector + condition to reconstruction."""
        zc = tf.concat([z, c], axis=-1)
        h = self.dec_fc1(zc)
        h = self.dec_fc2(h)
        h = self.dec_fc3(h)
        return self.out_head(h)

    def call(
        self, inputs: tuple[tf.Tensor, tf.Tensor], training: bool = False
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Forward pass: encode(x, c) → sample → decode(z, c).

        Args:
            inputs: Tuple of (telemetry_tensor, condition_tensor).

        Returns:
            (x_hat, mu, logvar) tuple.
        """
        x, c = inputs
        mu, logvar = self.encode(x, c, training=training)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decode(z, c)
        return x_hat, mu, logvar

    def train_step(self, data):
        """Custom training step for CVAE."""
        x, c = data[0]  # Expect ((x, c),) from dataset

        with tf.GradientTape() as tape:
            x_hat, mu, logvar = self((x, c), training=True)
            recon_loss = tf.reduce_mean(tf.reduce_sum(tf.square(x - x_hat), axis=-1))
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + logvar - tf.square(mu) - tf.exp(logvar), axis=-1)
            )
            total_loss = recon_loss + self.beta * kl_loss

        grads = tape.gradient(total_loss, self.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))

        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)

        return {m.name: m.result() for m in self.metrics}

    def compute_anomaly_score(
        self, x: tf.Tensor, c: tf.Tensor
    ) -> tf.Tensor:
        """Compute per-sample anomaly score (reconstruction error)."""
        x_hat, _, _ = self((x, c), training=False)
        return tf.reduce_sum(tf.square(x - x_hat), axis=-1)

    @staticmethod
    def compute_threshold(scores: np.ndarray, percentile: float = CVAE_THRESHOLD_PERCENTILE) -> float:
        """Compute anomaly threshold from training set scores."""
        return float(np.percentile(scores, percentile))
