# AI-OMB Model Tests

End-to-end tests for all ML model components: LSTM-Transformer predictor,
VAE anomaly detector, DQN policy optimizer, and server selector.

## Quick Start

```bash
make data      # Generate mock training data
make test      # Train all models and run inference tests
make clean     # Remove generated data and cached files
```

## Test Components

| Test | Model | What it verifies |
|------|-------|-----------------|
| Predictor | LSTM-Transformer | Train on sequences, save/load weights, predict policies |
| VAE | β-VAE | Train on normal telemetry, detect anomalies, threshold fitting |
| DQN | Deep Q-Network | Train via RL env, action selection, Q-value shapes |
| Server Selector | DQN + VAE | Train selection policy, pick best server |
| Integration | VAE → Selector | End-to-end health scoring into server selection |

## Mock Data

Generated under `data/` by `generate_mock_data.py`:

- `predictor_data.npz` — Mount activity sequences (500×288×16) + binary labels (500×20)
- `vae_data.npz` — Normal (800×11) and anomalous (50×11) NFS telemetry
- `dqn_data.npz` — State transitions (1000 samples, 18-dim states, 12 actions)
- `selector_data.npz` — Server selection scenarios (500 requests, 8 servers)

## Running Individual Tests

```bash
# Generate data only
python -m tests.generate_mock_data

# Run full test suite
python -m tests.test_train_and_infer
```

## Requirements

See `model/requirements.txt`:
- torch >= 1.10
- tensorflow >= 2.10
- numpy >= 1.21
- scikit-learn >= 1.0
