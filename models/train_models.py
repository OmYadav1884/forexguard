"""
train_models.py — ForexGuard Model Training Orchestrator
Generates data, engineers features, and trains both models end-to-end.
"""

import os
import sys
import pickle
import logging
import numpy as np
import pandas as pd

# Ensure root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.generator import generate_synthetic_dataset
from data.schema import SEQUENCE_LENGTH, N_FEATURES
from features.feature_engineering import (
    build_feature_matrix,
    fit_scaler,
    scale_features,
    build_sequences,
)
from models.isolation_forest import train_isolation_forest
from models.lstm_autoencoder import LSTMAutoencoderTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

SCALER_PATH = "saved_models/feature_scaler.pkl"
IF_SCORES_PATH = "saved_models/if_scores.npy"
LSTM_SCORES_PATH = "saved_models/lstm_scores.npy"
FEATURED_DATA_PATH = "saved_models/featured_data.pkl"


def train_all(n_events: int = 50_000) -> None:
    """
    Full training pipeline:
    1. Generate synthetic data
    2. Feature engineering
    3. Normalize features
    4. Train Isolation Forest
    5. Build LSTM sequences
    6. Train LSTM Autoencoder
    7. Save all artifacts
    """
    os.makedirs("saved_models", exist_ok=True)

    # ── Step 1: Data Generation ──────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Generating synthetic dataset")
    logger.info("=" * 60)
    df = generate_synthetic_dataset(n_events)

    # ── Step 2: Feature Engineering ─────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Feature engineering")
    logger.info("=" * 60)
    featured_df, feature_matrix = build_feature_matrix(df)

    # Save featured data for inference
    with open(FEATURED_DATA_PATH, "wb") as f:
        pickle.dump(featured_df, f)
    logger.info(f"[Train] Featured data saved: {feature_matrix.shape}")

    # ── Step 3: Normalization ────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3: Fitting MinMax scaler")
    logger.info("=" * 60)
    scaler = fit_scaler(feature_matrix)
    scaled_features = scale_features(feature_matrix, scaler)

    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    logger.info(f"[Train] Scaler saved to {SCALER_PATH}")

    # ── Step 4: Train Isolation Forest ───────────
    logger.info("=" * 60)
    logger.info("STEP 4: Training Isolation Forest")
    logger.info("=" * 60)
    if_model, if_scores = train_isolation_forest(
        scaled_features,
        contamination=0.08,
        save_path="saved_models/isolation_forest.pkl",
    )
    np.save(IF_SCORES_PATH, if_scores)
    logger.info(f"[Train] IF scores saved: mean={if_scores.mean():.4f}, max={if_scores.max():.4f}")

    # ── Step 5: Build LSTM Sequences ─────────────
    logger.info("=" * 60)
    logger.info("STEP 5: Building LSTM sequences")
    logger.info("=" * 60)
    sequences, seq_indices = build_sequences(
        featured_df,
        scaled_features,
        seq_len=SEQUENCE_LENGTH,
    )
    logger.info(f"[Train] Sequences shape: {sequences.shape}")

    # ── Step 6: Train LSTM Autoencoder ───────────
    logger.info("=" * 60)
    logger.info("STEP 6: Training LSTM Autoencoder")
    logger.info("=" * 60)
    n_features_actual = sequences.shape[2]
    lstm_trainer = LSTMAutoencoderTrainer(
        input_size=n_features_actual,
        hidden_size=64,
        num_layers=2,
        seq_len=SEQUENCE_LENGTH,
    )
    lstm_trainer.train(
        sequences,
        epochs=20,
        batch_size=128,
        learning_rate=1e-3,
    )
    lstm_scores = lstm_trainer.predict_score(sequences)
    lstm_trainer.save("saved_models/lstm_autoencoder.pt")

    # Map LSTM scores back to event-level
    lstm_event_scores = np.zeros(len(featured_df))
    for i, idx in enumerate(seq_indices):
        lstm_event_scores[idx] = max(lstm_event_scores[idx], lstm_scores[i])

    np.save(LSTM_SCORES_PATH, lstm_event_scores)
    logger.info(f"[Train] LSTM scores saved: mean={lstm_event_scores.mean():.4f}, max={lstm_event_scores.max():.4f}")

    # ── Step 7: Summary ──────────────────────────
    logger.info("=" * 60)
    logger.info("TRAINING COMPLETE")
    logger.info("=" * 60)
    logger.info(f"  Events processed : {len(df):,}")
    logger.info(f"  Features         : {feature_matrix.shape[1]}")
    logger.info(f"  LSTM sequences   : {sequences.shape[0]:,}")
    logger.info(f"  Models saved to  : saved_models/")

    # Print top anomalies
    combined_scores = 0.6 * if_scores + 0.4 * lstm_event_scores
    top_idx = np.argsort(combined_scores)[::-1][:10]
    logger.info("\n[Train] Top 10 anomalies by combined score:")
    for rank, idx in enumerate(top_idx):
        row = featured_df.iloc[idx]
        logger.info(
            f"  #{rank+1:02d} | user={int(row['user_id'])} | "
            f"event={row['event_type']} | "
            f"score={combined_scores[idx]:.4f} | "
            f"fraud={row.get('is_fraud', '?')}"
        )


if __name__ == "__main__":
    train_all()