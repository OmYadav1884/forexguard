"""
isolation_forest.py — ForexGuard Isolation Forest Model
Unsupervised anomaly detection baseline using scikit-learn.
"""

import os
import pickle
import logging
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import MinMaxScaler
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

MODEL_PATH = "saved_models/isolation_forest.pkl"
SCALER_PATH = "saved_models/if_scaler.pkl"


class IsolationForestModel:
    """
    Wrapper around sklearn IsolationForest for tabular anomaly detection.

    The model assigns anomaly scores in range [0, 1] where higher = more anomalous.
    sklearn's decision_function returns negative values for anomalies,
    so we invert and normalize to [0, 1].
    """

    def __init__(
        self,
        contamination: float = 0.08,
        n_estimators: int = 200,
        max_samples: str = "auto",
        random_state: int = 42,
    ) -> None:
        """
        Initialize the Isolation Forest model.

        Args:
            contamination: Expected fraction of anomalies in training data.
            n_estimators: Number of isolation trees.
            max_samples: Samples per tree.
            random_state: Reproducibility seed.
        """
        self.contamination = contamination
        self.model = IsolationForest(
            contamination=contamination,
            n_estimators=n_estimators,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=-1,
        )
        self.is_trained = False
        self._score_min: float = -1.0
        self._score_max: float = 1.0

    def train(self, feature_matrix: np.ndarray) -> None:
        """
        Fit the Isolation Forest on the feature matrix.

        Args:
            feature_matrix: Array of shape (n_events, n_features).
        """
        logger.info(f"[IsolationForest] Training on {feature_matrix.shape[0]:,} events...")
        self.model.fit(feature_matrix)

        # Calibrate score normalization range
        raw_scores = self.model.decision_function(feature_matrix)
        self._score_min = float(raw_scores.min())
        self._score_max = float(raw_scores.max())

        self.is_trained = True
        logger.info("[IsolationForest] Training complete.")

    def predict_score(self, feature_matrix: np.ndarray) -> np.ndarray:
        """
        Compute normalized anomaly scores in [0, 1].

        Higher score = more anomalous.

        Args:
            feature_matrix: Array of shape (n_events, n_features).

        Returns:
            Anomaly scores array of shape (n_events,).
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before scoring.")

        raw_scores = self.model.decision_function(feature_matrix)

        # Invert: sklearn returns lower scores for anomalies
        # Normalize to [0, 1]
        score_range = self._score_max - self._score_min
        if score_range == 0:
            score_range = 1e-9

        normalized = 1.0 - (raw_scores - self._score_min) / score_range
        return np.clip(normalized, 0.0, 1.0)

    def predict_labels(self, feature_matrix: np.ndarray) -> np.ndarray:
        """
        Return binary labels: -1 = anomaly, 1 = normal (sklearn convention).

        Args:
            feature_matrix: Feature array.

        Returns:
            Label array of shape (n_events,).
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before predicting.")
        return self.model.predict(feature_matrix)

    def save(self, path: str = MODEL_PATH) -> None:
        """Save model to disk using pickle."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "model": self.model,
                "is_trained": self.is_trained,
                "score_min": self._score_min,
                "score_max": self._score_max,
            }, f)
        logger.info(f"[IsolationForest] Saved to {path}")

    def load(self, path: str = MODEL_PATH) -> None:
        """Load model from disk."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self.model = state["model"]
        self.is_trained = state["is_trained"]
        self._score_min = state["score_min"]
        self._score_max = state["score_max"]
        logger.info(f"[IsolationForest] Loaded from {path}")


def train_isolation_forest(
    feature_matrix: np.ndarray,
    contamination: float = 0.08,
    save_path: str = MODEL_PATH,
) -> Tuple[IsolationForestModel, np.ndarray]:
    """
    Convenience function to train and save the Isolation Forest.

    Args:
        feature_matrix: Feature array (n_events, n_features).
        contamination: Expected anomaly fraction.
        save_path: Where to save the model.

    Returns:
        Tuple of (trained model, anomaly scores).
    """
    model = IsolationForestModel(contamination=contamination)
    model.train(feature_matrix)
    scores = model.predict_score(feature_matrix)

    model.save(save_path)
    logger.info(f"[IsolationForest] Score stats — min: {scores.min():.4f}, max: {scores.max():.4f}, mean: {scores.mean():.4f}")

    return model, scores