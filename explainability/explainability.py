"""
explainability.py — ForexGuard Explainability Layer
Uses SHAP to compute top contributing features for each anomaly score.
Falls back to gradient-based importance if SHAP is unavailable.
"""

import logging
import numpy as np
import pandas as pd
from typing import List, Tuple, Dict, Optional

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    logger.warning("[Explainability] SHAP not available — using fallback feature importance.")


# ─────────────────────────────────────────────
# SHAP EXPLAINER
# ─────────────────────────────────────────────

class FeatureExplainer:
    """
    Computes feature-level explanations for anomaly scores.
    Uses SHAP TreeExplainer for Isolation Forest when available.
    Falls back to feature deviation analysis otherwise.
    """

    def __init__(
        self,
        model,               # Trained IsolationForestModel
        feature_names: List[str],
        background_data: Optional[np.ndarray] = None,
    ) -> None:
        """
        Initialize the explainer.

        Args:
            model: Trained IsolationForestModel.
            feature_names: List of feature names.
            background_data: Background dataset for SHAP (sample of training data).
        """
        self.model = model
        self.feature_names = feature_names
        self.background_data = background_data
        self._shap_explainer = None
        self._background_mean: Optional[np.ndarray] = None
        self._background_std: Optional[np.ndarray] = None

        if background_data is not None:
            self._background_mean = background_data.mean(axis=0)
            self._background_std = background_data.std(axis=0) + 1e-9

        if SHAP_AVAILABLE and background_data is not None:
            self._init_shap(background_data)

    def _init_shap(self, background_data: np.ndarray) -> None:
        """Initialize SHAP TreeExplainer with sampled background data."""
        try:
            # Sample background for efficiency
            n_bg = min(500, len(background_data))
            bg_sample = background_data[
                np.random.choice(len(background_data), n_bg, replace=False)
            ]
            self._shap_explainer = shap.TreeExplainer(
                self.model.model,
                data=bg_sample,
                feature_perturbation="interventional",
            )
            logger.info("[Explainability] SHAP TreeExplainer initialized.")
        except Exception as e:
            logger.warning(f"[Explainability] SHAP init failed: {e}. Using fallback.")
            self._shap_explainer = None

    def get_top_features(
        self,
        feature_vector: np.ndarray,
        top_k: int = 3,
    ) -> List[Tuple[str, float]]:
        """
        Return the top-k features most contributing to the anomaly score.

        Args:
            feature_vector: 1D array of feature values (n_features,).
            top_k: Number of top features to return.

        Returns:
            List of (feature_name, importance_score) sorted by importance desc.
        """
        feature_vector = np.array(feature_vector).reshape(1, -1)

        if SHAP_AVAILABLE and self._shap_explainer is not None:
            return self._shap_top_features(feature_vector, top_k)
        else:
            return self._fallback_top_features(feature_vector, top_k)

    def _shap_top_features(
        self, feature_vector: np.ndarray, top_k: int
    ) -> List[Tuple[str, float]]:
        """Compute top features using SHAP values."""
        try:
            shap_values = self._shap_explainer.shap_values(feature_vector)

            # Handle tree SHAP returning list for multi-output
            if isinstance(shap_values, list):
                values = np.abs(shap_values[0][0])
            else:
                values = np.abs(shap_values[0])

            # Map to feature names
            top_indices = np.argsort(values)[::-1][:top_k]
            return [
                (self.feature_names[i], round(float(values[i]), 4))
                for i in top_indices
                if i < len(self.feature_names)
            ]
        except Exception as e:
            logger.warning(f"[Explainability] SHAP inference failed: {e}. Falling back.")
            return self._fallback_top_features(feature_vector, top_k)

    def _fallback_top_features(
        self, feature_vector: np.ndarray, top_k: int
    ) -> List[Tuple[str, float]]:
        """
        Compute top features by normalized deviation from background mean.
        Importance = |feature_value - background_mean| / background_std
        """
        fv = feature_vector[0]

        if self._background_mean is not None:
            deviations = np.abs(fv - self._background_mean) / self._background_std
        else:
            # No background: use raw absolute values
            deviations = np.abs(fv)

        n = min(top_k, len(self.feature_names))
        top_indices = np.argsort(deviations)[::-1][:n]

        return [
            (self.feature_names[i], round(float(deviations[i]), 4))
            for i in top_indices
            if i < len(self.feature_names)
        ]

    def explain_batch(
        self,
        feature_matrix: np.ndarray,
        top_k: int = 3,
    ) -> List[List[Tuple[str, float]]]:
        """
        Explain multiple events in batch.

        Args:
            feature_matrix: (n_events, n_features).
            top_k: Top features per event.

        Returns:
            List of top-feature lists.
        """
        explanations = []
        for i in range(len(feature_matrix)):
            explanations.append(self.get_top_features(feature_matrix[i], top_k))
        return explanations


# ─────────────────────────────────────────────
# NATURAL LANGUAGE EXPLANATION GENERATOR
# ─────────────────────────────────────────────

FEATURE_DESCRIPTIONS = {
    "withdrawal_zscore": "unusually high withdrawal amount",
    "deposit_zscore": "unusually high deposit amount",
    "trade_volume_zscore": "abnormal trade volume spike",
    "pnl_volatility_7d": "high profit/loss volatility",
    "ip_switch_rate": "rapid IP address switching",
    "geo_jump_score": "impossible geo-location jump",
    "unique_device_count": "multiple new devices used",
    "device_reuse_score": "device shared across many accounts",
    "shared_ip_users": "IP shared by many accounts (fraud ring)",
    "trade_sync_score": "synchronized trading with other accounts",
    "failed_login_attempts": "multiple failed login attempts",
    "night_login_flag": "unusual login time (late night)",
    "kyc_status_change_flag": "KYC status changed recently",
    "large_withdrawal_flag": "large withdrawal relative to history",
    "deposit_withdraw_no_trade_flag": "deposit followed by withdrawal without trading",
    "rapid_navigation_score": "bot-like rapid navigation pattern",
    "session_duration_zscore": "abnormal session duration",
    "instrument_entropy": "single instrument overconcentration",
    "margin_usage_ratio": "excessive margin usage",
    "pnl_burst_score": "sudden profit/loss burst",
    "time_since_last_login": "long dormancy period before login",
    "time_since_last_trade": "resumed trading after long inactivity",
    "click_rate": "abnormally high click rate",
}


def generate_explanation(
    top_features: List[Tuple[str, float]],
    risk_level: str,
    event_type: str,
) -> str:
    """
    Generate a human-readable explanation for a risk alert.

    Args:
        top_features: List of (feature_name, importance) tuples.
        risk_level: "LOW", "MEDIUM", or "HIGH".
        event_type: Event type (login, trade, withdrawal, etc.).

    Returns:
        Natural language explanation string.
    """
    if not top_features:
        return f"Anomalous {event_type} event detected."

    descriptions = [
        FEATURE_DESCRIPTIONS.get(feat, feat.replace("_", " "))
        for feat, _ in top_features[:3]
    ]

    prefix_map = {
        "HIGH": "Critical risk detected",
        "MEDIUM": "Suspicious activity detected",
        "LOW": "Minor anomaly detected",
    }
    prefix = prefix_map.get(risk_level, "Anomaly detected")

    desc_str = "; ".join(descriptions)
    return f"{prefix} on {event_type} event — {desc_str}."