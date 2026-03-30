"""
alert_generator.py — ForexGuard Alert Generator
Produces structured JSON alerts for HIGH and MEDIUM risk events.
"""

import json
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import pandas as pd
import numpy as np

from explainability.explainability import generate_explanation

logger = logging.getLogger(__name__)

ALERTS_LOG_PATH = "logs/alerts.jsonl"


# ─────────────────────────────────────────────
# ALERT BUILDER
# ─────────────────────────────────────────────

def build_alert(
    row: Dict,
    risk_score: float,
    risk_level: str,
    top_features: List[Tuple[str, float]],
    components: Optional[Dict[str, float]] = None,
) -> Dict:
    """
    Build a structured alert dictionary for a flagged event.

    Args:
        row: Event row dictionary.
        risk_score: Final risk score in [0, 1].
        risk_level: "LOW", "MEDIUM", or "HIGH".
        top_features: List of (feature_name, importance) tuples.
        components: Component risk scores dict.

    Returns:
        Alert dictionary in standard format.
    """
    event_type = str(row.get("event_type", "unknown"))
    top_feature_names = [f[0] for f in top_features]
    explanation = generate_explanation(top_features, risk_level, event_type)

    alert = {
        "alert_id": f"ALT-{int(datetime.utcnow().timestamp() * 1000)}",
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "user_id": int(row.get("user_id", 0)),
        "account_id": str(row.get("account_id", "")),
        "event_id": str(row.get("event_id", "")),
        "event_type": event_type,
        "timestamp": str(row.get("timestamp", "")),
        "risk_score": round(float(risk_score), 4),
        "risk_level": risk_level,
        "top_features": top_feature_names,
        "feature_importances": {
            feat: round(float(imp), 4) for feat, imp in top_features
        },
        "explanation": explanation,
        "component_scores": components or {},
        "geo_location": str(row.get("geo_location", "")),
        "ip_address": str(row.get("ip_address", "")),
        "device_id": str(row.get("device_id", "")),
        "is_known_fraud": bool(row.get("is_fraud", False)),
    }

    return alert


# ─────────────────────────────────────────────
# BATCH ALERT GENERATION
# ─────────────────────────────────────────────

def generate_alerts(
    scored_df: pd.DataFrame,
    feature_matrix: np.ndarray,
    feature_names: List[str],
    explainer=None,
    alert_threshold: str = "MEDIUM",
    top_k_features: int = 3,
    save_to_file: bool = True,
) -> List[Dict]:
    """
    Generate alerts for all events above the risk threshold.

    Args:
        scored_df: DataFrame with risk_score and risk_level columns.
        feature_matrix: Scaled feature matrix aligned with scored_df.
        feature_names: List of feature column names.
        explainer: Optional FeatureExplainer instance.
        alert_threshold: Minimum risk level to alert on ("LOW", "MEDIUM", "HIGH").
        top_k_features: Number of top features to include per alert.
        save_to_file: Whether to write alerts to JSONL log.

    Returns:
        List of alert dictionaries.
    """
    threshold_order = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}
    min_level = threshold_order.get(alert_threshold, 1)

    alert_rows = scored_df[
        scored_df["risk_level"].map(threshold_order) >= min_level
    ].copy()

    logger.info(f"[AlertGen] Generating alerts for {len(alert_rows):,} events (threshold={alert_threshold})")

    alerts = []

    for idx, (row_idx, row) in enumerate(alert_rows.iterrows()):
        fv = feature_matrix[row_idx] if row_idx < len(feature_matrix) else feature_matrix[-1]
        row_dict = row.to_dict()

        # Get feature importance
        if explainer is not None:
            top_features = explainer.get_top_features(fv, top_k=top_k_features)
        else:
            # Simple fallback: use top features by raw value
            top_features = _simple_top_features(fv, feature_names, top_k_features)

        # Extract component scores
        components = {
            "anomaly_score": round(float(row_dict.get("anomaly_score", 0.0)), 4),
            "financial_risk": round(float(row_dict.get("financial_risk", 0.0)), 4),
            "login_risk": round(float(row_dict.get("login_risk", 0.0)), 4),
            "graph_risk": round(float(row_dict.get("graph_risk", 0.0)), 4),
        }

        alert = build_alert(
            row=row_dict,
            risk_score=float(row_dict.get("risk_score", 0.0)),
            risk_level=str(row_dict.get("risk_level", "MEDIUM")),
            top_features=top_features,
            components=components,
        )
        alerts.append(alert)

    # Save to file
    if save_to_file and alerts:
        _save_alerts(alerts)

    high_count = sum(1 for a in alerts if a["risk_level"] == "HIGH")
    med_count = sum(1 for a in alerts if a["risk_level"] == "MEDIUM")
    logger.info(f"[AlertGen] Generated {len(alerts):,} alerts — HIGH: {high_count}, MEDIUM: {med_count}")

    return alerts


def _simple_top_features(
    fv: np.ndarray,
    feature_names: List[str],
    top_k: int,
) -> List[Tuple[str, float]]:
    """Simple top-features by absolute value when no explainer is available."""
    n = min(top_k, len(feature_names), len(fv))
    values = np.abs(fv[:len(feature_names)])
    top_indices = np.argsort(values)[::-1][:n]
    return [(feature_names[i], round(float(values[i]), 4)) for i in top_indices]


def _save_alerts(alerts: List[Dict]) -> None:
    """Append alerts to a JSONL log file."""
    os.makedirs(os.path.dirname(ALERTS_LOG_PATH), exist_ok=True)
    with open(ALERTS_LOG_PATH, "a") as f:
        for alert in alerts:
            f.write(json.dumps(alert) + "\n")
    logger.info(f"[AlertGen] Saved {len(alerts):,} alerts to {ALERTS_LOG_PATH}")


def print_sample_alerts(alerts: List[Dict], n: int = 5) -> None:
    """Pretty-print a sample of generated alerts."""
    print("\n" + "=" * 70)
    print(f"SAMPLE ALERTS (showing {min(n, len(alerts))} of {len(alerts)} total)")
    print("=" * 70)

    # Sort by risk score descending
    sorted_alerts = sorted(alerts, key=lambda a: a["risk_score"], reverse=True)

    for alert in sorted_alerts[:n]:
        print(f"\n🚨 Alert ID    : {alert['alert_id']}")
        print(f"   User        : {alert['user_id']} ({alert['account_id']})")
        print(f"   Event       : {alert['event_type']} at {alert['timestamp']}")
        print(f"   Risk Score  : {alert['risk_score']:.4f}  [{alert['risk_level']}]")
        print(f"   Top Features: {', '.join(alert['top_features'])}")
        print(f"   Explanation : {alert['explanation']}")
        print(f"   Location    : {alert['geo_location']}  |  IP: {alert['ip_address']}")
        if alert.get("is_known_fraud"):
            print("   ✓ CONFIRMED FRAUD (ground truth)")
        print("-" * 70)