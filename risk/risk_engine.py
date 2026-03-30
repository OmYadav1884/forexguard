"""
risk_engine.py — ForexGuard Risk Scoring Engine
Combines anomaly scores and domain-specific risk signals into a final risk score.
"""

import numpy as np
import pandas as pd
import logging
from typing import Dict, Tuple, Optional

from data.schema import RISK_WEIGHTS, RISK_THRESHOLDS, FEATURE_NAMES

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# COMPONENT RISK CALCULATORS
# ─────────────────────────────────────────────

def compute_financial_risk(row: Dict) -> float:
    """
    Compute financial risk component from event features.

    Args:
        row: Dictionary of event features.

    Returns:
        Financial risk score in [0, 1].
    """
    score = 0.0
    weight_sum = 0.0

    # Large withdrawal flag (high weight)
    score += 0.4 * float(row.get("large_withdrawal_flag", 0.0))
    weight_sum += 0.4

    # Deposit-withdraw-no-trade pattern
    score += 0.35 * float(row.get("deposit_withdraw_no_trade_flag", 0.0))
    weight_sum += 0.35

    # High withdrawal z-score
    w_zscore = abs(float(row.get("withdrawal_zscore", 0.0)))
    score += 0.15 * min(w_zscore / 5.0, 1.0)
    weight_sum += 0.15

    # PnL burst (sudden large profit/loss)
    pnl_burst = float(row.get("pnl_burst_score", 1.0))
    score += 0.10 * min((pnl_burst - 1.0) / 9.0, 1.0)
    weight_sum += 0.10

    return float(np.clip(score / max(weight_sum, 1e-9), 0.0, 1.0))


def compute_login_risk(row: Dict) -> float:
    """
    Compute login and KYC risk component.

    Args:
        row: Dictionary of event features.

    Returns:
        Login risk score in [0, 1].
    """
    score = 0.0

    # Failed login attempts (normalized 0-20)
    failed = float(row.get("failed_login_attempts", 0.0))
    score += 0.40 * min(failed / 20.0, 1.0)

    # Night login flag
    score += 0.25 * float(row.get("night_login_flag", 0.0))

    # KYC status change
    score += 0.20 * float(row.get("kyc_status_change_flag", 0.0))

    # IP switch rate (high = suspicious)
    ip_rate = float(row.get("ip_switch_rate", 1.0))
    score += 0.15 * min((ip_rate - 1.0) / 4.0, 1.0)

    return float(np.clip(score, 0.0, 1.0))


def compute_graph_risk(row: Dict) -> float:
    """
    Compute graph-based fraud ring risk component.

    Args:
        row: Dictionary of event features.

    Returns:
        Graph risk score in [0, 1].
    """
    score = 0.0

    # Shared IP users (suspicious if > 5 accounts share IP)
    shared_ip = float(row.get("shared_ip_users", 1.0))
    score += 0.40 * min(max(shared_ip - 2.0, 0.0) / 15.0, 1.0)

    # Device reuse (suspicious if > 3 accounts share device)
    device_reuse = float(row.get("device_reuse_score", 1.0))
    score += 0.35 * min(max(device_reuse - 1.0, 0.0) / 10.0, 1.0)

    # Trade sync score (mirror trading)
    trade_sync = float(row.get("trade_sync_score", 1.0))
    score += 0.25 * min(max(trade_sync - 2.0, 0.0) / 8.0, 1.0)

    return float(np.clip(score, 0.0, 1.0))


# ─────────────────────────────────────────────
# COMBINED RISK SCORE
# ─────────────────────────────────────────────

def compute_risk_score(
    anomaly_score: float,
    row: Dict,
    weights: Optional[Dict[str, float]] = None,
) -> Tuple[float, str, Dict[str, float]]:
    """
    Compute final risk score by combining anomaly score and domain risk signals.

    Formula:
        risk_score = w1 * anomaly_score + w2 * financial_risk +
                     w3 * login_risk + w4 * graph_risk

    Args:
        anomaly_score: Combined IF + LSTM anomaly score in [0, 1].
        row: Event feature dictionary.
        weights: Optional custom weights.

    Returns:
        Tuple of (risk_score, risk_level, component_scores).
    """
    w = weights or RISK_WEIGHTS

    financial_risk = compute_financial_risk(row)
    login_risk = compute_login_risk(row)
    graph_risk = compute_graph_risk(row)

    risk_score = (
        w["anomaly_score"] * anomaly_score
        + w["financial_risk"] * financial_risk
        + w["login_risk"] * login_risk
        + w["graph_risk"] * graph_risk
    )
    risk_score = float(np.clip(risk_score, 0.0, 1.0))

    # Determine risk level
    if risk_score < RISK_THRESHOLDS["LOW"][1]:
        risk_level = "LOW"
    elif risk_score < RISK_THRESHOLDS["MEDIUM"][1]:
        risk_level = "MEDIUM"
    else:
        risk_level = "HIGH"

    components = {
        "anomaly_score": round(anomaly_score, 4),
        "financial_risk": round(financial_risk, 4),
        "login_risk": round(login_risk, 4),
        "graph_risk": round(graph_risk, 4),
    }

    return round(risk_score, 4), risk_level, components


def score_dataframe(
    df: pd.DataFrame,
    if_scores: np.ndarray,
    lstm_scores: np.ndarray,
    if_weight: float = 0.6,
    lstm_weight: float = 0.4,
) -> pd.DataFrame:
    """
    Apply risk scoring to an entire DataFrame of events.

    Args:
        df: Featured event DataFrame.
        if_scores: Isolation Forest anomaly scores.
        lstm_scores: LSTM Autoencoder anomaly scores.
        if_weight: Weight for IF score in combined score.
        lstm_weight: Weight for LSTM score in combined score.

    Returns:
        DataFrame with added risk columns.
    """
    logger.info(f"[RiskEngine] Scoring {len(df):,} events...")

    # Combined anomaly score
    combined_anomaly = if_weight * if_scores + lstm_weight * lstm_scores

    risk_scores = []
    risk_levels = []
    financial_risks = []
    login_risks = []
    graph_risks = []

    for idx, (row_idx, row) in enumerate(df.iterrows()):
        row_dict = row.to_dict()
        anomaly = float(combined_anomaly[idx])

        score, level, components = compute_risk_score(anomaly, row_dict)
        risk_scores.append(score)
        risk_levels.append(level)
        financial_risks.append(components["financial_risk"])
        login_risks.append(components["login_risk"])
        graph_risks.append(components["graph_risk"])

    df = df.copy()
    df["if_score"] = if_scores
    df["lstm_score"] = lstm_scores
    df["anomaly_score"] = combined_anomaly
    df["financial_risk"] = financial_risks
    df["login_risk"] = login_risks
    df["graph_risk"] = graph_risks
    df["risk_score"] = risk_scores
    df["risk_level"] = risk_levels

    high_count = sum(1 for l in risk_levels if l == "HIGH")
    med_count = sum(1 for l in risk_levels if l == "MEDIUM")
    logger.info(f"[RiskEngine] HIGH: {high_count:,} | MEDIUM: {med_count:,} | LOW: {len(df) - high_count - med_count:,}")

    return df