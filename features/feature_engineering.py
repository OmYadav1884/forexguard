"""
feature_engineering.py — ForexGuard Feature Engineering Pipeline
Computes 23 high-signal behavioral features per user event window.
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy as scipy_entropy
from sklearn.preprocessing import MinMaxScaler
from typing import Optional, Tuple
import logging

from data.schema import FEATURE_NAMES, SEQUENCE_LENGTH, N_FEATURES

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# UTILITY
# ─────────────────────────────────────────────

def safe_zscore(series: pd.Series, window: int = 7) -> pd.Series:
    """
    Compute rolling z-score with safe division.

    Args:
        series: Input series.
        window: Rolling window size.

    Returns:
        Z-score series.
    """
    rolling_mean = series.rolling(window=window, min_periods=1).mean()
    rolling_std = series.rolling(window=window, min_periods=1).std().replace(0, 1e-9)
    return ((series - rolling_mean) / rolling_std).fillna(0.0)


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute great-circle distance in km between two geo coordinates.

    Args:
        lat1, lon1: First location.
        lat2, lon2: Second location.

    Returns:
        Distance in kilometers.
    """
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlambda / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


# Approximate lat/lon mapping for our synthetic geo locations
GEO_COORDS = {
    "Mumbai, India": (19.08, 72.88),
    "Delhi, India": (28.61, 77.21),
    "Bangalore, India": (12.97, 77.59),
    "London, UK": (51.51, -0.13),
    "New York, USA": (40.71, -74.01),
    "Dubai, UAE": (25.20, 55.27),
    "Singapore": (1.35, 103.82),
    "Hong Kong": (22.32, 114.17),
    "Frankfurt, Germany": (50.11, 8.68),
    "Moscow, Russia": (55.75, 37.62),
    "Lagos, Nigeria": (6.52, 3.38),
    "Nairobi, Kenya": (-1.29, 36.82),
    "Sydney, Australia": (-33.87, 151.21),
    "Toronto, Canada": (43.65, -79.38),
    "Tokyo, Japan": (35.68, 139.69),
    "Unknown": (0.0, 0.0),
}


def geo_to_coords(geo: str) -> Tuple[float, float]:
    """Convert geo string to (lat, lon) coordinates."""
    return GEO_COORDS.get(geo, (0.0, 0.0))


# ─────────────────────────────────────────────
# STAGE 1: ROLLING STATISTICAL FEATURES
# ─────────────────────────────────────────────

def compute_rolling_stats(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute per-user rolling z-scores for financial activity.

    Features produced:
        deposit_zscore, withdrawal_zscore,
        trade_volume_zscore, pnl_volatility_7d
    """
    df = df.sort_values(["user_id", "timestamp"])

    for col, feat in [
        ("deposit_amount", "deposit_zscore"),
        ("withdrawal_amount", "withdrawal_zscore"),
        ("trade_volume", "trade_volume_zscore"),
    ]:
        df[feat] = df.groupby("user_id")[col].transform(
            lambda s: safe_zscore(s, window=7)
        )

    # PnL volatility = rolling std of profit_loss over last 7 events
    df["pnl_volatility_7d"] = df.groupby("user_id")["profit_loss"].transform(
        lambda s: s.rolling(window=7, min_periods=1).std().fillna(0.0)
    )

    return df


# ─────────────────────────────────────────────
# STAGE 2: SESSION BEHAVIOR FEATURES
# ─────────────────────────────────────────────

def compute_session_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute session behavior features to detect bot-like activity.

    Features produced:
        session_duration_zscore, rapid_navigation_score, click_rate
    """
    df["session_duration_zscore"] = df.groupby("user_id")["session_duration"].transform(
        lambda s: safe_zscore(s, window=7)
    )

    # Rapid navigation = click_rate / (session_duration / 60 + 1)
    df["rapid_navigation_score"] = df["click_rate"] / (
        (df["session_duration"] / 60.0).clip(lower=0.1) + 1.0
    )

    # click_rate is already a feature — keep as-is (already in schema)
    df["click_rate"] = df["click_rate"].fillna(0.0)

    return df


# ─────────────────────────────────────────────
# STAGE 3: TEMPORAL BEHAVIOR FEATURES
# ─────────────────────────────────────────────

def compute_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute inter-event time and time-of-day anomaly features.

    Features produced:
        time_since_last_login, time_since_last_trade, night_login_flag
    """
    df = df.sort_values(["user_id", "timestamp"])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    def time_since_last(group: pd.DataFrame, event_type: str) -> pd.Series:
        """Compute minutes since the last event of a given type per user."""
        mask = group["event_type"] == event_type
        result = pd.Series(index=group.index, dtype=float)
        last_ts = None
        for idx in group.index:
            if last_ts is not None:
                delta = (group.at[idx, "timestamp"] - last_ts).total_seconds() / 60.0
                result.at[idx] = delta
            else:
                result.at[idx] = 0.0
            if group.at[idx, "event_type"] == event_type:
                last_ts = group.at[idx, "timestamp"]
        return result

    df["time_since_last_login"] = df.groupby("user_id", group_keys=False).apply(
        lambda g: time_since_last(g, "login")
    )
    df["time_since_last_trade"] = df.groupby("user_id", group_keys=False).apply(
        lambda g: time_since_last(g, "trade")
    )

    # Night login: hour < 5 OR hour >= 23
    df["hour"] = df["timestamp"].dt.hour
    df["night_login_flag"] = (
        ((df["hour"] < 5) | (df["hour"] >= 23)) & (df["event_type"] == "login")
    ).astype(float)
    df = df.drop(columns=["hour"])

    # Clip and fill
    df["time_since_last_login"] = df["time_since_last_login"].clip(0, 10_000).fillna(0.0)
    df["time_since_last_trade"] = df["time_since_last_trade"].clip(0, 10_000).fillna(0.0)

    return df


# ─────────────────────────────────────────────
# STAGE 4: DEVICE / IP RISK FEATURES
# ─────────────────────────────────────────────

def compute_device_ip_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute device and IP anomaly features.

    Features produced:
        ip_switch_rate, unique_device_count, geo_jump_score
    """
    df = df.sort_values(["user_id", "timestamp"])

    # IP switch rate: number of unique IPs in last 5 events per user
    def ip_switch_rate(group: pd.DataFrame) -> pd.Series:
        ips = group["ip_address"].values
        result = np.zeros(len(group))
        for i in range(len(group)):
            window = ips[max(0, i - 4): i + 1]
            result[i] = len(set(window))
        return pd.Series(result, index=group.index)

    df["ip_switch_rate"] = df.groupby("user_id", group_keys=False).apply(ip_switch_rate)

    # Unique device count per user (cumulative)
    def unique_device_count(group: pd.DataFrame) -> pd.Series:
        devices = group["device_id"].values
        result = np.zeros(len(group))
        seen = set()
        for i, dev in enumerate(devices):
            seen.add(dev)
            result[i] = len(seen)
        return pd.Series(result, index=group.index)

    df["unique_device_count"] = df.groupby("user_id", group_keys=False).apply(unique_device_count)

    # Geo jump score: haversine distance from previous event
    def geo_jump_score(group: pd.DataFrame) -> pd.Series:
        geos = group["geo_location"].values
        result = np.zeros(len(group))
        for i in range(1, len(group)):
            lat1, lon1 = geo_to_coords(geos[i - 1])
            lat2, lon2 = geo_to_coords(geos[i])
            result[i] = haversine_distance(lat1, lon1, lat2, lon2)
        return pd.Series(result, index=group.index)

    df["geo_jump_score"] = df.groupby("user_id", group_keys=False).apply(geo_jump_score)

    return df


# ─────────────────────────────────────────────
# STAGE 5: GRAPH-BASED RISK FEATURES
# ─────────────────────────────────────────────

def compute_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute lightweight graph-based fraud ring indicators.

    Features produced:
        shared_ip_users, device_reuse_score, trade_sync_score
    """
    # Shared IP users: how many unique users share this IP
    ip_user_counts = df.groupby("ip_address")["user_id"].transform("nunique")
    df["shared_ip_users"] = ip_user_counts.astype(float)

    # Device reuse score: how many unique users share this device
    device_user_counts = df.groupby("device_id")["user_id"].transform("nunique")
    df["device_reuse_score"] = device_user_counts.astype(float)

    # Trade sync score: per 1-minute bucket, how many users traded same instrument
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["minute_bucket"] = df["timestamp"].dt.floor("1min").astype(str)
    trade_df = df[df["event_type"] == "trade"].copy()

    if not trade_df.empty:
        sync_counts = (
            trade_df.groupby(["minute_bucket", "instrument"])["user_id"]
            .transform("nunique")
            .astype(float)
        )
        df.loc[trade_df.index, "trade_sync_score"] = sync_counts
    df["trade_sync_score"] = df["trade_sync_score"].fillna(1.0)
    df = df.drop(columns=["minute_bucket"])

    return df


# ─────────────────────────────────────────────
# STAGE 6: TRADING BEHAVIOR FEATURES
# ─────────────────────────────────────────────

def compute_trading_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Detect abnormal trading strategies.

    Features produced:
        instrument_entropy, margin_usage_ratio, pnl_burst_score
    """
    # Instrument entropy per user (rolling 10 trades)
    def instrument_entropy(group: pd.DataFrame) -> pd.Series:
        instruments = group["instrument"].fillna("none").values
        result = np.zeros(len(group))
        for i in range(len(group)):
            window = instruments[max(0, i - 9): i + 1]
            counts = pd.Series(window).value_counts(normalize=True).values
            result[i] = float(scipy_entropy(counts + 1e-9))
        return pd.Series(result, index=group.index)

    df["instrument_entropy"] = df.groupby("user_id", group_keys=False).apply(instrument_entropy)

    # Margin usage ratio: margin_used / trade_volume (or 0)
    df["margin_usage_ratio"] = np.where(
        df["trade_volume"] > 0,
        df["margin_used"] / (df["trade_volume"] + 1e-9),
        0.0,
    )

    # PnL burst score: rolling max |profit_loss| / rolling mean |profit_loss|
    def pnl_burst(group: pd.DataFrame) -> pd.Series:
        pnl = group["profit_loss"].abs()
        rolling_max = pnl.rolling(window=5, min_periods=1).max()
        rolling_mean = pnl.rolling(window=5, min_periods=1).mean().replace(0, 1e-9)
        return (rolling_max / rolling_mean).fillna(1.0)

    df["pnl_burst_score"] = df.groupby("user_id", group_keys=False).apply(pnl_burst)

    return df


# ─────────────────────────────────────────────
# STAGE 7: LOGIN / KYC RISK FEATURES
# ─────────────────────────────────────────────

def compute_login_kyc_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute login failure and KYC change risk signals.

    Features produced:
        failed_login_attempts, kyc_status_change_flag
    """
    # failed_login_attempts already in schema — normalize to 0-1
    df["failed_login_attempts"] = df["failed_login_attempts"].clip(0, 20).astype(float)

    # KYC status change flag: 1 if this event is a kyc_update
    df["kyc_status_change_flag"] = (df["event_type"] == "kyc_update").astype(float)

    return df


# ─────────────────────────────────────────────
# STAGE 8: FINANCIAL RISK FLAGS
# ─────────────────────────────────────────────

def compute_financial_flags(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute binary financial risk flags.

    Features produced:
        large_withdrawal_flag, deposit_withdraw_no_trade_flag
    """
    # Large withdrawal: withdrawal > 5x user's rolling mean withdrawal
    def large_withdrawal_flag(group: pd.DataFrame) -> pd.Series:
        w = group["withdrawal_amount"]
        rolling_mean = w.rolling(window=10, min_periods=1).mean().replace(0, 1e-9)
        return (w > 5 * rolling_mean).astype(float)

    df["large_withdrawal_flag"] = df.groupby("user_id", group_keys=False).apply(large_withdrawal_flag)

    # Deposit-withdraw-no-trade flag
    # 1 if: deposit in last 3 events, no trade, and current event is withdrawal
    def deposit_no_trade_withdrawal(group: pd.DataFrame) -> pd.Series:
        events = group["event_type"].values
        result = np.zeros(len(group))
        for i in range(len(group)):
            if events[i] == "withdrawal":
                window = events[max(0, i - 5): i]
                has_deposit = "deposit" in window
                has_trade = "trade" in window
                if has_deposit and not has_trade:
                    result[i] = 1.0
        return pd.Series(result, index=group.index)

    df["deposit_withdraw_no_trade_flag"] = df.groupby("user_id", group_keys=False).apply(
        deposit_no_trade_withdrawal
    )

    return df


# ─────────────────────────────────────────────
# FULL PIPELINE
# ─────────────────────────────────────────────

def build_feature_matrix(df: pd.DataFrame) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    Run the full feature engineering pipeline on the event DataFrame.

    Args:
        df: Raw event DataFrame.

    Returns:
        Tuple of (feature_df, feature_matrix_array).
    """
    logger.info("[Features] Running feature engineering pipeline...")

    df = df.copy()

    # Add placeholder columns for features that will be computed
    for col in [
        "deposit_zscore", "withdrawal_zscore", "trade_volume_zscore", "pnl_volatility_7d",
        "session_duration_zscore", "rapid_navigation_score",
        "time_since_last_login", "time_since_last_trade", "night_login_flag",
        "ip_switch_rate", "unique_device_count", "geo_jump_score",
        "shared_ip_users", "device_reuse_score", "trade_sync_score",
        "instrument_entropy", "margin_usage_ratio", "pnl_burst_score",
        "kyc_status_change_flag", "large_withdrawal_flag", "deposit_withdraw_no_trade_flag",
    ]:
        df[col] = 0.0

    df = compute_rolling_stats(df)
    logger.info("[Features] Stage 1/8 done — rolling stats")

    df = compute_session_features(df)
    logger.info("[Features] Stage 2/8 done — session features")

    df = compute_temporal_features(df)
    logger.info("[Features] Stage 3/8 done — temporal features")

    df = compute_device_ip_features(df)
    logger.info("[Features] Stage 4/8 done — device/IP features")

    df = compute_graph_features(df)
    logger.info("[Features] Stage 5/8 done — graph features")

    df = compute_trading_features(df)
    logger.info("[Features] Stage 6/8 done — trading features")

    df = compute_login_kyc_features(df)
    logger.info("[Features] Stage 7/8 done — login/KYC features")

    df = compute_financial_flags(df)
    logger.info("[Features] Stage 8/8 done — financial flags")

    # Extract feature matrix
    available_features = [f for f in FEATURE_NAMES if f in df.columns]
    feature_matrix = df[available_features].fillna(0.0).values

    logger.info(f"[Features] Feature matrix shape: {feature_matrix.shape}")
    return df, feature_matrix


# ─────────────────────────────────────────────
# NORMALIZATION
# ─────────────────────────────────────────────

def fit_scaler(feature_matrix: np.ndarray) -> MinMaxScaler:
    """Fit a MinMaxScaler on the feature matrix."""
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaler.fit(feature_matrix)
    return scaler


def scale_features(feature_matrix: np.ndarray, scaler: MinMaxScaler) -> np.ndarray:
    """Transform feature matrix using a fitted scaler."""
    return scaler.transform(feature_matrix)


# ─────────────────────────────────────────────
# SEQUENCE BUILDER (for LSTM)
# ─────────────────────────────────────────────

def build_sequences(
    df: pd.DataFrame,
    scaled_features: np.ndarray,
    seq_len: int = SEQUENCE_LENGTH,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build per-user sliding window sequences for LSTM input.

    Args:
        df: Feature DataFrame with user_id column.
        scaled_features: Scaled feature matrix (n_events, n_features).
        seq_len: Sequence length (number of events per window).

    Returns:
        Tuple of (sequences array, row index mapping).
        sequences shape: (n_sequences, seq_len, n_features)
    """
    df = df.reset_index(drop=True)
    sequences = []
    indices = []

    for user_id, group in df.groupby("user_id"):
        group_indices = group.index.tolist()
        if len(group_indices) < 2:
            continue

        user_features = scaled_features[group_indices]

        for i in range(len(user_features)):
            start = max(0, i - seq_len + 1)
            window = user_features[start: i + 1]

            # Pad with zeros if window is shorter than seq_len
            if len(window) < seq_len:
                pad = np.zeros((seq_len - len(window), scaled_features.shape[1]))
                window = np.vstack([pad, window])

            sequences.append(window)
            indices.append(group_indices[i])

    sequences_array = np.array(sequences, dtype=np.float32)
    indices_array = np.array(indices)

    logger.info(f"[Features] Built {len(sequences_array):,} sequences — shape: {sequences_array.shape}")
    return sequences_array, indices_array