"""
schema.py — ForexGuard Event Schema
Defines the structure of all synthetic events in the system.
"""

from dataclasses import dataclass, field
from typing import Optional
from datetime import datetime


@dataclass
class TradingEvent:
    """Represents a single trading platform event."""

    # Core identifiers
    event_id: str
    timestamp: datetime
    user_id: int
    account_id: str
    event_type: str  # login, trade, deposit, withdrawal, kyc_update, etc.

    # Network / Device
    ip_address: str
    device_id: str
    geo_location: str  # e.g. "Mumbai, India"
    session_id: str

    # Login fields
    login_success: Optional[bool] = None
    failed_login_attempts: int = 0

    # Financial fields
    deposit_amount: float = 0.0
    withdrawal_amount: float = 0.0

    # Trade fields
    trade_id: Optional[str] = None
    instrument: Optional[str] = None       # EUR/USD, BTC/USD, etc.
    lot_size: float = 0.0
    trade_volume: float = 0.0
    margin_used: float = 0.0
    profit_loss: float = 0.0

    # KYC / Account
    kyc_status: str = "verified"           # pending, verified, rejected
    account_modification: bool = False

    # Session
    session_duration: float = 0.0         # seconds
    pages_visited: int = 0
    click_rate: float = 0.0               # clicks per minute

    # Support / Docs
    document_upload_count: int = 0
    support_ticket_count: int = 0

    # Fraud label (for evaluation only)
    is_fraud: bool = False
    fraud_type: Optional[str] = None


# Valid event types
EVENT_TYPES = [
    "login",
    "trade",
    "deposit",
    "withdrawal",
    "kyc_update",
    "document_upload",
    "support_ticket",
    "session_activity",
]

# Valid instruments
INSTRUMENTS = [
    "EUR/USD", "GBP/USD", "USD/JPY", "AUD/USD",
    "USD/CHF", "NZD/USD", "USD/CAD",
    "BTC/USD", "ETH/USD", "XAU/USD",
    "US30", "SPX500", "NAS100",
]

# Geo locations
GEO_LOCATIONS = [
    "Mumbai, India", "Delhi, India", "Bangalore, India",
    "London, UK", "New York, USA", "Dubai, UAE",
    "Singapore", "Hong Kong", "Frankfurt, Germany",
    "Moscow, Russia", "Lagos, Nigeria", "Nairobi, Kenya",
    "Sydney, Australia", "Toronto, Canada", "Tokyo, Japan",
]

# Risk weights for scoring
RISK_WEIGHTS = {
    "anomaly_score": 0.5,
    "financial_risk": 0.2,
    "login_risk": 0.2,
    "graph_risk": 0.1,
}

# Risk thresholds
RISK_THRESHOLDS = {
    "LOW": (0.0, 0.4),
    "MEDIUM": (0.4, 0.7),
    "HIGH": (0.7, 1.0),
}

# Feature names (22 features)
FEATURE_NAMES = [
    "deposit_zscore",
    "withdrawal_zscore",
    "trade_volume_zscore",
    "pnl_volatility_7d",
    "session_duration_zscore",
    "rapid_navigation_score",
    "click_rate",
    "time_since_last_login",
    "time_since_last_trade",
    "night_login_flag",
    "ip_switch_rate",
    "unique_device_count",
    "geo_jump_score",
    "shared_ip_users",
    "device_reuse_score",
    "trade_sync_score",
    "instrument_entropy",
    "margin_usage_ratio",
    "pnl_burst_score",
    "failed_login_attempts",
    "kyc_status_change_flag",
    "large_withdrawal_flag",
    "deposit_withdraw_no_trade_flag",
]

SEQUENCE_LENGTH = 20   # events per LSTM sequence
N_FEATURES = len(FEATURE_NAMES)  # 23 total