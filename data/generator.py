"""
generator.py — ForexGuard Synthetic Data Generator
Generates ~50,000 realistic trading events with injected fraud patterns.
"""

import uuid
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import List, Dict, Tuple

from data.schema import EVENT_TYPES, INSTRUMENTS, GEO_LOCATIONS


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

N_EVENTS = 50_000
N_USERS = 500
N_FRAUD_USERS = 50          # 10% fraudulent users
FRAUD_INJECTION_RATE = 0.08  # 8% of events are anomalous

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2024, 6, 30)


# ─────────────────────────────────────────────
# HELPER FUNCTIONS
# ─────────────────────────────────────────────

def random_ip(region: str = "normal") -> str:
    """Generate a random IP address, optionally from a suspicious region."""
    if region == "suspicious":
        # Shared fraud hub IPs
        suspicious_ips = [
            "185.220.101.45", "185.220.101.46", "185.220.101.47",
            "91.108.4.0", "91.108.4.1", "5.188.10.100",
        ]
        return random.choice(suspicious_ips)
    octets = [random.randint(1, 254) for _ in range(4)]
    return ".".join(map(str, octets))


def random_device() -> str:
    """Generate a random device fingerprint."""
    return f"DEV-{uuid.uuid4().hex[:8].upper()}"


def random_timestamp(start: datetime, end: datetime) -> datetime:
    """Generate a random timestamp between start and end."""
    delta = end - start
    random_seconds = random.randint(0, int(delta.total_seconds()))
    return start + timedelta(seconds=random_seconds)


def random_geo(suspicious: bool = False) -> str:
    """Return a geo location, optionally suspicious (far from user's usual)."""
    if suspicious:
        return random.choice(["Moscow, Russia", "Lagos, Nigeria", "Unknown"])
    return random.choice(GEO_LOCATIONS[:9])  # normal regions


# ─────────────────────────────────────────────
# USER PROFILE BUILDER
# ─────────────────────────────────────────────

def build_user_profiles(n_users: int, n_fraud: int) -> Dict[int, Dict]:
    """Build baseline profiles for each simulated user."""
    profiles = {}
    fraud_user_ids = set(random.sample(range(1, n_users + 1), n_fraud))

    for uid in range(1, n_users + 1):
        is_fraud = uid in fraud_user_ids
        profiles[uid] = {
            "user_id": uid,
            "account_id": f"ACC-{uid:05d}",
            "is_fraud": is_fraud,
            "primary_ip": random_ip(),
            "primary_device": random_device(),
            "primary_geo": random.choice(GEO_LOCATIONS[:9]),
            "avg_deposit": random.uniform(500, 10_000),
            "avg_withdrawal": random.uniform(200, 5_000),
            "avg_trade_volume": random.uniform(0.1, 50.0),
            "preferred_instruments": random.sample(INSTRUMENTS, k=random.randint(2, 5)),
            "kyc_status": "verified",
            "last_login": START_DATE,
            "last_trade": START_DATE,
            "recent_ips": [],
            "recent_devices": [],
        }
    return profiles


# ─────────────────────────────────────────────
# NORMAL EVENT GENERATORS
# ─────────────────────────────────────────────

def gen_login_event(user: Dict, ts: datetime) -> Dict:
    """Generate a normal login event."""
    return {
        "event_id": str(uuid.uuid4()),
        "timestamp": ts,
        "user_id": user["user_id"],
        "account_id": user["account_id"],
        "event_type": "login",
        "ip_address": user["primary_ip"],
        "device_id": user["primary_device"],
        "geo_location": user["primary_geo"],
        "session_id": f"SES-{uuid.uuid4().hex[:8]}",
        "login_success": True,
        "failed_login_attempts": 0,
        "deposit_amount": 0.0,
        "withdrawal_amount": 0.0,
        "trade_id": None,
        "instrument": None,
        "lot_size": 0.0,
        "trade_volume": 0.0,
        "margin_used": 0.0,
        "profit_loss": 0.0,
        "kyc_status": user["kyc_status"],
        "account_modification": False,
        "session_duration": random.uniform(300, 3600),
        "pages_visited": random.randint(3, 20),
        "click_rate": random.uniform(5, 30),
        "document_upload_count": 0,
        "support_ticket_count": 0,
        "is_fraud": False,
        "fraud_type": None,
    }


def gen_trade_event(user: Dict, ts: datetime) -> Dict:
    """Generate a normal trade event."""
    instrument = random.choice(user["preferred_instruments"])
    lot_size = round(random.uniform(0.01, 5.0), 2)
    volume = lot_size * random.uniform(1000, 100_000)
    margin = volume * random.uniform(0.01, 0.05)
    pnl = random.gauss(0, volume * 0.002)

    return {
        "event_id": str(uuid.uuid4()),
        "timestamp": ts,
        "user_id": user["user_id"],
        "account_id": user["account_id"],
        "event_type": "trade",
        "ip_address": user["primary_ip"],
        "device_id": user["primary_device"],
        "geo_location": user["primary_geo"],
        "session_id": f"SES-{uuid.uuid4().hex[:8]}",
        "login_success": None,
        "failed_login_attempts": 0,
        "deposit_amount": 0.0,
        "withdrawal_amount": 0.0,
        "trade_id": f"TRD-{uuid.uuid4().hex[:8]}",
        "instrument": instrument,
        "lot_size": lot_size,
        "trade_volume": round(volume, 2),
        "margin_used": round(margin, 2),
        "profit_loss": round(pnl, 2),
        "kyc_status": user["kyc_status"],
        "account_modification": False,
        "session_duration": random.uniform(60, 1800),
        "pages_visited": random.randint(1, 5),
        "click_rate": random.uniform(2, 15),
        "document_upload_count": 0,
        "support_ticket_count": 0,
        "is_fraud": False,
        "fraud_type": None,
    }


def gen_deposit_event(user: Dict, ts: datetime) -> Dict:
    """Generate a normal deposit event."""
    amount = round(np.random.lognormal(
        mean=np.log(user["avg_deposit"]),
        sigma=0.5
    ), 2)

    return {
        "event_id": str(uuid.uuid4()),
        "timestamp": ts,
        "user_id": user["user_id"],
        "account_id": user["account_id"],
        "event_type": "deposit",
        "ip_address": user["primary_ip"],
        "device_id": user["primary_device"],
        "geo_location": user["primary_geo"],
        "session_id": f"SES-{uuid.uuid4().hex[:8]}",
        "login_success": None,
        "failed_login_attempts": 0,
        "deposit_amount": amount,
        "withdrawal_amount": 0.0,
        "trade_id": None,
        "instrument": None,
        "lot_size": 0.0,
        "trade_volume": 0.0,
        "margin_used": 0.0,
        "profit_loss": 0.0,
        "kyc_status": user["kyc_status"],
        "account_modification": False,
        "session_duration": random.uniform(60, 300),
        "pages_visited": random.randint(2, 6),
        "click_rate": random.uniform(3, 12),
        "document_upload_count": 0,
        "support_ticket_count": 0,
        "is_fraud": False,
        "fraud_type": None,
    }


def gen_withdrawal_event(user: Dict, ts: datetime) -> Dict:
    """Generate a normal withdrawal event."""
    amount = round(np.random.lognormal(
        mean=np.log(user["avg_withdrawal"]),
        sigma=0.4
    ), 2)

    return {
        "event_id": str(uuid.uuid4()),
        "timestamp": ts,
        "user_id": user["user_id"],
        "account_id": user["account_id"],
        "event_type": "withdrawal",
        "ip_address": user["primary_ip"],
        "device_id": user["primary_device"],
        "geo_location": user["primary_geo"],
        "session_id": f"SES-{uuid.uuid4().hex[:8]}",
        "login_success": None,
        "failed_login_attempts": 0,
        "deposit_amount": 0.0,
        "withdrawal_amount": amount,
        "trade_id": None,
        "instrument": None,
        "lot_size": 0.0,
        "trade_volume": 0.0,
        "margin_used": 0.0,
        "profit_loss": 0.0,
        "kyc_status": user["kyc_status"],
        "account_modification": False,
        "session_duration": random.uniform(60, 300),
        "pages_visited": random.randint(2, 6),
        "click_rate": random.uniform(3, 10),
        "document_upload_count": 0,
        "support_ticket_count": 0,
        "is_fraud": False,
        "fraud_type": None,
    }


# ─────────────────────────────────────────────
# FRAUD PATTERN INJECTORS
# ─────────────────────────────────────────────

def inject_rapid_ip_switch(user: Dict, ts: datetime) -> List[Dict]:
    """Inject rapid IP switching pattern — multiple IPs in short time."""
    events = []
    for i in range(random.randint(3, 7)):
        event = gen_login_event(user, ts + timedelta(minutes=i * 2))
        event["ip_address"] = random_ip("suspicious") if i % 2 == 0 else random_ip()
        event["is_fraud"] = True
        event["fraud_type"] = "rapid_ip_switch"
        events.append(event)
    return events


def inject_night_login(user: Dict, ts: datetime) -> Dict:
    """Inject a login at unusual hours (2–4 AM)."""
    night_ts = ts.replace(hour=random.randint(2, 4), minute=random.randint(0, 59))
    event = gen_login_event(user, night_ts)
    event["ip_address"] = random_ip("suspicious")
    event["device_id"] = random_device()   # new device
    event["geo_location"] = random_geo(suspicious=True)
    event["is_fraud"] = True
    event["fraud_type"] = "night_login_new_device"
    return event


def inject_large_withdrawal(user: Dict, ts: datetime) -> List[Dict]:
    """Inject deposit → no trade → large withdrawal pattern."""
    events = []

    # Step 1: Deposit
    deposit = gen_deposit_event(user, ts)
    deposit["deposit_amount"] = round(user["avg_deposit"] * random.uniform(5, 15), 2)
    deposit["is_fraud"] = True
    deposit["fraud_type"] = "structuring_deposit"
    events.append(deposit)

    # Step 2: Immediate large withdrawal (no trade)
    withdrawal = gen_withdrawal_event(user, ts + timedelta(minutes=random.randint(5, 30)))
    withdrawal["withdrawal_amount"] = deposit["deposit_amount"] * random.uniform(0.8, 1.0)
    withdrawal["is_fraud"] = True
    withdrawal["fraud_type"] = "deposit_withdraw_no_trade"
    events.append(withdrawal)

    return events


def inject_volume_spike(user: Dict, ts: datetime) -> List[Dict]:
    """Inject a sudden 10x trade volume spike."""
    events = []
    for _ in range(random.randint(3, 8)):
        event = gen_trade_event(user, ts + timedelta(minutes=random.randint(1, 10)))
        event["trade_volume"] = round(user["avg_trade_volume"] * random.uniform(8, 20) * 100_000, 2)
        event["lot_size"] = round(event["trade_volume"] / 100_000, 2)
        event["margin_used"] = round(event["trade_volume"] * 0.05, 2)
        event["profit_loss"] = round(random.gauss(0, event["trade_volume"] * 0.005), 2)
        event["is_fraud"] = True
        event["fraud_type"] = "volume_spike"
        events.append(event)
    return events


def inject_single_instrument_abuse(user: Dict, ts: datetime) -> List[Dict]:
    """Inject single instrument abuse — only trading one instrument obsessively."""
    events = []
    single_instrument = "EUR/USD"
    for i in range(random.randint(10, 20)):
        event = gen_trade_event(user, ts + timedelta(minutes=i * 5))
        event["instrument"] = single_instrument
        event["profit_loss"] = round(abs(random.gauss(0, 500)) * random.choice([-1, 1]) * 3, 2)
        event["is_fraud"] = True
        event["fraud_type"] = "single_instrument_abuse"
        events.append(event)
    return events


def inject_failed_logins(user: Dict, ts: datetime) -> List[Dict]:
    """Inject repeated failed login attempts (credential stuffing)."""
    events = []
    for i in range(random.randint(5, 15)):
        event = gen_login_event(user, ts + timedelta(seconds=i * 30))
        event["login_success"] = False
        event["failed_login_attempts"] = i + 1
        event["ip_address"] = random_ip("suspicious")
        event["is_fraud"] = True
        event["fraud_type"] = "credential_stuffing"
        events.append(event)
    return events


def inject_kyc_fraud(user: Dict, ts: datetime) -> List[Dict]:
    """Inject KYC update followed by immediate withdrawal."""
    events = []

    # KYC update
    kyc_event = gen_login_event(user, ts)
    kyc_event["event_type"] = "kyc_update"
    kyc_event["kyc_status"] = "pending"
    kyc_event["account_modification"] = True
    kyc_event["document_upload_count"] = random.randint(1, 3)
    kyc_event["is_fraud"] = True
    kyc_event["fraud_type"] = "kyc_manipulation"
    events.append(kyc_event)

    # Immediate withdrawal
    withdrawal = gen_withdrawal_event(user, ts + timedelta(minutes=random.randint(5, 15)))
    withdrawal["withdrawal_amount"] = round(user["avg_withdrawal"] * random.uniform(3, 8), 2)
    withdrawal["is_fraud"] = True
    withdrawal["fraud_type"] = "kyc_withdrawal_abuse"
    events.append(withdrawal)

    return events


def inject_shared_ip_ring(users: List[Dict], ts: datetime) -> List[Dict]:
    """Inject shared IP fraud ring — multiple accounts using same IP."""
    events = []
    shared_ip = random_ip("suspicious")
    ring_users = random.sample(users, min(len(users), random.randint(5, 15)))

    for user in ring_users:
        event = gen_trade_event(user, ts + timedelta(seconds=random.randint(0, 300)))
        event["ip_address"] = shared_ip
        event["is_fraud"] = True
        event["fraud_type"] = "shared_ip_ring"
        events.append(event)

    return events


def inject_mirror_trading(users: List[Dict], ts: datetime) -> List[Dict]:
    """Inject synchronized mirror trading across multiple accounts."""
    events = []
    if len(users) < 2:
        return events

    instrument = random.choice(INSTRUMENTS)
    base_volume = random.uniform(10, 100) * 100_000

    sync_users = random.sample(users, min(len(users), random.randint(3, 8)))
    for user in sync_users:
        event = gen_trade_event(user, ts + timedelta(seconds=random.randint(0, 60)))
        event["instrument"] = instrument
        event["trade_volume"] = round(base_volume * random.uniform(0.95, 1.05), 2)
        event["is_fraud"] = True
        event["fraud_type"] = "mirror_trading"
        events.append(event)

    return events


# ─────────────────────────────────────────────
# MAIN GENERATOR
# ─────────────────────────────────────────────

def generate_synthetic_dataset(n_events: int = N_EVENTS) -> pd.DataFrame:
    """
    Generate the full synthetic dataset of trading events.

    Returns:
        pd.DataFrame: All events sorted by timestamp.
    """
    print(f"[DataGen] Building {n_events:,} synthetic events for {N_USERS} users...")

    profiles = build_user_profiles(N_USERS, N_FRAUD_USERS)
    all_users = list(profiles.values())
    fraud_users = [u for u in all_users if u["is_fraud"]]
    normal_users = [u for u in all_users if not u["is_fraud"]]

    events: List[Dict] = []

    # ── Normal event generation ──────────────────
    normal_event_count = int(n_events * 0.92)
    event_weights = {
        "login": 0.25,
        "trade": 0.35,
        "deposit": 0.12,
        "withdrawal": 0.10,
        "session_activity": 0.10,
        "kyc_update": 0.03,
        "document_upload": 0.03,
        "support_ticket": 0.02,
    }
    event_types_list = list(event_weights.keys())
    event_probs = list(event_weights.values())

    for _ in range(normal_event_count):
        user = random.choice(all_users)
        ts = random_timestamp(START_DATE, END_DATE)
        etype = random.choices(event_types_list, weights=event_probs)[0]

        if etype == "login":
            events.append(gen_login_event(user, ts))
        elif etype == "trade":
            events.append(gen_trade_event(user, ts))
        elif etype == "deposit":
            events.append(gen_deposit_event(user, ts))
        elif etype == "withdrawal":
            events.append(gen_withdrawal_event(user, ts))
        else:
            # Generic session/support/kyc/doc events
            base = gen_login_event(user, ts)
            base["event_type"] = etype
            base["session_duration"] = random.uniform(30, 600)
            events.append(base)

    # ── Fraud pattern injection ──────────────────
    print(f"[DataGen] Injecting fraud patterns into {N_FRAUD_USERS} fraud users...")

    for user in fraud_users:
        ts_base = random_timestamp(START_DATE, END_DATE)
        fraud_choice = random.choice([
            "rapid_ip", "night_login", "large_withdrawal",
            "volume_spike", "instrument_abuse", "failed_logins",
            "kyc_fraud",
        ])

        if fraud_choice == "rapid_ip":
            events.extend(inject_rapid_ip_switch(user, ts_base))
        elif fraud_choice == "night_login":
            events.append(inject_night_login(user, ts_base))
        elif fraud_choice == "large_withdrawal":
            events.extend(inject_large_withdrawal(user, ts_base))
        elif fraud_choice == "volume_spike":
            events.extend(inject_volume_spike(user, ts_base))
        elif fraud_choice == "instrument_abuse":
            events.extend(inject_single_instrument_abuse(user, ts_base))
        elif fraud_choice == "failed_logins":
            events.extend(inject_failed_logins(user, ts_base))
        elif fraud_choice == "kyc_fraud":
            events.extend(inject_kyc_fraud(user, ts_base))

    # ── Graph-level fraud (cross-user) ───────────
    for _ in range(10):
        ts_base = random_timestamp(START_DATE, END_DATE)
        events.extend(inject_shared_ip_ring(fraud_users, ts_base))

    for _ in range(5):
        ts_base = random_timestamp(START_DATE, END_DATE)
        events.extend(inject_mirror_trading(fraud_users, ts_base))

    # ── Build DataFrame ──────────────────────────
    df = pd.DataFrame(events)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Fill NaN values
    df["deposit_amount"] = df["deposit_amount"].fillna(0.0)
    df["withdrawal_amount"] = df["withdrawal_amount"].fillna(0.0)
    df["trade_volume"] = df["trade_volume"].fillna(0.0)
    df["profit_loss"] = df["profit_loss"].fillna(0.0)
    df["margin_used"] = df["margin_used"].fillna(0.0)
    df["failed_login_attempts"] = df["failed_login_attempts"].fillna(0).astype(int)
    df["is_fraud"] = df["is_fraud"].fillna(False)

    fraud_count = df["is_fraud"].sum()
    print(f"[DataGen] Generated {len(df):,} events | Fraud: {fraud_count:,} ({fraud_count/len(df)*100:.1f}%)")

    return df


if __name__ == "__main__":
    df = generate_synthetic_dataset()
    df.to_csv("data/synthetic_events.csv", index=False)
    print("[DataGen] Saved to data/synthetic_events.csv")