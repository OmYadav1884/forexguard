# 🛡️ ForexGuard — Real-Time Forex Fraud Detection System

## Overview

ForexGuard is a production-style, end-to-end anomaly detection system for forex brokerage platforms. It monitors trading events in real time and generates risk alerts for compliance teams using a dual-model ML pipeline.

The system mirrors real-world fintech fraud monitoring architectures used at companies like Stripe, Coinbase, and institutional forex brokers.

---

## Architecture

```
Synthetic Event Generator (50,000 events)
        │
        ▼
Streaming Simulator (producer.py → queue → consumer.py)
        │
        ▼
Feature Engineering Pipeline (23 high-signal features)
        │
        ▼
Anomaly Detection Models
   ├── Isolation Forest   (tabular, fast baseline)
   └── LSTM Autoencoder   (temporal, behavioral drift)
        │  Combined: 0.6 * IF + 0.4 * LSTM
        ▼
Risk Scoring Engine
   risk = 0.5×anomaly + 0.2×financial + 0.2×login + 0.1×graph
        │
        ▼
Explainability Layer (SHAP / deviation analysis)
        │
        ▼
Alert Generator → logs/alerts.jsonl
        │
        ▼
FastAPI Endpoint  POST /score
```

---

## Project Structure

```
forexguard/
├── data/
│   ├── generator.py          # Synthetic event generator (50k events, 8 fraud patterns)
│   └── schema.py             # Event schema, feature names, risk thresholds
│
├── streaming/
│   ├── producer.py           # Pushes events to queue at configurable rate
│   ├── consumer.py           # Pulls events in batches, routes to processing
│   └── queue_manager.py      # Thread-safe shared queue
│
├── features/
│   └── feature_engineering.py  # 8-stage pipeline → 23 features
│
├── models/
│   ├── isolation_forest.py   # sklearn IsolationForest wrapper
│   ├── lstm_autoencoder.py   # PyTorch LSTM Autoencoder (encoder-decoder)
│   └── train_models.py       # End-to-end training orchestrator
│
├── risk/
│   └── risk_engine.py        # Weighted risk scoring + risk level classification
│
├── alerts/
│   └── alert_generator.py    # Structured JSON alert builder
│
├── explainability/
│   └── explainability.py     # SHAP + fallback feature importance
│
├── api/
│   └── main.py               # FastAPI service (POST /score, POST /score/batch)
│
├── run_pipeline.py           # Full pipeline runner
├── requirements.txt
└── README.md
```

---

## Features Engineered (23 total)

| Category | Features |
|---|---|
| Rolling Stats | deposit_zscore, withdrawal_zscore, trade_volume_zscore, pnl_volatility_7d |
| Session Behavior | session_duration_zscore, rapid_navigation_score, click_rate |
| Temporal | time_since_last_login, time_since_last_trade, night_login_flag |
| Device/IP Risk | ip_switch_rate, unique_device_count, geo_jump_score |
| Graph-Based | shared_ip_users, device_reuse_score, trade_sync_score |
| Trading Behavior | instrument_entropy, margin_usage_ratio, pnl_burst_score |
| Login/KYC | failed_login_attempts, kyc_status_change_flag |
| Financial Flags | large_withdrawal_flag, deposit_withdraw_no_trade_flag |

---

## Fraud Patterns Injected in Synthetic Data

| Pattern | Description |
|---|---|
| Rapid IP Switching | 3-7 different IPs within minutes |
| Night Login + New Device | Login at 2-4AM from unknown device/geo |
| Deposit → Withdrawal (No Trade) | Money laundering simulation |
| 10× Volume Spike | Sudden abnormal trade size |
| Single Instrument Abuse | Trading only one instrument repeatedly |
| Credential Stuffing | 5-15 repeated failed login attempts |
| KYC Manipulation | KYC update followed by immediate large withdrawal |
| Shared IP Fraud Ring | 5-15 accounts using same IP hub |
| Mirror Trading | Synchronized trades across multiple accounts |

---

## Setup

```bash
# 1. Create virtual environment
python -m venv forex_env

# 2. Activate
source forex_env/bin/activate        # Mac/Linux
forex_env\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running the System

### Step 1: Train models

```bash
cd forexguard
python models/train_models.py
```

This will:
- Generate 50,000 synthetic events
- Run the full feature engineering pipeline
- Train Isolation Forest + LSTM Autoencoder
- Save all models to `saved_models/`

Expected time: 3-8 minutes depending on hardware.

### Step 2: Run full pipeline

```bash
python run_pipeline.py
```

This will:
- Load saved models
- Simulate streaming
- Score all events
- Generate and print sample alerts
- Save alerts to `logs/alerts.jsonl`

### Step 3: Start API server

```bash
uvicorn api.main:app --reload --port 8000
```

---

## API Reference

### `POST /score`

Score a single event.

**Request body:**
```json
{
  "user_id": 42,
  "event_type": "withdrawal",
  "ip_address": "185.220.101.45",
  "device_id": "DEV-NEW-DEVICE",
  "geo_location": "Moscow, Russia",
  "withdrawal_amount": 50000.0,
  "failed_login_attempts": 0
}
```

**Response:**
```json
{
  "user_id": 42,
  "event_type": "withdrawal",
  "risk_score": 0.8742,
  "risk_level": "HIGH",
  "anomaly_score": 0.7821,
  "if_score": 0.8100,
  "lstm_score": 0.7400,
  "top_features": ["withdrawal_zscore", "geo_jump_score", "ip_switch_rate"],
  "feature_importances": {
    "withdrawal_zscore": 0.9100,
    "geo_jump_score": 0.8300,
    "ip_switch_rate": 0.7200
  },
  "explanation": "Critical risk detected on withdrawal event — unusually high withdrawal amount; impossible geo-location jump; rapid IP address switching.",
  "component_scores": {
    "anomaly_score": 0.7821,
    "financial_risk": 0.9100,
    "login_risk": 0.3200,
    "graph_risk": 0.1500
  }
}
```

### `POST /score/batch`

Score up to 100 events at once.

### `GET /health`

Check API and model status.

### `GET /docs`

Interactive Swagger UI documentation.

---

## Risk Score Formula

```
risk_score = 0.5 × anomaly_score
           + 0.2 × financial_risk
           + 0.2 × login_risk
           + 0.1 × graph_risk
```

**Risk Levels:**
- `LOW`:    0.0 – 0.4
- `MEDIUM`: 0.4 – 0.7  
- `HIGH`:   0.7 – 1.0

---

## Sample Alert Output

```json
{
  "alert_id": "ALT-1704067200123",
  "user_id": 18273,
  "account_id": "ACC-18273",
  "event_type": "withdrawal",
  "risk_score": 0.91,
  "risk_level": "HIGH",
  "top_features": ["withdrawal_zscore", "ip_switch_rate", "device_reuse_score"],
  "explanation": "Critical risk detected on withdrawal event — unusually high withdrawal amount; rapid IP address switching; device shared across many accounts.",
  "component_scores": {
    "anomaly_score": 0.87,
    "financial_risk": 0.95,
    "login_risk": 0.62,
    "graph_risk": 0.71
  }
}
```

---

## Models

### Isolation Forest
- **Library**: scikit-learn
- **Input**: Scaled (MinMax) 23-feature tabular vector
- **Output**: Anomaly score in [0, 1]
- **Contamination**: 8% (matches synthetic fraud rate)
- **Trees**: 200

### LSTM Autoencoder
- **Library**: PyTorch
- **Architecture**: LSTM Encoder → Latent State → LSTM Decoder
- **Input**: (20 events, 23 features) per user sequence
- **Output**: Reconstruction error → anomaly score
- **Hidden size**: 64
- **Layers**: 2
- **Training**: 20 epochs, Adam optimizer, MSE loss

---

## Assumptions

- Synthetic data approximates real-world trading behavior via stochastic generation
- User sessions are modeled using per-user behavioral profiles
- IP and device reuse patterns simulate organized fraud rings
- Ground truth labels are injected at generation time (for evaluation only)

---

## Limitations

- Synthetic data may not capture all real-world edge cases
- Graph features use lightweight approximations (no full GNN)
- LSTM sequence window is fixed at 20 events
- No Kafka integration (uses Python threading queues)

---

## Future Improvements

- [ ] Kafka / Flink streaming integration
- [ ] Graph Neural Networks for fraud ring detection
- [ ] Real-time compliance dashboard (Grafana / Streamlit)
- [ ] Online learning for model drift adaptation
- [ ] Entity resolution across accounts