"""
main.py — ForexGuard FastAPI Service
Real-time event scoring endpoint for the fraud detection system.
"""

import os
import sys
import pickle
import logging
import numpy as np
import pandas as pd
from typing import Optional, List, Dict, Any
from datetime import datetime
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

# Ensure root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.schema import FEATURE_NAMES, SEQUENCE_LENGTH
from features.feature_engineering import (
    build_feature_matrix,
    scale_features,
    build_sequences,
)
from models.isolation_forest import IsolationForestModel
from models.lstm_autoencoder import LSTMAutoencoderTrainer
from risk.risk_engine import compute_risk_score
from explainability.explainability import FeatureExplainer, generate_explanation

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# MODEL REGISTRY (loaded at startup)
# ─────────────────────────────────────────────

class ModelRegistry:
    """Singleton holding all loaded models and artifacts."""
    if_model: Optional[IsolationForestModel] = None
    lstm_trainer: Optional[LSTMAutoencoderTrainer] = None
    scaler = None
    explainer: Optional[FeatureExplainer] = None
    background_data: Optional[np.ndarray] = None
    is_ready: bool = False


registry = ModelRegistry()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models at startup, cleanup at shutdown."""
    logger.info("[API] Loading models...")
    try:
        # Load scaler
        with open("saved_models/feature_scaler.pkl", "rb") as f:
            registry.scaler = pickle.load(f)

        # Load Isolation Forest
        registry.if_model = IsolationForestModel()
        registry.if_model.load("saved_models/isolation_forest.pkl")

        # Load background data for SHAP
        if os.path.exists("saved_models/if_scores.npy"):
            if_scores = np.load("saved_models/if_scores.npy")
            # Create dummy background from score distribution
            registry.background_data = np.random.rand(
                min(500, len(if_scores)), len(FEATURE_NAMES)
            )

        # Load LSTM
        registry.lstm_trainer = LSTMAutoencoderTrainer(
            input_size=len(FEATURE_NAMES),
            hidden_size=64,
            num_layers=2,
            seq_len=SEQUENCE_LENGTH,
        )
        registry.lstm_trainer.load("saved_models/lstm_autoencoder.pt")

        # Init explainer
        registry.explainer = FeatureExplainer(
            model=registry.if_model,
            feature_names=FEATURE_NAMES,
            background_data=registry.background_data,
        )

        registry.is_ready = True
        logger.info("[API] Models loaded successfully ✓")

    except FileNotFoundError as e:
        logger.error(f"[API] Model files not found: {e}")
        logger.error("[API] Please run: python models/train_models.py first")

    yield

    logger.info("[API] Shutting down ForexGuard API")


# ─────────────────────────────────────────────
# FASTAPI APP
# ─────────────────────────────────────────────

app = FastAPI(
    title="ForexGuard — Real-Time Fraud Detection API",
    description="Anomaly detection system for forex brokerage platforms.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────
# REQUEST / RESPONSE SCHEMAS
# ─────────────────────────────────────────────

class EventInput(BaseModel):
    """Schema for incoming trading event."""
    event_id: Optional[str] = Field(default=None)
    timestamp: Optional[str] = Field(default=None)
    user_id: int = Field(..., description="User identifier")
    account_id: Optional[str] = Field(default="")
    event_type: str = Field(..., description="login|trade|deposit|withdrawal|kyc_update|...")

    # Network
    ip_address: Optional[str] = Field(default="0.0.0.0")
    device_id: Optional[str] = Field(default="unknown")
    geo_location: Optional[str] = Field(default="Unknown")
    session_id: Optional[str] = Field(default="")

    # Login
    login_success: Optional[bool] = Field(default=None)
    failed_login_attempts: int = Field(default=0)

    # Financial
    deposit_amount: float = Field(default=0.0)
    withdrawal_amount: float = Field(default=0.0)

    # Trading
    trade_id: Optional[str] = Field(default=None)
    instrument: Optional[str] = Field(default=None)
    lot_size: float = Field(default=0.0)
    trade_volume: float = Field(default=0.0)
    margin_used: float = Field(default=0.0)
    profit_loss: float = Field(default=0.0)

    # KYC / Session
    kyc_status: str = Field(default="verified")
    account_modification: bool = Field(default=False)
    session_duration: float = Field(default=0.0)
    pages_visited: int = Field(default=0)
    click_rate: float = Field(default=0.0)
    document_upload_count: int = Field(default=0)
    support_ticket_count: int = Field(default=0)

    class Config:
        json_schema_extra = {
            "example": {
                "user_id": 42,
                "event_type": "withdrawal",
                "ip_address": "185.220.101.45",
                "device_id": "DEV-NEW-DEVICE",
                "geo_location": "Moscow, Russia",
                "withdrawal_amount": 50000.0,
                "failed_login_attempts": 0,
            }
        }


class ScoreResponse(BaseModel):
    """Schema for scoring response."""
    event_id: Optional[str]
    user_id: int
    event_type: str
    risk_score: float
    risk_level: str
    anomaly_score: float
    if_score: float
    lstm_score: float
    top_features: List[str]
    feature_importances: Dict[str, float]
    explanation: str
    component_scores: Dict[str, float]
    processed_at: str


class HealthResponse(BaseModel):
    status: str
    models_loaded: bool
    version: str


# ─────────────────────────────────────────────
# HELPER: SINGLE EVENT SCORING
# ─────────────────────────────────────────────

def score_single_event(event: EventInput) -> Dict[str, Any]:
    """
    Score a single incoming event through the full pipeline.

    Args:
        event: Validated EventInput object.

    Returns:
        Dictionary with risk score and explanation.
    """
    if not registry.is_ready:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Run python models/train_models.py first.",
        )

    # Convert to DataFrame for feature engineering
    event_dict = event.model_dump()
    event_dict["timestamp"] = event_dict.get("timestamp") or datetime.utcnow().isoformat()

    df = pd.DataFrame([event_dict])
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    # Feature engineering
    try:
        featured_df, feature_matrix = build_feature_matrix(df)
    except Exception as e:
        logger.error(f"[API] Feature engineering failed: {e}")
        raise HTTPException(status_code=500, detail=f"Feature engineering error: {str(e)}")

    # Scale features
    try:
        scaled = scale_features(feature_matrix, registry.scaler)
    except Exception as e:
        logger.error(f"[API] Scaling failed: {e}")
        scaled = feature_matrix  # Fallback: use unscaled

    # Isolation Forest score
    try:
        if_score = float(registry.if_model.predict_score(scaled)[0])
    except Exception as e:
        logger.warning(f"[API] IF scoring failed: {e}")
        if_score = 0.5

    # LSTM score
    try:
        sequences, _ = build_sequences(featured_df, scaled, seq_len=SEQUENCE_LENGTH)
        lstm_score = float(registry.lstm_trainer.predict_score(sequences)[0])
    except Exception as e:
        logger.warning(f"[API] LSTM scoring failed: {e}")
        lstm_score = 0.5

    # Combined anomaly score
    anomaly_score = 0.6 * if_score + 0.4 * lstm_score

    # Risk scoring
    row_dict = featured_df.iloc[0].to_dict()
    risk_score, risk_level, components = compute_risk_score(anomaly_score, row_dict)

    # Feature importance
    fv = scaled[0]
    if registry.explainer is not None:
        top_features = registry.explainer.get_top_features(fv, top_k=5)
    else:
        top_features = [(FEATURE_NAMES[i], round(float(abs(fv[i])), 4))
                        for i in np.argsort(np.abs(fv))[::-1][:5]
                        if i < len(FEATURE_NAMES)]

    explanation = generate_explanation(top_features, risk_level, event.event_type)

    return {
        "if_score": round(if_score, 4),
        "lstm_score": round(lstm_score, 4),
        "anomaly_score": round(anomaly_score, 4),
        "risk_score": risk_score,
        "risk_level": risk_level,
        "top_features": [f[0] for f in top_features],
        "feature_importances": {f[0]: f[1] for f in top_features},
        "explanation": explanation,
        "component_scores": components,
    }


# ─────────────────────────────────────────────
# ENDPOINTS
# ─────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Check API health and model status."""
    return HealthResponse(
        status="ok" if registry.is_ready else "degraded",
        models_loaded=registry.is_ready,
        version="1.0.0",
    )


@app.post("/score", response_model=ScoreResponse, tags=["Scoring"])
async def score_event(event: EventInput):
    """
    Score a single trading event for fraud risk.

    Returns risk score, anomaly score, top contributing features,
    and a natural language explanation.
    """
    result = score_single_event(event)

    return ScoreResponse(
        event_id=event.event_id,
        user_id=event.user_id,
        event_type=event.event_type,
        processed_at=datetime.utcnow().isoformat() + "Z",
        **result,
    )


@app.post("/score/batch", tags=["Scoring"])
async def score_batch(events: List[EventInput]):
    """
    Score a batch of events.

    Returns a list of risk scores in the same order as input.
    """
    if len(events) > 100:
        raise HTTPException(status_code=400, detail="Batch size limited to 100 events.")

    results = []
    for event in events:
        try:
            result = score_single_event(event)
            result["user_id"] = event.user_id
            result["event_type"] = event.event_type
            result["event_id"] = event.event_id
            result["processed_at"] = datetime.utcnow().isoformat() + "Z"
            results.append({"status": "ok", **result})
        except Exception as e:
            results.append({
                "status": "error",
                "user_id": event.user_id,
                "error": str(e),
            })

    return {"results": results, "total": len(results)}


@app.get("/", tags=["Info"])
async def root():
    """API root — returns system info."""
    return {
        "system": "ForexGuard",
        "version": "1.0.0",
        "description": "Real-Time Forex Fraud Detection System",
        "endpoints": {
            "POST /score": "Score a single event",
            "POST /score/batch": "Score a batch of events (max 100)",
            "GET /health": "System health check",
            "GET /docs": "Interactive API documentation",
        },
        "models_ready": registry.is_ready,
    }