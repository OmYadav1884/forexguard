"""
run_pipeline.py — ForexGuard Full Pipeline Runner
Orchestrates: data gen → streaming → features → models → risk → alerts.
"""

import os
import sys
import pickle
import logging
import time
import numpy as np

# Ensure root is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def check_models_exist() -> bool:
    """Check if trained models are available."""
    required = [
        "saved_models/isolation_forest.pkl",
        "saved_models/lstm_autoencoder.pt",
        "saved_models/feature_scaler.pkl",
    ]
    return all(os.path.exists(p) for p in required)


def run_pipeline(
    n_events: int = 50_000,
    streaming_rate: float = 1000.0,
    alert_threshold: str = "MEDIUM",
    retrain: bool = False,
) -> None:
    """
    Run the complete ForexGuard pipeline end-to-end.

    Args:
        n_events: Number of synthetic events to generate.
        streaming_rate: Events per second in streaming simulation.
        alert_threshold: Minimum risk level for alerting ("LOW"/"MEDIUM"/"HIGH").
        retrain: Force model retraining even if saved models exist.
    """
    print("\n" + "=" * 70)
    print("  🛡️  ForexGuard — Real-Time Forex Fraud Detection System")
    print("=" * 70 + "\n")

    # ── Step 1: Train models if needed ──────────
    if retrain or not check_models_exist():
        logger.info("Training models from scratch...")
        from models.train_models import train_all
        train_all(n_events=n_events)
    else:
        logger.info("Using existing trained models (pass retrain=True to force retrain)")

    # ── Step 2: Load artifacts ───────────────────
    logger.info("\nLoading saved models and data...")

    with open("saved_models/feature_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    from models.isolation_forest import IsolationForestModel
    if_model = IsolationForestModel()
    if_model.load("saved_models/isolation_forest.pkl")

    from models.lstm_autoencoder import LSTMAutoencoderTrainer
    from data.schema import FEATURE_NAMES, SEQUENCE_LENGTH

    lstm_trainer = LSTMAutoencoderTrainer(
        input_size=len(FEATURE_NAMES),
        hidden_size=64,
        num_layers=2,
        seq_len=SEQUENCE_LENGTH,
    )
    lstm_trainer.load("saved_models/lstm_autoencoder.pt")

    if os.path.exists("saved_models/featured_data.pkl"):
        with open("saved_models/featured_data.pkl", "rb") as f:
            featured_df = pickle.load(f)
        logger.info(f"Loaded featured data: {len(featured_df):,} events")
    else:
        logger.info("Featured data not found — regenerating...")
        from data.generator import generate_synthetic_dataset
        from features.feature_engineering import build_feature_matrix
        df = generate_synthetic_dataset(n_events)
        featured_df, _ = build_feature_matrix(df)

    # ── Step 3: Streaming simulation ─────────────
    logger.info(f"\nSimulating event stream at {streaming_rate:.0f} events/sec...")
    from streaming.producer import run_producer
    from streaming.consumer import run_consumer

    processed_batches = []

    def batch_callback(batch):
        processed_batches.append(len(batch))

    producer = run_producer(featured_df, events_per_second=streaming_rate, max_events=1000)
    consumer = run_consumer(batch_callback, batch_size=100)

    # Wait for streaming to complete
    time.sleep(3)
    producer.stop()
    consumer.stop()
    producer.join(timeout=5)
    consumer.join(timeout=5)

    total_streamed = sum(processed_batches)
    logger.info(f"Streaming complete — {total_streamed:,} events processed in {len(processed_batches)} batches")

    # ── Step 4: Score full dataset ───────────────
    logger.info("\nScoring all events...")
    from features.feature_engineering import scale_features, build_sequences
    from data.schema import FEATURE_NAMES

    # Reconstruct feature matrix from featured_df
    available_features = [f for f in FEATURE_NAMES if f in featured_df.columns]
    feature_matrix = featured_df[available_features].fillna(0.0).values

    scaled = scale_features(feature_matrix, scaler)

    if_scores = if_model.predict_score(scaled)
    logger.info(f"IF scores computed — mean: {if_scores.mean():.4f}")

    sequences, seq_indices = build_sequences(featured_df, scaled, seq_len=SEQUENCE_LENGTH)
    lstm_seq_scores = lstm_trainer.predict_score(sequences)

    # Map back to event level
    lstm_scores = np.zeros(len(featured_df))
    for i, idx in enumerate(seq_indices):
        if idx < len(lstm_scores):
            lstm_scores[idx] = max(lstm_scores[idx], lstm_seq_scores[i])

    logger.info(f"LSTM scores computed — mean: {lstm_scores.mean():.4f}")

    # ── Step 5: Risk scoring ──────────────────────
    logger.info("\nRunning risk scoring engine...")
    from risk.risk_engine import score_dataframe
    scored_df = score_dataframe(featured_df, if_scores, lstm_scores)

    # ── Step 6: Explainability ───────────────────
    logger.info("\nInitializing explainability layer...")
    from explainability.explainability import FeatureExplainer

    bg_sample = scaled[:min(500, len(scaled))]
    explainer = FeatureExplainer(
        model=if_model,
        feature_names=available_features,
        background_data=bg_sample,
    )

    # ── Step 7: Generate alerts ───────────────────
    logger.info(f"\nGenerating alerts (threshold={alert_threshold})...")
    from alerts.alert_generator import generate_alerts, print_sample_alerts

    alerts = generate_alerts(
        scored_df=scored_df,
        feature_matrix=scaled,
        feature_names=available_features,
        explainer=explainer,
        alert_threshold=alert_threshold,
        top_k_features=3,
        save_to_file=True,
    )

    # ── Step 8: Print summary ─────────────────────
    print_sample_alerts(alerts, n=5)

    # Evaluation metrics (using ground truth labels)
    if "is_fraud" in scored_df.columns:
        from sklearn.metrics import precision_score, recall_score, roc_auc_score

        y_true = scored_df["is_fraud"].astype(int).values
        y_pred = (scored_df["risk_level"].isin(["HIGH", "MEDIUM"])).astype(int).values
        y_score = scored_df["risk_score"].values

        try:
            precision = precision_score(y_true, y_pred, zero_division=0)
            recall = recall_score(y_true, y_pred, zero_division=0)
            auc = roc_auc_score(y_true, y_score)

            print("\n" + "=" * 70)
            print("MODEL EVALUATION (vs ground truth fraud labels)")
            print("=" * 70)
            print(f"  Precision : {precision:.4f}")
            print(f"  Recall    : {recall:.4f}")
            print(f"  AUC-ROC   : {auc:.4f}")
            print("=" * 70)
        except Exception as e:
            logger.warning(f"Could not compute metrics: {e}")

    print("\n✅ Pipeline complete!")
    print(f"   Alerts generated : {len(alerts):,}")
    print(f"   Alert log        : logs/alerts.jsonl")
    print("\n   To start the API:")
    print("   uvicorn api.main:app --reload --port 8000\n")


if __name__ == "__main__":
    run_pipeline(
        n_events=50_000,
        streaming_rate=1000.0,
        alert_threshold="MEDIUM",
        retrain=False,
    )