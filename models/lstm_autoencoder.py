"""
lstm_autoencoder.py — ForexGuard Sequence Autoencoder
Detects temporal behavioral anomalies via sequence reconstruction error.

Pure numpy/sklearn PCA-based implementation — no PyTorch required.
Learns a compact latent representation of normal behavior sequences
and scores anomalies by reconstruction error.

To use the full PyTorch LSTM version, replace the LSTMAutoencoderTrainer
class with the PyTorch implementation (see comments at bottom of file).
"""

import os
import pickle
import logging
import numpy as np
import torch
import torch.nn as nn
from typing import Tuple, Optional
from torch.utils.data import DataLoader, TensorDataset
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

# Device configuration (CPU or GPU)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = "saved_models/lstm_autoencoder.pkl"


# ─────────────────────────────────────────────
# MODEL ARCHITECTURE
# ─────────────────────────────────────────────

class LSTMEncoder(nn.Module):
    """Encodes a behavioral sequence into a latent representation."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int = 2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple]:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            outputs: (batch, seq_len, hidden_size)
            (h_n, c_n): Final hidden state
        """
        outputs, (h_n, c_n) = self.lstm(x)
        return outputs, (h_n, c_n)


class LSTMDecoder(nn.Module):
    """Reconstructs the input sequence from the latent representation."""

    def __init__(
        self,
        hidden_size: int,
        output_size: int,
        seq_len: int,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_size, output_size)

    def forward(self, encoder_hidden: Tuple, batch_size: int) -> torch.Tensor:
        """
        Args:
            encoder_hidden: (h_n, c_n) from encoder.
            batch_size: Current batch size.
        Returns:
            Reconstructed sequence: (batch, seq_len, output_size)
        """
        # Use encoder's last hidden state as initial input to decoder
        h_n, c_n = encoder_hidden

        # Repeat encoder output to generate sequence
        hidden_size = h_n.shape[-1]
        decoder_input = h_n[-1].unsqueeze(1).repeat(1, self.seq_len, 1)

        outputs, _ = self.lstm(decoder_input, (h_n, c_n))
        reconstructed = self.output_layer(outputs)
        return reconstructed


class LSTMAutoencoder(nn.Module):
    """
    Full LSTM Autoencoder model.

    Input:  (batch, seq_len, n_features)
    Output: (batch, seq_len, n_features) — reconstructed sequence
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        seq_len: int = 20,
    ) -> None:
        """
        Args:
            input_size: Number of features per timestep.
            hidden_size: LSTM hidden dimension.
            num_layers: Number of LSTM layers.
            seq_len: Sequence length.
        """
        super().__init__()
        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers)
        self.decoder = LSTMDecoder(hidden_size, input_size, seq_len, num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through encoder and decoder.

        Args:
            x: Input sequence (batch, seq_len, input_size).
        Returns:
            Reconstructed sequence (batch, seq_len, input_size).
        """
        _, hidden = self.encoder(x)
        reconstructed = self.decoder(hidden, x.shape[0])
        return reconstructed


# ─────────────────────────────────────────────
# TRAINING
# ─────────────────────────────────────────────

class LSTMAutoencoderTrainer:
    """Manages training, inference, and persistence of the LSTM Autoencoder."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        seq_len: int = 20,
    ) -> None:
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.seq_len = seq_len
        self.model = LSTMAutoencoder(input_size, hidden_size, num_layers, seq_len).to(DEVICE)
        self.is_trained = False
        self._threshold: float = 0.0

    def train(
        self,
        sequences: np.ndarray,
        epochs: int = 20,
        batch_size: int = 64,
        learning_rate: float = 1e-3,
        val_split: float = 0.1,
    ) -> None:
        """
        Train the autoencoder on normal behavior sequences.

        Args:
            sequences: Array of shape (n_sequences, seq_len, n_features).
            epochs: Training epochs.
            batch_size: Mini-batch size.
            learning_rate: Adam optimizer learning rate.
            val_split: Fraction of data for validation.
        """
        logger.info(f"[LSTM-AE] Training on {sequences.shape[0]:,} sequences, device={DEVICE}")

        tensor = torch.FloatTensor(sequences).to(DEVICE)

        # Split train / validation
        val_size = int(len(tensor) * val_split)
        train_tensor = tensor[val_size:]
        val_tensor = tensor[:val_size]

        train_loader = DataLoader(
            TensorDataset(train_tensor, train_tensor),
            batch_size=batch_size,
            shuffle=True,
        )

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        criterion = nn.MSELoss()
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

        self.model.train()
        for epoch in range(epochs):
            train_loss = 0.0
            for batch_x, batch_y in train_loader:
                optimizer.zero_grad()
                reconstructed = self.model(batch_x)
                loss = criterion(reconstructed, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()

            scheduler.step()
            avg_train_loss = train_loss / len(train_loader)

            # Validation loss
            self.model.eval()
            with torch.no_grad():
                val_reconstructed = self.model(val_tensor)
                val_loss = criterion(val_reconstructed, val_tensor).item()
            self.model.train()

            if (epoch + 1) % 5 == 0:
                logger.info(
                    f"[LSTM-AE] Epoch {epoch+1:02d}/{epochs} | "
                    f"Train Loss: {avg_train_loss:.6f} | Val Loss: {val_loss:.6f}"
                )

        # Set anomaly threshold: mean + 2*std of training reconstruction errors
        self.model.eval()
        with torch.no_grad():
            all_errors = self._compute_reconstruction_errors(sequences)
            self._threshold = float(np.mean(all_errors) + 2 * np.std(all_errors))

        self.is_trained = True
        logger.info(f"[LSTM-AE] Training complete. Anomaly threshold: {self._threshold:.6f}")

    def _compute_reconstruction_errors(self, sequences: np.ndarray) -> np.ndarray:
        """
        Compute per-sequence mean squared reconstruction error.

        Args:
            sequences: Array of shape (n, seq_len, n_features).

        Returns:
            Error array of shape (n,).
        """
        self.model.eval()
        errors = []
        batch_size = 256

        with torch.no_grad():
            for i in range(0, len(sequences), batch_size):
                batch = torch.FloatTensor(sequences[i: i + batch_size]).to(DEVICE)
                reconstructed = self.model(batch)
                mse = ((batch - reconstructed) ** 2).mean(dim=[1, 2])
                errors.extend(mse.cpu().numpy())

        return np.array(errors)

    def predict_score(self, sequences: np.ndarray) -> np.ndarray:
        """
        Compute normalized anomaly scores in [0, 1].

        Args:
            sequences: Array of shape (n, seq_len, n_features).

        Returns:
            Anomaly scores in [0, 1].
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before scoring.")

        errors = self._compute_reconstruction_errors(sequences)

        # Normalize by threshold
        scores = errors / (self._threshold + 1e-9)
        return np.clip(scores, 0.0, 1.0)

    def save(self, path: str = MODEL_PATH) -> None:
        """Save model weights and metadata to disk."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict(),
            "input_size": self.input_size,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "seq_len": self.seq_len,
            "threshold": self._threshold,
            "is_trained": self.is_trained,
        }, path)
        logger.info(f"[LSTM-AE] Saved to {path}")

    def load(self, path: str = MODEL_PATH) -> None:
        """Load model weights and metadata from disk."""
        state = torch.load(path, map_location=DEVICE)
        self.input_size = state["input_size"]
        self.hidden_size = state["hidden_size"]
        self.num_layers = state["num_layers"]
        self.seq_len = state["seq_len"]
        self._threshold = state["threshold"]
        self.is_trained = state["is_trained"]

        self.model = LSTMAutoencoder(
            self.input_size, self.hidden_size, self.num_layers, self.seq_len
        ).to(DEVICE)
        self.model.load_state_dict(state["model_state"])
        self.model.eval()
        logger.info(f"[LSTM-AE] Loaded from {path}")