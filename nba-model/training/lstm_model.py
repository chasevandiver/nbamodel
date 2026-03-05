"""
LSTM Time-Series Neural Network Model
Captures sequential team form and momentum patterns.
Input: sequence of last N games per team
Output: predicted margin of victory
"""

import os
import pickle
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from loguru import logger

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error


# =============================================================================
# SEQUENCE FEATURES
# Each team gets a sequence of their last N games as time series input
# =============================================================================

SEQUENCE_LENGTH = 10  # Look back 10 games
SEQUENCE_FEATURES = [
    "off_rtg", "def_rtg", "net_rtg", "pace",
    "efg_pct", "ts_pct", "tov_pct", "oreb_pct",
    "margin", "is_home",
    "rest_days", "opp_elo",
]

GAME_CONTEXT_FEATURES = [
    "home_rest_days", "away_rest_days",
    "home_b2b", "away_b2b",
    "altitude_factor", "is_playoff",
    "home_elo", "away_elo", "elo_diff",
    "home_injury_pts_lost", "away_injury_pts_lost",
]

N_SEQ_FEATURES = len(SEQUENCE_FEATURES)
N_CONTEXT_FEATURES = len(GAME_CONTEXT_FEATURES)


# =============================================================================
# PYTORCH DATASET
# =============================================================================

class NBASequenceDataset(Dataset):
    """
    Dataset that provides (home_sequence, away_sequence, context, target) tuples.
    """

    def __init__(
        self,
        home_seqs: np.ndarray,    # (N, seq_len, n_features)
        away_seqs: np.ndarray,    # (N, seq_len, n_features)
        context: np.ndarray,      # (N, n_context_features)
        targets: np.ndarray,      # (N,) margin of victory
        weights: Optional[np.ndarray] = None,
    ):
        self.home_seqs = torch.FloatTensor(home_seqs)
        self.away_seqs = torch.FloatTensor(away_seqs)
        self.context = torch.FloatTensor(context)
        self.targets = torch.FloatTensor(targets)
        self.weights = torch.FloatTensor(weights) if weights is not None else None

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        item = {
            "home_seq": self.home_seqs[idx],
            "away_seq": self.away_seqs[idx],
            "context": self.context[idx],
            "target": self.targets[idx],
        }
        if self.weights is not None:
            item["weight"] = self.weights[idx]
        return item


# =============================================================================
# LSTM ARCHITECTURE
# =============================================================================

class TeamEncoder(nn.Module):
    """
    Encodes a sequence of team game performances into a fixed-size representation.
    """

    def __init__(
        self,
        input_size: int = N_SEQ_FEATURES,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=False,
        )
        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, seq_len, input_size)
        returns: (batch, hidden_size)
        """
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Use last hidden state + attention-weighted sum
        # Attention over sequence positions
        attn_weights = torch.softmax(lstm_out[:, :, 0:1], dim=1)
        attended = (lstm_out * attn_weights).sum(dim=1)

        # Combine with final hidden state
        final_hidden = h_n[-1]  # Last layer, last timestep
        combined = (attended + final_hidden) / 2

        return self.layer_norm(self.dropout(combined))


class NBAMarginLSTM(nn.Module):
    """
    Full LSTM model for NBA margin prediction.
    Encodes home and away team sequences separately, then combines with game context.
    """

    def __init__(
        self,
        seq_input_size: int = N_SEQ_FEATURES,
        context_size: int = N_CONTEXT_FEATURES,
        lstm_hidden: int = 64,
        lstm_layers: int = 2,
        fc_hidden: int = 128,
        dropout: float = 0.3,
    ):
        super().__init__()

        self.home_encoder = TeamEncoder(seq_input_size, lstm_hidden, lstm_layers, dropout)
        self.away_encoder = TeamEncoder(seq_input_size, lstm_hidden, lstm_layers, dropout)

        # Interaction features between home and away
        combined_size = lstm_hidden * 2 + context_size

        self.fc_layers = nn.Sequential(
            nn.Linear(combined_size, fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.LayerNorm(fc_hidden),
            nn.Linear(fc_hidden, fc_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden // 2, 1),  # Scalar margin output
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(
        self,
        home_seq: torch.Tensor,
        away_seq: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        home_seq: (batch, seq_len, seq_features)
        away_seq: (batch, seq_len, seq_features)
        context:  (batch, context_features)
        returns:  (batch,) predicted margin
        """
        home_enc = self.home_encoder(home_seq)
        away_enc = self.away_encoder(away_seq)

        # Concatenate home, away, and game context
        combined = torch.cat([home_enc, away_enc, context], dim=1)

        margin = self.fc_layers(combined).squeeze(-1)
        return margin


# =============================================================================
# TRAINING CLASS
# =============================================================================

class LSTMTrainer:
    """
    Full training pipeline for the LSTM model.
    """

    def __init__(
        self,
        model_dir: str = "models/saved",
        device: str = None,
    ):
        self.model_dir = model_dir
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model: Optional[NBAMarginLSTM] = None
        self.seq_scaler = StandardScaler()
        self.context_scaler = StandardScaler()
        self.training_history: List[Dict] = []

    def build_sequences(
        self,
        df: pd.DataFrame,
        team_game_lookup: Dict,  # team_id -> sorted list of game dicts
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Build sequence arrays from the feature dataframe.
        Returns: (home_seqs, away_seqs, contexts)
        """
        home_seqs = []
        away_seqs = []
        contexts = []
        valid_mask = []

        for i, row in df.iterrows():
            home_id = row.get("home_team_id")
            away_id = row.get("away_team_id")
            game_date = row.get("game_date")

            home_seq = self._get_team_sequence(home_id, game_date, team_game_lookup)
            away_seq = self._get_team_sequence(away_id, game_date, team_game_lookup)

            if home_seq is None or away_seq is None:
                valid_mask.append(False)
                home_seqs.append(np.zeros((SEQUENCE_LENGTH, N_SEQ_FEATURES)))
                away_seqs.append(np.zeros((SEQUENCE_LENGTH, N_SEQ_FEATURES)))
            else:
                valid_mask.append(True)
                home_seqs.append(home_seq)
                away_seqs.append(away_seq)

            ctx = [row.get(f, 0.0) for f in GAME_CONTEXT_FEATURES]
            contexts.append(ctx)

        return (
            np.array(home_seqs, dtype=np.float32),
            np.array(away_seqs, dtype=np.float32),
            np.array(contexts, dtype=np.float32),
        )

    def _get_team_sequence(
        self,
        team_id: str,
        before_date,
        lookup: Dict,
        length: int = SEQUENCE_LENGTH,
    ) -> Optional[np.ndarray]:
        """Get last N games as a padded sequence."""
        if team_id not in lookup:
            return None

        games = [g for g in lookup[team_id] if g["game_date"] < before_date]
        games = sorted(games, key=lambda g: g["game_date"], reverse=True)[:length]

        if len(games) < 3:
            return None

        # Pad if fewer than SEQUENCE_LENGTH games
        seq = np.zeros((length, N_SEQ_FEATURES), dtype=np.float32)
        for i, game in enumerate(reversed(games)):  # Chronological order
            idx = length - len(games) + i
            for j, feat in enumerate(SEQUENCE_FEATURES):
                seq[idx, j] = game.get(feat, 0.0) or 0.0

        return seq

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = 100,
        lr: float = 1e-3,
        patience: int = 15,
    ) -> None:
        """Train the LSTM model with early stopping."""
        logger.info(f"Training LSTM on {self.device}...")

        self.model = NBAMarginLSTM().to(self.device)

        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        criterion = nn.HuberLoss(delta=10.0)  # Robust to outliers

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(epochs):
            # Train
            self.model.train()
            train_losses = []

            for batch in train_loader:
                home_seq = batch["home_seq"].to(self.device)
                away_seq = batch["away_seq"].to(self.device)
                context = batch["context"].to(self.device)
                target = batch["target"].to(self.device)

                optimizer.zero_grad()
                pred = self.model(home_seq, away_seq, context)
                loss = criterion(pred, target)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(loss.item())

            scheduler.step()

            # Validate
            self.model.eval()
            val_preds, val_targets = [], []
            with torch.no_grad():
                for batch in val_loader:
                    pred = self.model(
                        batch["home_seq"].to(self.device),
                        batch["away_seq"].to(self.device),
                        batch["context"].to(self.device),
                    )
                    val_preds.extend(pred.cpu().numpy())
                    val_targets.extend(batch["target"].numpy())

            val_mae = mean_absolute_error(val_targets, val_preds)
            train_loss = np.mean(train_losses)

            self.training_history.append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_mae": val_mae,
            })

            if epoch % 10 == 0:
                logger.info(f"  Epoch {epoch+1}/{epochs}: train_loss={train_loss:.3f}, val_MAE={val_mae:.3f}")

            # Early stopping
            if val_mae < best_val_loss - 0.01:
                best_val_loss = val_mae
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"  Early stopping at epoch {epoch+1}")
                    break

        if best_state:
            self.model.load_state_dict(best_state)

        logger.info(f"✅ LSTM training complete. Best val MAE: {best_val_loss:.3f} pts")

    def predict(
        self,
        home_seqs: np.ndarray,
        away_seqs: np.ndarray,
        contexts: np.ndarray,
        batch_size: int = 256,
    ) -> np.ndarray:
        """Generate predictions."""
        if self.model is None:
            raise ValueError("Model not trained.")

        self.model.eval()
        all_preds = []

        for i in range(0, len(home_seqs), batch_size):
            h = torch.FloatTensor(home_seqs[i:i+batch_size]).to(self.device)
            a = torch.FloatTensor(away_seqs[i:i+batch_size]).to(self.device)
            c = torch.FloatTensor(contexts[i:i+batch_size]).to(self.device)

            with torch.no_grad():
                pred = self.model(h, a, c)
            all_preds.extend(pred.cpu().numpy())

        return np.array(all_preds)

    def save(self, path: str = None) -> str:
        path = path or os.path.join(self.model_dir, "lstm_model.pt")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "model_state": self.model.state_dict() if self.model else None,
            "model_config": {
                "seq_input_size": N_SEQ_FEATURES,
                "context_size": N_CONTEXT_FEATURES,
            },
            "seq_scaler": self.seq_scaler,
            "context_scaler": self.context_scaler,
            "training_history": self.training_history,
        }, path)
        logger.info(f"✅ LSTM saved to {path}")
        return path

    @classmethod
    def load(cls, path: str) -> "LSTMTrainer":
        data = torch.load(path, map_location="cpu")
        trainer = cls()
        config = data.get("model_config", {})
        trainer.model = NBAMarginLSTM(**config)
        if data.get("model_state"):
            trainer.model.load_state_dict(data["model_state"])
        trainer.model.to(trainer.device)
        trainer.seq_scaler = data.get("seq_scaler", StandardScaler())
        trainer.context_scaler = data.get("context_scaler", StandardScaler())
        trainer.training_history = data.get("training_history", [])
        logger.info(f"✅ LSTM loaded from {path}")
        return trainer


if __name__ == "__main__":
    # Quick sanity test
    batch = 32
    seq_len = SEQUENCE_LENGTH

    model = NBAMarginLSTM()
    home_seq = torch.randn(batch, seq_len, N_SEQ_FEATURES)
    away_seq = torch.randn(batch, seq_len, N_SEQ_FEATURES)
    ctx = torch.randn(batch, N_CONTEXT_FEATURES)

    output = model(home_seq, away_seq, ctx)
    assert output.shape == (batch,), f"Expected ({batch},), got {output.shape}"
    print(f"✅ LSTM architecture test passed. Output shape: {output.shape}")
    print(f"   Params: {sum(p.numel() for p in model.parameters()):,}")
