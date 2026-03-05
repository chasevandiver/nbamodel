"""
LSTM Time-Series Model (PyTorch)
Uses rolling sequences of team efficiency to predict margin.
Captures temporal momentum patterns that tabular models miss.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import joblib
import os
from loguru import logger
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler


SEQUENCE_LENGTH = 10    # Last N games as input sequence
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.3
BATCH_SIZE = 64
EPOCHS = 100
LR = 1e-3
PATIENCE = 10           # Early stopping patience


class NBASequenceDataset(Dataset):
    """Each sample: sequence of last N games for home + away team."""

    def __init__(self, sequences: np.ndarray, targets: np.ndarray):
        self.X = torch.tensor(sequences, dtype=torch.float32)
        self.y = torch.tensor(targets, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class NBALSTMNet(nn.Module):
    """
    Dual-stream LSTM:
    - Stream 1: home team game sequence
    - Stream 2: away team game sequence
    - Combined: FC layers to predict margin
    """

    def __init__(self, input_size: int, hidden_size: int = HIDDEN_SIZE,
                 num_layers: int = NUM_LAYERS, dropout: float = DROPOUT):
        super().__init__()

        self.home_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.away_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        # Attention mechanism for home stream
        self.home_attention = nn.Linear(hidden_size, 1)
        self.away_attention = nn.Linear(hidden_size, 1)

        # Combined prediction head
        combined_size = hidden_size * 4  # home + away, both mean + last
        self.fc = nn.Sequential(
            nn.Linear(combined_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 1),
        )

    def forward(self, home_seq, away_seq):
        # home_seq: (batch, seq_len, input_size)
        home_out, (home_hn, _) = self.home_lstm(home_seq)
        away_out, (away_hn, _) = self.away_lstm(away_seq)

        # Attention pooling
        home_attn = torch.softmax(self.home_attention(home_out), dim=1)
        away_attn = torch.softmax(self.away_attention(away_out), dim=1)
        home_ctx = (home_out * home_attn).sum(dim=1)
        away_ctx = (away_out * away_attn).sum(dim=1)

        # Last hidden state
        home_last = home_hn[-1]
        away_last = away_hn[-1]

        combined = torch.cat([home_ctx, home_last, away_ctx, away_last], dim=1)
        return self.fc(combined).squeeze(-1)


class LSTMModel:
    """Wrapper for training, saving, loading, and predicting with NBALSTMNet."""

    def __init__(self, model_dir: str = "models/saved", seq_len: int = SEQUENCE_LENGTH):
        self.model_dir = model_dir
        self.seq_len = seq_len
        self.model = None
        self.scaler = StandardScaler()
        self.seq_features = []
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"LSTM using device: {self.device}")

    def build_sequences(self, games_df: pd.DataFrame,
                        team_stats_df: pd.DataFrame) -> tuple:
        """
        Build (home_sequences, away_sequences, targets) arrays.
        team_stats_df: indexed by (team, game_date), contains per-game stats.
        """
        seq_cols = ["off_rtg", "def_rtg", "net_rtg", "pace",
                    "efg_pct", "tov_pct", "oreb_pct", "ft_rate", "margin"]
        self.seq_features = seq_cols

        home_seqs, away_seqs, targets = [], [], []

        for _, game in games_df.iterrows():
            gdate = pd.to_datetime(game["game_date"])
            home = game["home_team"]
            away = game["away_team"]

            home_hist = team_stats_df[
                (team_stats_df["team"] == home) &
                (pd.to_datetime(team_stats_df["game_date"]) < gdate)
            ].sort_values("game_date", ascending=False).head(self.seq_len)[seq_cols]

            away_hist = team_stats_df[
                (team_stats_df["team"] == away) &
                (pd.to_datetime(team_stats_df["game_date"]) < gdate)
            ].sort_values("game_date", ascending=False).head(self.seq_len)[seq_cols]

            if len(home_hist) < self.seq_len or len(away_hist) < self.seq_len:
                continue

            home_seqs.append(home_hist.values[::-1])  # Chronological order
            away_seqs.append(away_hist.values[::-1])
            targets.append(game.get("home_margin", 0))

        home_arr = np.array(home_seqs, dtype=np.float32)
        away_arr = np.array(away_seqs, dtype=np.float32)
        targets_arr = np.array(targets, dtype=np.float32)

        # Normalize features
        n, s, f = home_arr.shape
        combined = np.concatenate([home_arr.reshape(-1, f), away_arr.reshape(-1, f)])
        self.scaler.fit(combined)
        home_arr = self.scaler.transform(home_arr.reshape(-1, f)).reshape(n, s, f)
        away_arr = self.scaler.transform(away_arr.reshape(-1, f)).reshape(n, s, f)

        return home_arr, away_arr, targets_arr

    def fit(self, home_seqs: np.ndarray, away_seqs: np.ndarray, targets: np.ndarray):
        input_size = home_seqs.shape[2]
        self.model = NBALSTMNet(input_size=input_size).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=LR, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
        criterion = nn.HuberLoss(delta=5.0)  # Robust to outlier scores

        # Train/val split (80/20, time-ordered)
        n = len(targets)
        split = int(n * 0.8)
        train_ds = NBASequenceDataset(
            np.concatenate([home_seqs[:split], away_seqs[:split]], axis=2),
            targets[:split]
        )
        val_ds = NBASequenceDataset(
            np.concatenate([home_seqs[split:], away_seqs[split:]], axis=2),
            targets[split:]
        )
        # Note: we concatenate home+away for the Dataset but split in forward pass
        # Simplified: pass concatenated seq, model uses first half as home, second as away

        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        f = input_size

        best_val_loss = float("inf")
        patience_count = 0

        for epoch in range(EPOCHS):
            self.model.train()
            train_loss = 0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                home_part = X_batch[:, :, :f]
                away_part = X_batch[:, :, f:]
                optimizer.zero_grad()
                preds = self.model(home_part, away_part)
                loss = criterion(preds, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                train_loss += loss.item()

            self.model.eval()
            val_loss = 0
            with torch.no_grad():
                for X_batch, y_batch in val_loader:
                    X_batch, y_batch = X_batch.to(self.device), y_batch.to(self.device)
                    home_part = X_batch[:, :, :f]
                    away_part = X_batch[:, :, f:]
                    preds = self.model(home_part, away_part)
                    val_loss += criterion(preds, y_batch).item()

            scheduler.step()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_count = 0
                torch.save(self.model.state_dict(),
                           os.path.join(self.model_dir, "lstm_best.pt"))
            else:
                patience_count += 1

            if epoch % 10 == 0:
                logger.info(f"Epoch {epoch}: train={train_loss/len(train_loader):.3f}, "
                            f"val={val_loss/len(val_loader):.3f}")

            if patience_count >= PATIENCE:
                logger.info(f"Early stopping at epoch {epoch}")
                break

        # Load best weights
        self.model.load_state_dict(
            torch.load(os.path.join(self.model_dir, "lstm_best.pt"), map_location=self.device)
        )

    def predict(self, home_seqs: np.ndarray, away_seqs: np.ndarray) -> np.ndarray:
        self.model.eval()
        n, s, f = home_seqs.shape
        home_norm = self.scaler.transform(home_seqs.reshape(-1, f)).reshape(n, s, f)
        away_norm = self.scaler.transform(away_seqs.reshape(-1, f)).reshape(n, s, f)

        home_t = torch.tensor(home_norm, dtype=torch.float32).to(self.device)
        away_t = torch.tensor(away_norm, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            preds = self.model(home_t, away_t).cpu().numpy()
        return preds

    def save(self, path: str = None):
        path = path or os.path.join(self.model_dir, "lstm_model.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.model.state_dict(),
                   os.path.join(self.model_dir, "lstm_weights.pt"))
        joblib.dump({
            "scaler": self.scaler,
            "seq_features": self.seq_features,
            "seq_len": self.seq_len,
            "input_size": len(self.seq_features),
        }, path)
        logger.info(f"LSTM model saved")

    def load(self, path: str = None):
        path = path or os.path.join(self.model_dir, "lstm_model.pkl")
        meta = joblib.load(path)
        self.scaler = meta["scaler"]
        self.seq_features = meta["seq_features"]
        self.seq_len = meta["seq_len"]
        input_size = meta["input_size"]
        self.model = NBALSTMNet(input_size=input_size).to(self.device)
        weights_path = os.path.join(self.model_dir, "lstm_weights.pt")
        self.model.load_state_dict(
            torch.load(weights_path, map_location=self.device)
        )
        logger.info("LSTM model loaded")
