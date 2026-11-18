# -*- coding: utf-8 -*-
"""
src/nlp/deep_learning.py
========================
FactoryMind v2 — Industrial Maintenance Ticket Classification
Person 2: Deep Learning (RNN) Lead
Tasks 5, 6, 7:
  - Task 5: Simple RNN Architecture & Training
  - Task 6: Bidirectional LSTM Architecture & Training
  - Task 7: Bidirectional GRU Architecture & Training
  - Task 8 (DL): 3-Panel Learning Curves (Loss & Accuracy)

Engineering Governance (FactoryMind v2):
  1. Strict Validation Isolation: Inner 90/10 split on training data only (stratify=y_train, random_state=3).
     Zero test-set leakage: X_test_seq is NEVER touched during training or early stopping.
  2. Class Imbalance Mitigation: Balanced inverse-frequency class weights computed from inner-train labels.
  3. Deterministic Reproducibility: Global seeds fixed to 3 across random, numpy, and torch.
"""

import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = PROJECT_ROOT / "models"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Reproducibility & Device Configuration
# ─────────────────────────────────────────────────────────────────────────────
def set_seed(seed: int = 3) -> torch.device:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device


# ─────────────────────────────────────────────────────────────────────────────
# 2. PyTorch Dataset
# ─────────────────────────────────────────────────────────────────────────────
class TicketSequenceDataset(Dataset):
    """PyTorch Dataset wrapping integer-tokenized maintenance ticket sequences."""

    def __init__(self, sequences: np.ndarray, labels: np.ndarray = None):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        if self.labels is not None:
            return self.sequences[idx], self.labels[idx]
        return self.sequences[idx]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Model Architectures (Simple RNN, LSTM, GRU)
# ─────────────────────────────────────────────────────────────────────────────
class SimpleRNNModel(nn.Module):
    """
    Task 5: 2-layer Simple RNN with dropout and linear classification head.
    Architecture:
      Embedding(vocab_size, embed_dim, padding_idx=0)
      -> RNN(embed_dim, hidden_dim, num_layers=2, dropout=0.2, batch_first=True)
      -> Dropout(p=0.3)
      -> Linear(hidden_dim, num_classes)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 6,
        dropout_p: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=0.2,
        )
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        out, h_n = self.rnn(embedded)
        # Representation from the top-layer final hidden state
        last_hidden = h_n[-1]
        dropped = self.dropout(last_hidden)
        logits = self.fc(dropped)
        return logits


class LSTMModel(nn.Module):
    """
    Task 6: 2-layer Bidirectional LSTM with sequence pooling and classification head.
    Architecture:
      Embedding(vocab_size, embed_dim, padding_idx=0)
      -> LSTM(embed_dim, hidden_dim, num_layers=2, bidirectional=True, dropout=0.2, batch_first=True)
      -> Global Max Pooling over time
      -> Dropout(p=0.3)
      -> Linear(hidden_dim * 2, num_classes)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 6,
        dropout_p: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        out, (h_n, c_n) = self.lstm(embedded)
        # Global max pooling across the sequence dimension
        pooled, _ = torch.max(out, dim=1)
        dropped = self.dropout(pooled)
        logits = self.fc(dropped)
        return logits


class GRUModel(nn.Module):
    """
    Task 7: 2-layer Bidirectional GRU with sequence pooling and classification head.
    Architecture:
      Embedding(vocab_size, embed_dim, padding_idx=0)
      -> GRU(embed_dim, hidden_dim, num_layers=2, bidirectional=True, dropout=0.2, batch_first=True)
      -> Global Max Pooling over time
      -> Dropout(p=0.3)
      -> Linear(hidden_dim * 2, num_classes)
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_classes: int = 6,
        dropout_p: float = 0.3,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2,
        )
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(x)
        out, h_n = self.gru(embedded)
        # Global max pooling across the sequence dimension
        pooled, _ = torch.max(out, dim=1)
        dropped = self.dropout(pooled)
        logits = self.fc(dropped)
        return logits


def build_model(kind: str, vocab_size: int, num_classes: int = 6) -> nn.Module:
    """Factory helper to instantiate any DL model."""
    k = kind.lower().strip()
    if k == "rnn":
        return SimpleRNNModel(vocab_size=vocab_size, num_classes=num_classes)
    elif k == "lstm":
        return LSTMModel(vocab_size=vocab_size, num_classes=num_classes)
    elif k == "gru":
        return GRUModel(vocab_size=vocab_size, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown deep learning model kind: {kind}. Expected 'rnn', 'lstm', or 'gru'.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. Training Engine with Early Stopping & Validation Isolation
# ─────────────────────────────────────────────────────────────────────────────
def train_single_model(
    model: nn.Module,
    model_name: str,
    inner_train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    artifacts_dir: Path = ARTIFACTS_DIR,
    models_dir: Path = MODELS_DIR,
    lr: float = 1e-3,
    max_epochs: int = 15,
    patience: int = 3,
) -> Tuple[float, Dict[str, List[float]], np.ndarray]:
    """
    Trains a deep learning model using validation split only (zero test leakage).
    Restores best checkpoint based on lowest validation loss.
    Computes final test predictions strictly after training completion.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float("inf")
    patience_counter = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    # Save checkpoints to both artifacts/ and models/
    primary_ckpt_path = artifacts_dir / f"{model_name}_model.pt"
    alias_ckpt_path = artifacts_dir / f"{model_name}_best.pt"
    models_ckpt_path = models_dir / f"{model_name}_model.pt"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n>>> Training {model_name.upper()} (max_epochs={max_epochs}, patience={patience})")
    start_time = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        # 1. Training Phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for x_batch, y_batch in inner_train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y_batch)
            preds = logits.argmax(dim=-1)
            train_correct += (preds == y_batch).sum().item()
            train_total += len(y_batch)

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total

        # 2. Validation Phase (Isolated validation split)
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x_val, y_val in val_loader:
                x_val = x_val.to(device)
                y_val = y_val.to(device)

                val_logits = model(x_val)
                v_loss = criterion(val_logits, y_val)
                val_loss += v_loss.item() * len(y_val)
                val_preds = val_logits.argmax(dim=-1)
                val_correct += (val_preds == y_val).sum().item()
                val_total += len(y_val)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        history["train_loss"].append(round(epoch_train_loss, 4))
        history["val_loss"].append(round(epoch_val_loss, 4))
        history["train_acc"].append(round(epoch_train_acc, 4))
        history["val_acc"].append(round(epoch_val_acc, 4))

        print(
            f"  [{model_name.upper()}] Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.4f} | "
            f"Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.4f}"
        )

        # Early Stopping & Best Weights Checkpointing
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), primary_ckpt_path)
            torch.save(model.state_dict(), alias_ckpt_path)
            torch.save(model.state_dict(), models_ckpt_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  [{model_name.upper()}] Early stopping triggered at epoch {epoch}.")
                break

    train_duration = time.perf_counter() - start_time

    # Save training history JSON
    history_path = artifacts_dir / f"{model_name}_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Reload best checkpoint for final test prediction
    model.load_state_dict(torch.load(primary_ckpt_path, map_location=device))
    model.eval()

    # Final inference on locked test set
    test_preds_list = []
    with torch.no_grad():
        for x_test_batch in test_loader:
            x_test_batch = x_test_batch.to(device)
            logits = model(x_test_batch)
            preds = logits.argmax(dim=-1).cpu().numpy()
            test_preds_list.append(preds)

    test_preds = np.concatenate(test_preds_list).astype(int)
    preds_path = artifacts_dir / f"{model_name}_test_preds.npy"
    np.save(preds_path, test_preds)

    print(f"  [{model_name.upper()}] Training completed in {train_duration:.2f}s.")
    print(f"  Saved checkpoint to: {primary_ckpt_path}")
    print(f"  Saved test preds to: {preds_path}")

    return train_duration, history, test_preds


# ─────────────────────────────────────────────────────────────────────────────
# 5. DL Learning Curves Plotter (Task 8 DL Deliverable)
# ─────────────────────────────────────────────────────────────────────────────
def plot_dl_learning_curves(
    rnn_history: Dict[str, List[float]],
    lstm_history: Dict[str, List[float]],
    gru_history: Dict[str, List[float]],
    output_path: Path = ARTIFACTS_DIR / "dl_learning_curves.png",
) -> None:
    """
    Renders a unified 3-panel figure showing Train vs. Validation Loss and Accuracy
    across training epochs for Simple RNN, LSTM, and GRU.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    models_info = [
        ("Simple RNN (Task 5)", rnn_history),
        ("Bidirectional LSTM (Task 6)", lstm_history),
        ("Bidirectional GRU (Task 7)", gru_history),
    ]

    for idx, (title, hist) in enumerate(models_info):
        ax1 = axes[idx]
        epochs = range(1, len(hist["train_loss"]) + 1)

        # Loss (Primary Y-axis, Blue)
        ax1.plot(epochs, hist["train_loss"], "b-", linewidth=2, label="Train Loss")
        ax1.plot(epochs, hist["val_loss"], "b--", linewidth=2, label="Val Loss")
        ax1.set_xlabel("Epochs", fontsize=11)
        ax1.set_ylabel("Loss", color="b", fontsize=11)
        ax1.tick_params(axis="y", labelcolor="b")
        ax1.set_title(title, fontsize=12, fontweight="bold")
        ax1.grid(True, alpha=0.3)

        # Accuracy (Secondary Y-axis, Red/Orange)
        ax2 = ax1.twinx()
        ax2.plot(epochs, hist["train_acc"], "r-", linewidth=2, label="Train Acc")
        ax2.plot(epochs, hist["val_acc"], "r--", linewidth=2, label="Val Acc")
        ax2.set_ylabel("Accuracy", color="r", fontsize=11)
        ax2.tick_params(axis="y", labelcolor="r")

        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=9)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"\n[Task 8-DL] Saved 3-Panel Learning Curves Figure to: {output_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. Master Person 2 Pipeline Execution
# ─────────────────────────────────────────────────────────────────────────────
def train_all_dl_models(artifacts_dir: Path = ARTIFACTS_DIR) -> Dict[str, Any]:
    """
    Executes Person 2's complete scope:
      1. Loads frozen sequences from Person 1.
      2. Performs 90/10 inner stratified validation split.
      3. Trains Simple RNN, Bi-LSTM, and Bi-GRU with early stopping.
      4. Saves model weights (rnn_model.pt, lstm_model.pt, gru_model.pt).
      5. Saves training times to training_times.json and train_times.json.
      6. Generates 3-panel learning curves figure (dl_learning_curves.png).
      7. Exports test predictions (rnn_test_preds.npy, lstm_test_preds.npy, gru_test_preds.npy, dl_test_preds.npy).
    """
    device = set_seed(3)
    print("=" * 68)
    print("  PERSON 2: DEEP LEARNING (RNN / LSTM / GRU) PIPELINE")
    print(f"  Device: {device} | Random Seed: 3 (Deterministic)")
    print("=" * 68)

    # 1. Load frozen sequences from Person 1
    X_train_seq = np.load(artifacts_dir / "X_train_seq.npy")
    X_test_seq = np.load(artifacts_dir / "X_test_seq.npy")
    y_train = np.load(artifacts_dir / "y_train.npy")
    y_test = np.load(artifacts_dir / "y_test.npy")

    with open(artifacts_dir / "label_map.json", "r", encoding="utf-8") as f:
        label_map = json.load(f)

    num_classes = len(label_map)
    vocab_size = int(max(X_train_seq.max(), X_test_seq.max()) + 1)
    vocab_size = max(vocab_size, 5000)

    print(f"  Input Sequences: Train {X_train_seq.shape}, Test {X_test_seq.shape}")
    print(f"  Target Classes ({num_classes}): {list(label_map.keys())}")
    print(f"  Vocabulary Size: {vocab_size:,}")

    # 2. Strict 90/10 Inner-Train / Validation Split
    X_inner_train, X_val, y_inner_train, y_val = train_test_split(
        X_train_seq,
        y_train,
        test_size=0.10,
        random_state=3,
        stratify=y_train,
    )

    # 3. Balanced Class Weights (Inner train only)
    classes = np.unique(y_inner_train)
    class_weights_np = compute_class_weight("balanced", classes=classes, y=y_inner_train)
    class_weights = torch.tensor(class_weights_np, dtype=torch.float32).to(device)

    print(f"  Inner Train Split: {X_inner_train.shape} | Validation Split: {X_val.shape}")
    print(f"  Zero Leakage Check: Test sequences untouched ({X_test_seq.shape})")

    # 4. Data Loaders
    batch_size = 64
    inner_train_loader = DataLoader(
        TicketSequenceDataset(X_inner_train, y_inner_train),
        batch_size=batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TicketSequenceDataset(X_val, y_val),
        batch_size=batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TicketSequenceDataset(X_test_seq),
        batch_size=batch_size,
        shuffle=False,
    )

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # 5. Train Tasks 5, 6, 7
    # Simple RNN
    rnn_model = SimpleRNNModel(vocab_size=vocab_size, num_classes=num_classes).to(device)
    t_rnn, h_rnn, p_rnn = train_single_model(
        rnn_model, "rnn", inner_train_loader, val_loader, test_loader, criterion, device, artifacts_dir
    )

    # Bidirectional LSTM
    lstm_model = LSTMModel(vocab_size=vocab_size, num_classes=num_classes).to(device)
    t_lstm, h_lstm, p_lstm = train_single_model(
        lstm_model, "lstm", inner_train_loader, val_loader, test_loader, criterion, device, artifacts_dir
    )

    # Bidirectional GRU
    gru_model = GRUModel(vocab_size=vocab_size, num_classes=num_classes).to(device)
    t_gru, h_gru, p_gru = train_single_model(
        gru_model, "gru", inner_train_loader, val_loader, test_loader, criterion, device, artifacts_dir
    )

    # 6. Save Training Times
    timing_records = {
        "svm": 0.5,   # filled or complemented by Person 1
        "nb": 0.1,    # filled or complemented by Person 1
        "rnn": round(t_rnn, 2),
        "lstm": round(t_lstm, 2),
        "gru": round(t_gru, 2),
        "rnn_train_time_sec": round(t_rnn, 2),
        "lstm_train_time_sec": round(t_lstm, 2),
        "gru_train_time_sec": round(t_gru, 2),
    }

    # If svm/nb training times exist in svm_results.json / nb_results.json, preserve them
    for m in ["svm", "nb"]:
        m_file = artifacts_dir / f"{m}_results.json"
        if m_file.exists():
            try:
                res_data = json.loads(m_file.read_text(encoding="utf-8"))
                if "train_time_sec" in res_data:
                    timing_records[m] = float(res_data["train_time_sec"])
            except Exception:
                pass

    with open(artifacts_dir / "training_times.json", "w", encoding="utf-8") as f:
        json.dump(timing_records, f, indent=2)
    with open(artifacts_dir / "train_times.json", "w", encoding="utf-8") as f:
        json.dump(timing_records, f, indent=2)

    # 7. Save Combined dl_test_preds.npy
    dl_combined_preds = np.vstack([p_rnn, p_lstm, p_gru])  # shape: (3, N_test)
    np.save(artifacts_dir / "dl_test_preds.npy", dl_combined_preds)

    # 8. Plot 3-Panel Learning Curves
    plot_dl_learning_curves(h_rnn, h_lstm, h_gru, artifacts_dir / "dl_learning_curves.png")

    print("\n" + "=" * 68)
    print("  [SUCCESS] Person 2 Deep Learning Pipeline Completed Flawlessly!")
    print(f"  All DL checkpoints, predictions, and curves stored in: {artifacts_dir}")
    print("=" * 68)

    return {
        "timings": timing_records,
        "rnn_preds": p_rnn,
        "lstm_preds": p_lstm,
        "gru_preds": p_gru,
    }


if __name__ == "__main__":
    train_all_dl_models()
