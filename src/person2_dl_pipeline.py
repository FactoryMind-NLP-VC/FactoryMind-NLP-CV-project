"""
FactoryMind NLP Task 2 - Person 2 Pipeline
Deep Learning Lead: Tasks 5, 6, 7 & Task 8 DL Curves
Engineering Standard: FactoryMind v2 (Sections 5.2, 5.4, 10.1)
"""

import os
import sys
import json
import time
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
import matplotlib.pyplot as plt

# ==============================================================================
# 1. Deterministic Seeding & Device Setup (Rule 3: Reproducibility)
# ==============================================================================
SEED = 3
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[Person 2] Execution Device: {device}")

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)


# ==============================================================================
# Step 2.1: Pre-Training Setup, Validation Splitting & Class Weighting
# ==============================================================================
def load_and_prepare_data():
    """
    Loads Person 1's frozen sequence arrays and performs a strict 90/10 inner split.
    Zero leakage: X_test_seq is never touched during training or validation.
    """
    train_seq_path = os.path.join(ARTIFACTS_DIR, "X_train_seq.npy")
    y_train_path = os.path.join(ARTIFACTS_DIR, "y_train.npy")
    test_seq_path = os.path.join(ARTIFACTS_DIR, "X_test_seq.npy")
    y_test_path = os.path.join(ARTIFACTS_DIR, "y_test.npy")
    label_map_path = os.path.join(ARTIFACTS_DIR, "label_map.json")

    # If Person 1 has not run yet, generate mock contract data for offline self-testing
    if not (os.path.exists(train_seq_path) and os.path.exists(test_seq_path)):
        print("[Person 2 Notice] Upstream Person 1 artifacts not found in artifacts/. Generating mock baseline contract...")
        label_map = {
            "Anxiety": 0,
            "Bipolar": 1,
            "Depression": 2,
            "Normal": 3,
            "Personality disorder": 4,
            "Stress": 5
        }
        with open(label_map_path, "w") as f:
            json.dump(label_map, f, indent=2)

        N_train, N_test, max_len = 1000, 250, 150
        vocab_size = 5000

        np.random.seed(SEED)
        mock_X_train = np.random.randint(1, vocab_size, size=(N_train, max_len), dtype=np.int32)
        mock_y_train = np.random.choice([0, 1, 2, 3, 4, 5], size=(N_train,), p=[0.15, 0.10, 0.35, 0.20, 0.05, 0.15])
        mock_X_test = np.random.randint(1, vocab_size, size=(N_test, max_len), dtype=np.int32)
        mock_y_test = np.random.choice([0, 1, 2, 3, 4, 5], size=(N_test,), p=[0.15, 0.10, 0.35, 0.20, 0.05, 0.15])

        np.save(train_seq_path, mock_X_train)
        np.save(y_train_path, mock_y_train)
        np.save(test_seq_path, mock_X_test)
        np.save(y_test_path, mock_y_test)
        print("[Person 2] Mock contract generated successfully in artifacts/.")

    # Load frozen artifacts
    X_train_seq = np.load(train_seq_path)
    y_train = np.load(y_train_path)
    X_test_seq = np.load(test_seq_path)
    y_test = np.load(y_test_path)

    with open(label_map_path, "r") as f:
        label_map = json.load(f)

    num_classes = len(label_map)
    max_len = X_train_seq.shape[1]
    vocab_size = int(max(X_train_seq.max(), X_test_seq.max()) + 1)
    vocab_size = max(vocab_size, 20000)

    # Strict 90/10 Inner-Train / Validation Split
    X_inner_train, X_val, y_inner_train, y_val = train_test_split(
        X_train_seq,
        y_train,
        test_size=0.10,
        random_state=SEED,
        stratify=y_train
    )

    # Balanced Class Weights from inner training set only
    classes = np.unique(y_inner_train)
    class_weights_np = compute_class_weight('balanced', classes=classes, y=y_inner_train)
    class_weights_tensor = torch.tensor(class_weights_np, dtype=torch.float32).to(device)

    print(f"[Person 2 Data Split] Inner Train: {X_inner_train.shape}, Val: {X_val.shape}, Test: {X_test_seq.shape}")
    print(f"[Person 2 Data Split] Class weights tensor: {class_weights_tensor.cpu().numpy().round(4)}")

    return (X_inner_train, y_inner_train, X_val, y_val, X_test_seq, y_test,
            vocab_size, max_len, num_classes, class_weights_tensor)


# ==============================================================================
# Dataset Definition
# ==============================================================================
class TextSequenceDataset(Dataset):
    def __init__(self, sequences, labels=None):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.long) if labels is not None else None

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        if self.labels is not None:
            return self.sequences[idx], self.labels[idx]
        return self.sequences[idx]


# ==============================================================================
# Step 2.2: Task 5 – Simple RNN Architecture
# ==============================================================================
class SimpleRNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=6, dropout_p=0.3):
        super(SimpleRNNClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)                     # [batch, seq_len, embed_dim]
        out, h_n = self.rnn(embedded)                    # out: [batch, seq_len, hidden_dim]
        last_hidden = h_n[-1]                            # [batch, hidden_dim]
        dropped = self.dropout(last_hidden)
        logits = self.fc(dropped)                        # [batch, num_classes]
        return logits


# ==============================================================================
# Step 2.3: Task 6 – Bidirectional LSTM Architecture
# ==============================================================================
class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=6, dropout_p=0.3):
        super(LSTMClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)                     # [batch, seq_len, embed_dim]
        out, _ = self.lstm(embedded)                     # out: [batch, seq_len, hidden_dim * 2]
        pooled, _ = torch.max(out, dim=1)                # Global Max Pooling across sequence
        dropped = self.dropout(pooled)
        logits = self.fc(dropped)                        # [batch, num_classes]
        return logits


# ==============================================================================
# Step 2.4: Task 7 – Bidirectional GRU Architecture
# ==============================================================================
class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=6, dropout_p=0.3):
        super(GRUClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.gru = nn.GRU(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=0.2
        )
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)                     # [batch, seq_len, embed_dim]
        out, _ = self.gru(embedded)                      # out: [batch, seq_len, hidden_dim * 2]
        pooled, _ = torch.max(out, dim=1)                # Global Max Pooling
        dropped = self.dropout(pooled)
        logits = self.fc(dropped)                        # [batch, num_classes]
        return logits


# ==============================================================================
# Unified Training Engine with Early Stopping & Timing
# ==============================================================================
def train_and_evaluate_model(model, model_name, train_loader, val_loader, test_loader, criterion, lr=1e-3, max_epochs=15, patience=3):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best_val_loss = float('inf')
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    best_weights_path = os.path.join(ARTIFACTS_DIR, f"{model_name}_best.pt")

    print(f"\n>>> Training {model_name.upper()} Model (max_epochs={max_epochs}, patience={patience})")
    start_time = time.perf_counter()

    for epoch in range(1, max_epochs + 1):
        # 1. Training Phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(y_b)
            preds = logits.argmax(dim=-1)
            train_correct += (preds == y_b).sum().item()
            train_total += len(y_b)

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = train_correct / train_total

        # 2. Validation Phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                v_logits = model(x_v)
                v_loss = criterion(v_logits, y_v)
                val_loss += v_loss.item() * len(y_v)
                v_preds = v_logits.argmax(dim=-1)
                val_correct += (v_preds == y_v).sum().item()
                val_total += len(y_v)

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = val_correct / val_total

        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)

        print(f"[{model_name.upper()}] Epoch {epoch:02d}/{max_epochs:02d} | "
              f"Train Loss: {epoch_train_loss:.4f}, Acc: {epoch_train_acc:.4f} | "
              f"Val Loss: {epoch_val_loss:.4f}, Acc: {epoch_val_acc:.4f}")

        # Checkpointing and Early Stopping
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_weights_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[{model_name.upper()}] Early stopping triggered at epoch {epoch}.")
                break

    train_duration_sec = time.perf_counter() - start_time

    # Save History
    with open(os.path.join(ARTIFACTS_DIR, f"{model_name}_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Load Best Model Checkpoint
    model.load_state_dict(torch.load(best_weights_path))

    # Final Inference on Unseen Test Sequences
    model.eval()
    test_preds_list = []
    with torch.no_grad():
        for x_t in test_loader:
            x_t = x_t.to(device)
            logits = model(x_t)
            preds = logits.argmax(dim=-1).cpu().numpy()
            test_preds_list.append(preds)
    test_preds = np.concatenate(test_preds_list)
    np.save(os.path.join(ARTIFACTS_DIR, f"{model_name}_test_preds.npy"), test_preds)

    print(f"[{model_name.upper()}] Completed in {train_duration_sec:.2f}s. Saved {model_name}_best.pt & {model_name}_test_preds.npy")
    return train_duration_sec, history


# ==============================================================================
# Plot 3-Panel Learning Curves (Task 8 Deliverable)
# ==============================================================================
def plot_learning_curves(rnn_h, lstm_h, gru_h):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    models = [
        ("Simple RNN", rnn_h),
        ("Bidirectional LSTM", lstm_h),
        ("Bidirectional GRU", gru_h)
    ]

    for idx, (name, hist) in enumerate(models):
        ax = axes[idx]
        epochs = range(1, len(hist['train_loss']) + 1)

        ax.plot(epochs, hist['train_loss'], 'b-', label='Train Loss', linewidth=2)
        ax.plot(epochs, hist['val_loss'], 'b--', label='Val Loss', linewidth=2)
        ax.set_xlabel('Epochs', fontsize=11)
        ax.set_ylabel('Loss', color='b', fontsize=11)
        ax.tick_params(axis='y', labelcolor='b')
        ax.set_title(f"{name} Learning Curves", fontsize=12, fontweight='bold')
        ax.grid(True, alpha=0.3)

        ax2 = ax.twinx()
        ax2.plot(epochs, hist['train_acc'], 'r-', label='Train Acc', linewidth=2)
        ax2.plot(epochs, hist['val_acc'], 'r--', label='Val Acc', linewidth=2)
        ax2.set_ylabel('Accuracy', color='r', fontsize=11)
        ax2.tick_params(axis='y', labelcolor='r')

        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=9)

    plt.tight_layout()
    plot_file = os.path.join(ARTIFACTS_DIR, "dl_learning_curves.png")
    plt.savefig(plot_file, dpi=300)
    plt.close()
    print(f"[Person 2 Visualization] 3-Panel curves saved: {plot_file}")


# ==============================================================================
# Main Runner
# ==============================================================================
def main():
    print("=" * 70)
    print("STARTING PERSON 2 DEEP LEARNING PIPELINE")
    print("=" * 70)

    # 1. Setup Data
    (X_inner_train, y_inner_train, X_val, y_val, X_test_seq, y_test,
     vocab_size, max_len, num_classes, class_weights_tensor) = load_and_prepare_data()

    BATCH_SIZE = 64
    inner_train_loader = DataLoader(TextSequenceDataset(X_inner_train, y_inner_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(TextSequenceDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(TextSequenceDataset(X_test_seq), batch_size=BATCH_SIZE, shuffle=False)

    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)

    # 2. Task 5: Simple RNN
    rnn_model = SimpleRNNClassifier(vocab_size=vocab_size, num_classes=num_classes).to(device)
    t_rnn, h_rnn = train_and_evaluate_model(rnn_model, "rnn", inner_train_loader, val_loader, test_loader, criterion)

    # 3. Task 6: Bidirectional LSTM
    lstm_model = LSTMClassifier(vocab_size=vocab_size, num_classes=num_classes).to(device)
    t_lstm, h_lstm = train_and_evaluate_model(lstm_model, "lstm", inner_train_loader, val_loader, test_loader, criterion)

    # 4. Task 7: Bidirectional GRU
    gru_model = GRUClassifier(vocab_size=vocab_size, num_classes=num_classes).to(device)
    t_gru, h_gru = train_and_evaluate_model(gru_model, "gru", inner_train_loader, val_loader, test_loader, criterion)

    # 5. Log Training Wall-Clock Times
    training_times = {
        "rnn_train_time_sec": round(t_rnn, 2),
        "lstm_train_time_sec": round(t_lstm, 2),
        "gru_train_time_sec": round(t_gru, 2)
    }
    with open(os.path.join(ARTIFACTS_DIR, "training_times.json"), "w") as f:
        json.dump(training_times, f, indent=2)
    print(f"[Person 2 Logs] Recorded training times: {training_times}")

    # 6. Task 8 DL Curves Plot
    plot_learning_curves(h_rnn, h_lstm, h_gru)

    print("\n" + "=" * 70)
    print("PERSON 2 DEEP LEARNING PIPELINE FINISHED SUCCESSFULLY")
    print("All artifacts generated in: " + ARTIFACTS_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
