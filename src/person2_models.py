"""
Person 2 Model Definitions & Factory
Exposes build_model(kind, vocab_size, num_classes) for Person 3 inference.
"""

import torch
import torch.nn as nn


class SimpleRNNClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=128, num_classes=6, dropout_p=0.3):
        super(SimpleRNNClassifier, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.rnn = nn.RNN(embed_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.2)
        self.dropout = nn.Dropout(dropout_p)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        embedded = self.embedding(x)
        out, h_n = self.rnn(embedded)
        last_hidden = h_n[-1]
        dropped = self.dropout(last_hidden)
        logits = self.fc(dropped)
        return logits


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
        embedded = self.embedding(x)
        out, _ = self.lstm(embedded)
        pooled, _ = torch.max(out, dim=1)
        dropped = self.dropout(pooled)
        logits = self.fc(dropped)
        return logits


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
        embedded = self.embedding(x)
        out, _ = self.gru(embedded)
        pooled, _ = torch.max(out, dim=1)
        dropped = self.dropout(pooled)
        logits = self.fc(dropped)
        return logits


def build_model(kind, vocab_size, num_classes):
    k = kind.lower()
    if k == "rnn":
        return SimpleRNNClassifier(vocab_size=vocab_size, num_classes=num_classes)
    elif k == "lstm":
        return LSTMClassifier(vocab_size=vocab_size, num_classes=num_classes)
    elif k == "gru":
        return GRUClassifier(vocab_size=vocab_size, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model kind: {kind}. Must be one of: rnn, lstm, gru")
