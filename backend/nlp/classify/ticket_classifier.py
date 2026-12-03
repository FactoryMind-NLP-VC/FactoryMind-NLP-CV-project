# -*- coding: utf-8 -*-
"""
backend/nlp/classify/ticket_classifier.py
=========================================
Member 3 — Section 5.2 (Step 2.2): Supervised Ticket Classification
  - Baseline: TF-IDF + Logistic Regression
  - Main Model: Multilingual Transformer (xlm-roberta-base)
  - Evaluation: Macro-F1, per-class recall, confusion matrix, and per-language F1
"""

from typing import Any, Dict, List, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from backend.nlp.corpus import CAUSE_FAMILIES

LABEL2ID = {c: i for i, c in enumerate(CAUSE_FAMILIES)}
ID2LABEL = {i: c for i, c in enumerate(CAUSE_FAMILIES)}


def evaluate_classifier(
    y_true: List[str],
    y_pred: List[str],
    languages: List[str],
) -> Dict[str, Any]:
    """Computes Macro-F1, confusion matrix, per-class recall, and per-language F1."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=CAUSE_FAMILIES, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=CAUSE_FAMILIES).tolist()
    report = classification_report(
        y_true, y_pred, labels=CAUSE_FAMILIES, output_dict=True, zero_division=0
    )
    per_lang: Dict[str, float] = {}
    for lang in ("en", "ar", "mixed"):
        idxs = [i for i, l in enumerate(languages) if l == lang]
        if idxs:
            yt = [y_true[i] for i in idxs]
            yp = [y_pred[i] for i in idxs]
            per_lang[lang] = float(f1_score(yt, yp, average="macro", zero_division=0))

    return {
        "macro_f1": macro_f1,
        "per_language_macro_f1": per_lang,
        "confusion_matrix": cm,
        "labels": CAUSE_FAMILIES,
        "classification_report": report,
    }


def train_baseline_classifier(
    tickets: List[Dict[str, str]],
) -> Tuple[TfidfVectorizer, LogisticRegression, Dict[str, Any]]:
    """Trains TF-IDF + LogisticRegression on train split and evaluates on held-out test split."""
    train = [t for t in tickets if t["split"] == "train"]
    test = [t for t in tickets if t["split"] == "test"]

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=10000)
    X_tr = vec.fit_transform([t["normalized_text"] for t in train])
    X_te = vec.transform([t["normalized_text"] for t in test])

    clf = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    clf.fit(X_tr, [t["cause_family"] for t in train])
    preds = clf.predict(X_te).tolist()

    metrics = evaluate_classifier(
        y_true=[t["cause_family"] for t in test],
        y_pred=preds,
        languages=[t["language"] for t in test],
    )
    return vec, clf, metrics


class TransformerTicketClassifier:
    """Fine-tunable multilingual transformer classifier (target Macro-F1 >= 0.85)."""

    def __init__(self, model_name: str = "xlm-roberta-base"):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=len(CAUSE_FAMILIES),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )

    def fit(
        self,
        texts: List[str],
        labels: List[str],
        epochs: int = 4,
        lr: float = 2e-5,
        batch_size: int = 16,
    ) -> None:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)

        for _ in range(epochs):
            for i in range(0, len(texts), batch_size):
                b_txt = texts[i : i + batch_size]
                b_lbl = [LABEL2ID[l] for l in labels[i : i + batch_size]]
                enc = self.tokenizer(
                    b_txt, padding=True, truncation=True, max_length=128, return_tensors="pt"
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                y_t = torch.tensor(b_lbl, dtype=torch.long, device=device)
                optimizer.zero_grad()
                out = self.model(**enc, labels=y_t)
                out.loss.backward()
                optimizer.step()

    def predict(self, texts: List[str], batch_size: int = 32) -> List[str]:
        import torch

        device = next(self.model.parameters()).device
        self.model.eval()
        preds: List[str] = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                enc = self.tokenizer(
                    texts[i : i + batch_size],
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                enc = {k: v.to(device) for k, v in enc.items()}
                logits = self.model(**enc).logits
                for pid in logits.argmax(dim=-1).cpu().tolist():
                    preds.append(ID2LABEL[pid])
        return preds
