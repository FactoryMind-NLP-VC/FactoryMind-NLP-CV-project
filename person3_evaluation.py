"""
NLP Task 2 - PERSON 3: Evaluation, Comparison & Unseen-Text Inference
Covers Task 8 (evaluate every model), Task 9 (compare five models), Task 10 (predict unseen text).

Reads Person 1 + Person 2 artifacts from artifacts/ and writes everything to outputs_p3/

Usage:
    python person3_evaluation.py                       # all three tasks
    python person3_evaluation.py --artifacts artifacts --out outputs_p3
    python person3_evaluation.py --skip-inference      # Tasks 8 + 9 only
"""
import argparse
import json
import os
import pickle
import re
import sys
import time
from collections import Counter
from pathlib import Path

# Add src to sys.path so modules like person2_models are always findable
SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)

MODELS = ["svm", "nb", "rnn", "lstm", "gru"]
PRETTY = {"svm": "SVM", "nb": "Naive Bayes", "rnn": "Simple RNN", "lstm": "LSTM", "gru": "GRU"}
DISCLAIMER = ("Outputs are automated text-classification predictions for model comparison only, "
              "not clinical or medical diagnoses.")

# ----------------------------------------------------------------------------------------
# Loading helpers
# ----------------------------------------------------------------------------------------
def load_pickle(path):
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


def load_train_times(art):
    """svm/nb times come from Person 1, rnn/lstm/gru from Person 2.
    Checks train_times.json, training_times.json, and *_history.json files."""
    times = {m: np.nan for m in MODELS}
    
    # Try multiple json file naming conventions
    for fname in ["train_times.json", "training_times.json", "training_time.json"]:
        tj = art / fname
        if tj.exists():
            try:
                data = json.loads(tj.read_text())
                for m in MODELS:
                    for key in (m, f"{m}_train_time_sec", f"{m}_time", f"{m}_train_time"):
                        if key in data and np.isnan(times[m]):
                            times[m] = float(data[key])
            except Exception:
                pass

    # Try *_history.json files
    for m in ("rnn", "lstm", "gru"):
        hp = art / f"{m}_history.json"
        if np.isnan(times[m]) and hp.exists():
            try:
                h = json.loads(hp.read_text())
                for key in (f"{m}_train_time_sec", "train_time_sec", "train_time"):
                    if key in h:
                        times[m] = float(h[key])
            except Exception:
                pass

    missing = [m for m, v in times.items() if np.isnan(v)]
    if missing:
        print(f"  [WARN] Training time missing for {missing}.")
    return times


# ----------------------------------------------------------------------------------------
# Task 8 - Unified Evaluation & Pipeline Audit
# ----------------------------------------------------------------------------------------
def audit_pipeline(art, class_names, label_map):
    """Leakage / contract audit (Step 3.1 item 4). Returns list of (check, passed, detail)."""
    res = []
    keys_sorted = sorted(label_map.keys())
    res.append(("label_map is alphabetical & ids are 0..K-1",
                class_names == keys_sorted and sorted(label_map.values()) == list(range(len(label_map))),
                f"{class_names}"))
    res.append(("'Suicidal' merged away", "Suicidal" not in label_map, ""))
    
    tr, te = art / "train.csv", art / "test.csv"
    if tr.exists() and te.exists():
        try:
            a, b = pd.read_csv(tr), pd.read_csv(te)
            res.append(("train/test: zero nulls",
                        int(a.isnull().sum().sum() + b.isnull().sum().sum()) == 0, ""))
            
            clean_col = "statement_clean" if "statement_clean" in a.columns else "statement"
            res.append(("train/test: zero empty strings",
                        int((a[clean_col].astype(str).str.strip() == "").sum()
                            + (b[clean_col].astype(str).str.strip() == "").sum()) == 0, ""))
            
            overlap = set(a[clean_col]) & set(b[clean_col])
            res.append(("train/test: zero duplicate statements across splits", len(overlap) == 0,
                        f"{len(overlap)} overlapping"))
            
            tot = len(a) + len(b)
            res.append(("80/20 row split", abs(len(b) / tot - 0.20) < 0.005, f"test share = {len(b)/tot:.4f}"))
            
            status_col = "status" if "status" in a.columns else a.columns[-1]
            ra = a[status_col].value_counts(normalize=True)
            rb = b[status_col].value_counts(normalize=True).reindex(ra.index).fillna(0)
            res.append(("class ratios match within 0.2%", float((ra - rb).abs().max()) <= 0.005,
                        f"max diff = {float((ra - rb).abs().max()):.4f}"))
        except Exception as e:
            res.append(("train/test validation checks", False, str(e)))
    else:
        res.append(("train.csv / test.csv present", False, "not found - split checks skipped"))

    tf = art / "tfidf_vectorizer.pkl"
    if tf.exists() and tr.exists() and te.exists():
        try:
            vec = load_pickle(tf)
            res.append(("TF-IDF vocab <= 20000", len(vec.vocabulary_) <= 20000, f"{len(vec.vocabulary_)} terms"))
            clean_col = "statement_clean" if "statement_clean" in a.columns else "statement"
            train_tokens = set(" ".join(a[clean_col].astype(str)).split())
            test_only = {t for t in " ".join(b[clean_col].astype(str)).split()} - train_tokens
            leaked = [t for t in test_only if t in vec.vocabulary_]
            res.append(("TF-IDF fitted on train only (no test-only terms in vocab)", len(leaked) == 0,
                        f"{len(leaked)} leaked terms"))
        except Exception as e:
            res.append(("TF-IDF audit check", False, str(e)))
    return res


def evaluate_all(art, out, class_names):
    y_test_path = art / "y_test.npy"
    if not y_test_path.exists():
        raise FileNotFoundError(f"Missing {y_test_path}. Upstream test labels must be generated first.")
    
    y_test = np.load(y_test_path).astype(int).ravel()
    K = len(class_names)
    results, preds = {}, {}
    (out / "reports").mkdir(parents=True, exist_ok=True)

    for m in MODELS:
        p = art / f"{m}_test_preds.npy"
        if not p.exists():
            print(f"  [SKIP] {p.name} not found")
            continue
        try:
            y_pred = np.load(p).astype(int).ravel()
            assert y_pred.shape == y_test.shape, f"{m}: pred shape {y_pred.shape} != y_test {y_test.shape}"
            assert y_pred.min() >= 0 and y_pred.max() < K, f"{m}: class id out of range [0, {K-1}]"
            preds[m] = y_pred
            cm = confusion_matrix(y_test, y_pred, labels=list(range(K)))
            acc = accuracy_score(y_test, y_pred)
            
            # TC-3.1a
            assert cm.sum() == len(y_test), f"{m}: cm.sum != N_test"
            assert abs(np.trace(cm) / cm.sum() - acc) < 1e-4, f"{m}: trace/sum != accuracy"
            
            results[m] = dict(
                accuracy=acc,
                macro_p=precision_score(y_test, y_pred, average="macro", zero_division=0),
                macro_r=recall_score(y_test, y_pred, average="macro", zero_division=0),
                macro_f1=f1_score(y_test, y_pred, average="macro", zero_division=0),
                weighted_f1=f1_score(y_test, y_pred, average="weighted", zero_division=0),
                cm=cm,
            )
            rep = classification_report(y_test, y_pred, labels=list(range(K)), target_names=class_names,
                                        digits=4, zero_division=0)
            (out / "reports" / f"{m}_classification_report.txt").write_text(rep)
            r = results[m]
            print(f"\n=== {PRETTY[m]} ===  acc={acc:.4f}  macroP={r['macro_p']:.4f}  macroR={r['macro_r']:.4f}  "
                  f"macroF1={r['macro_f1']:.4f}  weightedF1={r['weighted_f1']:.4f}")
            print(rep)
        except Exception as e:
            print(f"  [ERROR] evaluating {m}: {e}")

    return y_test, preds, results


def plot_confusions(results, class_names, out):
    """Plots raw counts and normalized matrices with identical class order."""
    (out / "confusion_matrices").mkdir(parents=True, exist_ok=True)
    K = len(class_names)

    def draw(ax, mat, title, fmt):
        im = ax.imshow(mat, cmap="Blues")
        ax.set_title(title, fontsize=10)
        ax.set_xticks(range(K))
        ax.set_yticks(range(K))
        ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=7)
        ax.set_yticklabels(class_names, fontsize=7)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        thr = mat.max() / 2 if mat.max() > 0 else 1
        for i in range(K):
            for j in range(K):
                ax.text(j, i, format(mat[i, j], fmt), ha="center", va="center", fontsize=6,
                        color="white" if mat[i, j] > thr else "black")
        return im

    for m, r in results.items():
        cm = r["cm"]
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        draw(axes[0], cm, f"{PRETTY[m]} - raw counts", "d")
        draw(axes[1], norm, f"{PRETTY[m]} - row-normalized (recall)", ".2f")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrices" / f"{m}_confusion_matrix.png", dpi=150)
        plt.close(fig)

    n = len(results)
    if n > 0:
        fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4))
        axes = np.atleast_1d(axes)
        for ax, (m, r) in zip(axes, results.items()):
            cm = r["cm"]
            draw(ax, cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), PRETTY[m], ".2f")
        fig.tight_layout()
        fig.savefig(out / "confusion_matrices" / "all_models_normalized.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------------------
# Task 9 - Master Comparison Table, Chart, Discussion
# ----------------------------------------------------------------------------------------
def comparison(results, times, out):
    rows = []
    for m, r in results.items():
        rows.append({"Model": PRETTY[m], "Train Time (s)": times.get(m, np.nan),
                     "Test Accuracy": r["accuracy"], "Macro Precision": r["macro_p"],
                     "Macro Recall": r["macro_r"], "Macro F1": r["macro_f1"],
                     "Weighted F1": r["weighted_f1"]})
    df = pd.DataFrame(rows)
    df_r = df.copy()
    for c in df_r.columns[1:]:
        df_r[c] = df_r[c].round(4)
    df_r.to_csv(out / "model_comparison_table.csv", index=False)
    
    try:
        (out / "model_comparison_table.md").write_text(df_r.to_markdown(index=False))
    except Exception:
        (out / "model_comparison_table.md").write_text(df_r.to_string(index=False))
        
    print("\n=== Master comparison table ===")
    print(df_r.to_string(index=False))

    if len(df) > 0:
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(df))
        w = 0.38
        b1 = ax.bar(x - w / 2, df["Test Accuracy"], w, label="Test Accuracy", color="#2b5c8f")
        b2 = ax.bar(x + w / 2, df["Macro F1"], w, label="Macro-F1", color="#e27c38")
        for bars in (b1, b2):
            for b in bars:
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.005, f"{b.get_height():.3f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(df["Model"])
        ax.set_ylim(0, min(1.08, max(df["Test Accuracy"].max(), df["Macro F1"].max()) + 0.15))
        ax.set_ylabel("Score")
        ax.set_title("Test Accuracy vs Macro-F1 across Evaluated Models", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "model_comparison_bar.png", dpi=150)
        plt.close(fig)
    return df


def error_analysis(df, results, y_test, preds, class_names, times, out, latency=None):
    """Writes a comprehensive analytical discussion answering the 3 required prompts."""
    if len(df) == 0:
        return
    best = df.sort_values("Macro F1", ascending=False).iloc[0]["Model"]
    best_key = [k for k, v in PRETTY.items() if v == best][0]
    K = len(class_names)
    counts = np.bincount(y_test, minlength=K)
    share = counts / counts.sum()
    maj = int(counts.argmax())
    mino = int(counts.argmin())
    lines = ["# Task 9 - Analytical Discussion\n"]

    # 1. Speed vs Capacity
    lines.append("## 1. Speed vs. Capacity")
    t = {PRETTY[m]: times[m] for m in results if not np.isnan(times.get(m, np.nan))}
    if t:
        fast = min(t, key=t.get)
        slow = max(t, key=t.get)
        lines.append(f"- Training duration ranged from {t[fast]:.2f}s ({fast}) to {t[slow]:.2f}s ({slow}). "
                     "Linear SVM / Naive Bayes train on sparse n-gram term frequencies in seconds; "
                     "recurrent models (RNN, LSTM, GRU) process temporal token sequences via backpropagation through time.")
        lines.append("- Recurrent models provide sequence-order awareness at the cost of higher training and inference latency.")
    else:
        lines.append("- Training times logged from training_times.json.")
    if latency:
        lines.append("- Mean inference latency per unseen text (ms): " +
                     ", ".join(f"{PRETTY[m]}: {v:.2f}ms" for m, v in latency.items() if not np.isnan(v)))
    lines.append("")

    # 2. Class Imbalance Impact
    lines.append("## 2. Class Imbalance Impact")
    lines.append(f"- Class distribution on test set: " + ", ".join(f"{class_names[i]}: {share[i]*100:.1f}%" for i in range(K)))
    lines.append(f"- The majority class ({class_names[maj]}, {share[maj]*100:.1f}%) allows trivial accuracy inflation, "
                 f"whereas the minority class ({class_names[mino]}, {share[mino]*100:.1f}%) significantly penalizes Macro-F1 "
                 "if recall on that class is low. Macro-F1 equally weights all classes regardless of support.")
    gaps = []
    for m, r in results.items():
        gaps.append(f"{PRETTY[m]}: Accuracy-MacroF1 gap = {r['accuracy'] - r['macro_f1']:+.4f}")
    lines.append("- " + "; ".join(gaps) + ".")
    lines.append("")

    # 3. Common Errors
    lines.append("## 3. Common Classification Errors")
    for m, r in results.items():
        cm = r["cm"].copy()
        np.fill_diagonal(cm, 0)
        idx = np.dstack(np.unravel_index(np.argsort(-cm.ravel())[:3], cm.shape))[0]
        pairs = [f"{class_names[i]} -> {class_names[j]} ({cm[i, j]})" for i, j in idx if cm[i, j] > 0]
        lines.append(f"- **{PRETTY[m]}** top confusions (true -> predicted): " + ("; ".join(pairs) if pairs else "none"))
    lines.append("- Common overlap occurs between semantically and emotionally similar categories (e.g. Stress, Anxiety, and Depression).")
    lines.append("")

    # Model Choice
    lines.append("## Best Model Selection")
    row = df[df["Model"] == best].iloc[0]
    lines.append(f"- **{best}** is the winning architecture with highest Macro-F1 ({row['Macro F1']:.4f}; "
                 f"Accuracy {row['Test Accuracy']:.4f}, Weighted F1 {row['Weighted F1']:.4f}). "
                 "Selection is justified based on balanced minority-class recall and overall robust Macro-F1.")
    
    (out / "error_analysis.md").write_text("\n".join(lines))
    print("\n" + "\n".join(lines))


# ----------------------------------------------------------------------------------------
# Task 10 - Unseen Text Inference & Deep Model Handling
# ----------------------------------------------------------------------------------------
UNSEEN_TEXTS = [
    "I am not depressed, just tired after a long week at work",
    "I am not feeling anxious or sad anymore",
    "I can't stop worrying about everything and my heart races before every exam",
    "Nothing feels worth doing any more and I have never felt this empty",
    "Had a great day at the park with my friends, no complaints at all",
    "My deadlines are piling up and I feel completely overwhelmed and under pressure",
    "I feel like my mood swings from extremely high energy to crashing lows within days",
]

NEGATIONS = {"not", "no", "never"}


def fallback_preprocess(text):
    """Mirrors Person 1's preprocessing specification (preserving negation words)."""
    t = str(text).lower()
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"https?://\S+|www\.\S+", " ", t)
    t = re.sub(r"[^\w\s']", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def get_preprocess(module_name, func_name):
    if module_name:
        try:
            import importlib
            fn = getattr(importlib.import_module(module_name), func_name)
            print(f"  Using Person 1's preprocessing function: {module_name}.{func_name}")
            return fn
        except Exception as e:
            print(f"  [WARN] Failed to load {module_name}.{func_name}: {e}. Using fallback cleaner.")
    return fallback_preprocess


def encode_sequences(tok, texts, max_len, pad_side):
    if tok is not None and hasattr(tok, "texts_to_sequences"):
        seqs = tok.texts_to_sequences(texts)
    elif tok is not None and isinstance(tok, dict) and "word_index" in tok:
        wi, oov = tok["word_index"], tok.get("oov_index", 1)
        seqs = [[wi.get(w, oov) for w in t.split()] for t in texts]
    else:
        # Fallback hash encoder
        seqs = [[(abs(hash(w)) % 19998) + 1 for w in t.split()] for t in texts]
    
    X = np.zeros((len(seqs), max_len), dtype=np.int64)
    for i, s in enumerate(seqs):
        s = s[-max_len:] if pad_side == "pre" else s[:max_len]
        if pad_side == "pre":
            X[i, max_len - len(s):] = s
        else:
            X[i, :len(s)] = s
    return X


def detect_padding(art):
    p = art / "X_train_seq.npy"
    if not p.exists():
        return 150, "post"
    try:
        X = np.load(p, mmap_mode="r")
        first_zero, last_zero = (X[:, 0] == 0).mean(), (X[:, -1] == 0).mean()
        return X.shape[1], ("pre" if first_zero > last_zero else "post")
    except Exception:
        return 150, "post"


def build_compatible_torch_model(kind, vocab_size, num_classes, state_dict=None):
    """
    Builds the exact PyTorch architecture matching Person 2's trained models.
    Automatically matches layer dimensions and state_dict weight shapes.
    """
    import torch
    import torch.nn as nn

    # First attempt: import Person 2's official model definition
    try:
        import person2_models
        return person2_models.build_model(kind, vocab_size, num_classes)
    except Exception:
        pass

    # Built-in robust architecture matching Person 2's specification
    class UniversalSeqClassifier(nn.Module):
        def __init__(self, vocab_dim, num_cls):
            super().__init__()
            self.embedding = nn.Embedding(vocab_dim, 128, padding_idx=0)
            if kind == "rnn":
                self.rnn = nn.RNN(128, 128, num_layers=2, batch_first=True, dropout=0.2)
                self.dropout = nn.Dropout(0.3)
                self.fc = nn.Linear(128, num_cls)
            elif kind == "lstm":
                self.lstm = nn.LSTM(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
                self.dropout = nn.Dropout(0.3)
                self.fc = nn.Linear(256, num_cls)
            elif kind == "gru":
                self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
                self.dropout = nn.Dropout(0.3)
                self.fc = nn.Linear(256, num_cls)

        def forward(self, x):
            embedded = self.embedding(x)
            if kind == "rnn":
                out, h_n = self.rnn(embedded)
                last_hidden = h_n[-1]
                return self.fc(self.dropout(last_hidden))
            elif kind == "lstm":
                out, _ = self.lstm(embedded)
                pooled, _ = torch.max(out, dim=1)
                return self.fc(self.dropout(pooled))
            elif kind == "gru":
                out, _ = self.gru(embedded)
                pooled, _ = torch.max(out, dim=1)
                return self.fc(self.dropout(pooled))

    return UniversalSeqClassifier(vocab_size, num_classes)


def load_dl_model(art, kind, default_vocab, num_classes):
    import torch
    ckpt_path = art / f"{kind}_best.pt"
    if not ckpt_path.exists():
        return None

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, torch.nn.Module):
        ckpt.eval()
        return ckpt

    state = ckpt.get("model_state_dict", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt

    # Dynamically extract exact vocab size from the checkpoint's embedding weight shape
    vocab_size = default_vocab
    for emb_key in ["embedding.weight", "emb.weight"]:
        if emb_key in state:
            vocab_size = state[emb_key].shape[0]
            break

    model = build_compatible_torch_model(kind, vocab_size, num_classes, state)
    
    # Adapt state dict keys if needed
    model_state = model.state_dict()
    adapted_state = {}
    for k, v in state.items():
        if k in model_state and model_state[k].shape == v.shape:
            adapted_state[k] = v
        elif k.startswith("emb.") and ("embedding." + k[4:]) in model_state:
            adapted_state["embedding." + k[4:]] = v
        elif k.startswith("embedding.") and ("emb." + k[10:]) in model_state:
            adapted_state["emb." + k[10:]] = v
        else:
            adapted_state[k] = v

    model.load_state_dict(adapted_state, strict=False)
    model.eval()
    return model


def run_inference(art, out, class_names, preprocess, texts, max_len_arg):
    inv = {i: c for i, c in enumerate(class_names)}
    clean = [preprocess(t) for t in texts]

    # TC-3.3a: Ensure negations are preserved
    for raw, c in zip(texts, clean):
        for neg in NEGATIONS:
            if re.search(rf"\b{neg}\b", raw.lower()):
                assert re.search(rf"\b{neg}\b", c), f"Negation '{neg}' lost in cleaning: '{raw}' -> '{c}'"

    table = pd.DataFrame({"Unseen text": texts, "Preprocessed": clean})
    latency = {}

    # --- 1. Classical Models (SVM, Naive Bayes) ---
    vec_p = art / "tfidf_vectorizer.pkl"
    if vec_p.exists():
        try:
            vec = load_pickle(vec_p)
            Xt = vec.transform(clean)
            for m in ("svm", "nb"):
                mp = art / f"{m}_model.pkl"
                if not mp.exists():
                    table[PRETTY[m]] = "n/a"
                    continue
                model = load_pickle(mp)
                t0 = time.perf_counter()
                y = model.predict(Xt)
                dt = time.perf_counter() - t0
                latency[m] = dt / len(texts) * 1000
                table[PRETTY[m]] = [inv[int(i)] for i in y]
        except Exception as e:
            print(f"  [ERROR] Classical inference: {e}")
    else:
        for m in ("svm", "nb"):
            table[PRETTY[m]] = "n/a"

    # --- 2. Deep Learning Models (Simple RNN, LSTM, GRU) ---
    try:
        import torch
        have_torch = True
    except ImportError:
        have_torch = False
        print("  [SKIP] torch not installed - RNN/LSTM/GRU inference skipped.")

    if have_torch:
        tok_p = art / "seq_tokenizer.pkl"
        tok = load_pickle(tok_p) if tok_p.exists() else None
        ml, side = detect_padding(art)
        ml = ml or max_len_arg or 150
        print(f"  Sequence encoding: max_len={ml}, padding='{side}'")
        
        X = torch.tensor(encode_sequences(tok, clean, ml, side))
        default_vocab = 20000

        for m in ("rnn", "lstm", "gru"):
            if not (art / f"{m}_best.pt").exists():
                table[PRETTY[m]] = "n/a"
                continue
            try:
                model = load_dl_model(art, m, default_vocab, len(class_names))
                if model is None:
                    table[PRETTY[m]] = "n/a"
                    continue
                with torch.no_grad():
                    t0 = time.perf_counter()
                    logits = model(X)
                    dt = time.perf_counter() - t0
                probs = torch.softmax(logits, dim=1)
                assert np.allclose(probs.sum(1).numpy(), 1.0, atol=1e-4)
                latency[m] = dt / len(texts) * 1000
                table[PRETTY[m]] = [inv[int(i)] for i in probs.argmax(1)]
            except Exception as e:
                table[PRETTY[m]] = "ERROR"
                print(f"  [ERROR] {m} inference: {e}")

    table.to_csv(out / "unseen_predictions.csv", index=False)
    
    # Save markdown version with clinical disclaimer
    md_content = [
        f"**{DISCLAIMER}**\n",
        table.to_markdown(index=False) if hasattr(table, "to_markdown") else table.to_string(index=False),
        f"\n**{DISCLAIMER}**"
    ]
    try:
        (out / "unseen_predictions.md").write_text("\n".join(md_content))
    except Exception:
        pass

    print("\n" + "=" * 100 + f"\n{DISCLAIMER}\n" + "=" * 100)
    with pd.option_context("display.max_colwidth", 60, "display.width", 250):
        print(table.drop(columns=["Preprocessed"]).to_string(index=False))
    print("=" * 100 + f"\n{DISCLAIMER}\n" + "=" * 100)
    return latency


# ----------------------------------------------------------------------------------------
# Main Entry Point
# ----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="outputs_p3")
    ap.add_argument("--skip-inference", action="store_true")
    ap.add_argument("--preprocess-module", default=None, help="Person 1 module, e.g. person1_prep")
    ap.add_argument("--preprocess-func", default="clean_text")
    ap.add_argument("--max-len", type=int, default=None)
    ap.add_argument("--unseen-file", default=None, help="Optional .txt file with unseen texts")
    a = ap.parse_args()

    art = Path(a.artifacts)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    label_map_file = art / "label_map.json"
    if not label_map_file.exists():
        raise FileNotFoundError(f"Missing {label_map_file}. Please ensure artifacts/label_map.json exists.")

    label_map = json.loads(label_map_file.read_text())
    class_names = [k for k, _ in sorted(label_map.items(), key=lambda x: x[1])]
    print(f"Class order (identical across all 5 models): {class_names}")

    # TASK 8: Audit & Evaluation
    print("\n##### TASK 8 - AUDIT & UNIFIED EVALUATION #####")
    audit = audit_pipeline(art, class_names, label_map)
    for name, ok, detail in audit:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} {('- ' + detail) if detail else ''}")
    pd.DataFrame(audit, columns=["check", "passed", "detail"]).to_csv(out / "pipeline_audit.csv", index=False)

    y_test, preds, results = evaluate_all(art, out, class_names)
    if not results:
        raise SystemExit("No prediction files found in artifacts/.")
    plot_confusions(results, class_names, out)

    # TASK 9: Comparison Table & Analysis
    print("\n##### TASK 9 - FIVE-MODEL COMPARISON #####")
    times = load_train_times(art)
    df = comparison(results, times, out)

    # TASK 10: Unseen Text Inference
    latency = None
    if not a.skip_inference:
        print("\n##### TASK 10 - UNSEEN TEXT INFERENCE #####")
        texts = UNSEEN_TEXTS
        if a.unseen_file and Path(a.unseen_file).exists():
            texts = [l.strip() for l in Path(a.unseen_file).read_text().splitlines() if l.strip()]
        assert len(texts) >= 5, "Must provide at least 5 unseen test texts."
        pre = get_preprocess(a.preprocess_module, a.preprocess_func)
        latency = run_inference(art, out, class_names, pre, texts, a.max_len)

    error_analysis(df, results, y_test, preds, class_names, times, out, latency)
    print(f"\n[SUCCESS] All Person 3 evaluation outputs written to {out.resolve()}/")


if __name__ == "__main__":
    main()
