# -*- coding: utf-8 -*-
"""
backend/nlp/ner/ner_pipeline.py
===============================
Member 3 — Section 5.2 (Step 2.1): Supervised NER (6 entity tags),
per-language seqeval evaluation, and RapidFuzz entity linking.
"""

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

from rapidfuzz import fuzz, process
from seqeval.metrics import classification_report, f1_score

ENTITY_TAGS = ["ASSET", "COMPONENT", "SYMPTOM", "ACTION", "PARAMETER", "DATE/SHIFT"]
BIO_LABELS = ["O"] + [f"{p}-{t}" for t in ENTITY_TAGS for p in ("B", "I")]
LABEL2ID = {lbl: idx for idx, lbl in enumerate(BIO_LABELS)}
ID2LABEL = {idx: lbl for lbl, idx in LABEL2ID.items()}

GAZETTEER: Dict[str, List[str]] = {
    "ASSET": [
        "capper 1", "capper number 1", "capper 2", "capper number 2", "capping head 01", "torque head 2",
        "labeler 1", "labeler number 1", "label feed 01", "filler 1", "filler number 1", "piston filler 01",
        "vision camera 1", "camera number 1", "optical inspector",
        "ماكينه الغطا 1", "راس الغطا 2", "ماكينه الملصقات 1",
        "ماكينه التعبئه 1", "كاميرا الفحص 1", "راس التغطيه 1",
    ],
    "COMPONENT": [
        "chute", "star-wheel", "motor", "chuck", "roller", "glue roller",
        "sensor", "manifold", "conveyor", "backing paper", "blade",
        "موتور", "حساس", "سير", "ورق", "رول",
    ],
    "SYMPTOM": [
        "jammed", "tilted cap", "cap tilted", "tilted", "off-center caps", "overheating", "torque drift",
        "skewed", "low fill", "underfilling", "air leak", "false rejects",
        "sensor drift", "loose caps", "مايل", "انحشار", "تسريب", "رفض كاذب", "سخونه",
    ],
    "ACTION": [
        "cleaned", "recalibrated", "checked", "replaced", "inspected",
        "تنظيف", "معايره", "فحص", "صيانه",
    ],
    "DATE/SHIFT": [
        "morning shift", "evening shift", "night shift",
        "shift morning", "shift evening", "shift night",
        "ورديه الصباحيه", "ورديه المسائيه", "ورديه الليليه",
    ],
}

PARAM_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:deg C|bar|rpm|Nm|ml)\b", re.I)


def gazetteer_ner_bio(text: str) -> Tuple[List[str], List[str]]:
    """Rule/gazetteer baseline BIO tagger across the 6 industrial entity types."""
    tokens = text.split()
    tags = ["O"] * len(tokens)
    lower_tokens = [t.lower().strip(".,;:!?()[]{}") for t in tokens]

    for tag, phrases in GAZETTEER.items():
        for ph in sorted(phrases, key=lambda x: len(x.split()), reverse=True):
            ph_toks = ph.split()
            n = len(ph_toks)
            for i in range(len(lower_tokens) - n + 1):
                if lower_tokens[i : i + n] == ph_toks and all(
                    tags[j] == "O" for j in range(i, i + n)
                ):
                    tags[i] = f"B-{tag}"
                    for j in range(i + 1, i + n):
                        tags[j] = f"I-{tag}"

    for m in PARAM_RE.finditer(text):
        val_toks = [t.lower() for t in m.group(0).split()]
        n = len(val_toks)
        for i in range(len(lower_tokens) - n + 1):
            if lower_tokens[i : i + n] == val_toks and all(
                tags[j] == "O" for j in range(i, i + n)
            ):
                tags[i] = "B-PARAMETER"
                for j in range(i + 1, i + n):
                    tags[j] = "I-PARAMETER"

    return tokens, tags


def extract_entities_from_bio(tokens: List[str], tags: List[str]) -> Dict[str, List[str]]:
    """Converts BIO tag sequence into grouped entity strings."""
    entities: Dict[str, List[str]] = {t: [] for t in ENTITY_TAGS}
    cur_type: Optional[str] = None
    cur_toks: List[str] = []

    for tok, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            if cur_type and cur_toks:
                entities[cur_type].append(" ".join(cur_toks))
            cur_type = tag[2:]
            cur_toks = [tok]
        elif tag.startswith("I-") and cur_type == tag[2:]:
            cur_toks.append(tok)
        else:
            if cur_type and cur_toks:
                entities[cur_type].append(" ".join(cur_toks))
            cur_type, cur_toks = None, []

    if cur_type and cur_toks:
        entities[cur_type].append(" ".join(cur_toks))
    return entities


def evaluate_ner_by_language(
    y_true: List[List[str]],
    y_pred: List[List[str]],
    languages: List[str],
) -> Dict[str, Any]:
    """Computes overall seqeval F1, per-entity report, and per-language F1."""
    overall_f1 = float(f1_score(y_true, y_pred, zero_division=0))
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    per_lang: Dict[str, float] = {}
    for lang in ("en", "ar", "mixed"):
        idxs = [i for i, l in enumerate(languages) if l == lang]
        if idxs:
            yt = [y_true[i] for i in idxs]
            yp = [y_pred[i] for i in idxs]
            per_lang[lang] = float(f1_score(yt, yp, zero_division=0))
    return {
        "overall_f1": overall_f1,
        "per_language_f1": per_lang,
        "classification_report": report,
    }


def link_asset_entity(extracted_asset: str, registry_path: Path) -> str:
    """Fuzzy-links an extracted ASSET mention to canonical asset_id or 'unlinked'."""
    if not extracted_asset or not extracted_asset.strip():
        return "unlinked"
    registry = json.loads(Path(registry_path).read_text(encoding="utf-8"))
    candidates: Dict[str, str] = {}
    for item in registry:
        candidates[item["asset_id"].lower()] = item["asset_id"]
        for alias in item["aliases"]:
            candidates[alias.lower()] = item["asset_id"]
    match = process.extractOne(
        extracted_asset.lower().strip(),
        list(candidates.keys()),
        scorer=fuzz.WRatio,
        score_cutoff=70,
    )
    return candidates[match[0]] if match else "unlinked"


class TransformerNER:
    """
    Fine-tunable Multilingual/Arabic Transformer NER wrapper
    (e.g. 'aubmindlab/bert-base-arabertv02' or 'xlm-roberta-base').
    """

    def __init__(self, model_name: str = "xlm-roberta-base"):
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForTokenClassification.from_pretrained(
            model_name,
            num_labels=len(BIO_LABELS),
            id2label=ID2LABEL,
            label2id=LABEL2ID,
        )

    def fit(
        self,
        token_lists: List[List[str]],
        tag_lists: List[List[str]],
        epochs: int = 3,
        lr: float = 3e-5,
        batch_size: int = 16,
    ) -> None:
        import torch

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        self.model.train()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)

        for _ in range(epochs):
            for i in range(0, len(token_lists), batch_size):
                b_toks = token_lists[i : i + batch_size]
                b_tags = tag_lists[i : i + batch_size]
                enc = self.tokenizer(
                    b_toks,
                    is_split_into_words=True,
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                aligned_labels = []
                for b_idx, tags in enumerate(b_tags):
                    word_ids = enc.word_ids(batch_index=b_idx)
                    prev_wid = None
                    lbl_ids = []
                    for wid in word_ids:
                        if wid is None:
                            lbl_ids.append(-100)
                        elif wid != prev_wid:
                            lbl_ids.append(LABEL2ID[tags[wid]])
                        else:
                            lbl_ids.append(-100)
                        prev_wid = wid
                    aligned_labels.append(lbl_ids)

                enc = {k: v.to(device) for k, v in enc.items()}
                labels_t = torch.tensor(aligned_labels, dtype=torch.long, device=device)
                optimizer.zero_grad()
                out = self.model(**enc, labels=labels_t)
                out.loss.backward()
                optimizer.step()

    def predict(self, token_lists: List[List[str]]) -> List[List[str]]:
        import torch

        device = next(self.model.parameters()).device
        self.model.eval()
        preds_all: List[List[str]] = []
        with torch.no_grad():
            for toks in token_lists:
                enc = self.tokenizer(
                    toks,
                    is_split_into_words=True,
                    truncation=True,
                    max_length=128,
                    return_tensors="pt",
                )
                word_ids = enc.word_ids(batch_index=0)
                enc = {k: v.to(device) for k, v in enc.items()}
                logits = self.model(**enc).logits[0]
                pred_ids = logits.argmax(dim=-1).cpu().tolist()
                out_tags: List[str] = []
                prev_wid = None
                for pid, wid in zip(pred_ids, word_ids):
                    if wid is not None and wid != prev_wid:
                        out_tags.append(ID2LABEL[pid])
                    prev_wid = wid
                # Pad if truncated
                while len(out_tags) < len(toks):
                    out_tags.append("O")
                preds_all.append(out_tags[: len(toks)])
        return preds_all
