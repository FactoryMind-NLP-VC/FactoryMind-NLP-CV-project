"""
Person 2 - Text Preprocessing & Corpus Normalization (Task 3, Dataset 3: NHTSA complaints)

Input : raw NHTSA complaints file (CSV/TSV)       -> data/raw/nhtsa_complaints.csv
Output: data/processed/nhtsa_tokens.pkl           -> hand-off to Person 3 (lemmatized token lists)
        data/processed/nhtsa_tokens.csv           -> human-readable copy

Usage:
    python text_preprocessing.py --input data/raw/nhtsa_complaints.csv --text-col CDESCR
"""
import argparse
import re
from pathlib import Path

import nltk
import pandas as pd
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# ---------- NLTK resources (run once) ----------
for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4",
            "averaged_perceptron_tagger_eng"]:
    nltk.download(pkg, quiet=True)

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


# ---------- Step 1: ingest the text corpus ----------
def load_corpus(path, text_col, sep=None):
    df = pd.read_csv(path, sep=sep, engine="python", on_bad_lines="skip", encoding_errors="replace")
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' not found. Available: {list(df.columns)}")
    df = df[[text_col] + [c for c in df.columns if c != text_col]]
    df = df.rename(columns={text_col: "text"})
    df["text"] = df["text"].fillna("").astype(str)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)   # drop empty narratives
    print(f"[Step 1] Loaded {len(df):,} complaint narratives")
    return df


# ---------- Step 2: lowercase ----------
def to_lowercase(df):
    df["text_lower"] = df["text"].str.lower()
    return df


# ---------- Step 3: remove punctuation & extra spaces ----------
def remove_punct_and_spaces(text):
    text = re.sub(r"[^\w\s]", "", text)       # strip symbols / punctuation
    text = re.sub(r"\s+", " ", text)          # collapse multiple spaces / newlines / tabs
    return text.strip()                       # leading / trailing spaces


# ---------- Step 4: tokenize ----------
def tokenize(text):
    return word_tokenize(text)


# ---------- Step 5: remove stop words ----------
def remove_stopwords(tokens):
    return [t for t in tokens if t not in STOP_WORDS]


# ---------- Step 6: lemmatize (POS-aware) ----------
def get_wordnet_pos(tag):
    """Convert an NLTK POS tag (Penn Treebank) to a WordNet POS."""
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN


def lemmatize(tokens):
    tagged = pos_tag(tokens)                  # [(word, tag), ...]
    return [LEMMATIZER.lemmatize(t, get_wordnet_pos(tag)) for t, tag in tagged]


def run_pipeline(df):
    df = to_lowercase(df)
    print("[Step 2] Lowercased")

    df["text_clean"] = df["text_lower"].apply(remove_punct_and_spaces)
    print("[Step 3] Punctuation + extra spaces removed")

    df["tokens"] = df["text_clean"].apply(tokenize)
    print("[Step 4] Tokenized with word_tokenize")

    df["tokens_nostop"] = df["tokens"].apply(remove_stopwords)
    print("[Step 5] Stop words removed")

    df["tokens_lemma"] = df["tokens_nostop"].apply(lemmatize)
    print("[Step 6] Lemmatized with WordNetLemmatizer (POS-aware)")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--text-col", default="CDESCR", help="column holding the complaint narrative")
    ap.add_argument("--sep", default=None, help="separator (None = auto-detect; use '\\t' for TSV)")
    ap.add_argument("--outdir", default="data/processed")
    args = ap.parse_args()

    df = run_pipeline(load_corpus(args.input, args.text_col, args.sep))

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    df.to_pickle(out / "nhtsa_tokens.pkl")                       # keeps lists intact for Person 3
    df[["text", "text_clean", "tokens_lemma"]].to_csv(out / "nhtsa_tokens.csv", index=False)

    empty = (df["tokens_lemma"].str.len() == 0).sum()
    print(f"\nDone. {len(df):,} rows saved to {out}/  |  rows with 0 tokens after cleaning: {empty}")
    print(df[["text", "tokens_lemma"]].head(3).to_string())


if __name__ == "__main__":
    main()
