import pandas as pd,re,os
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# -- STEP 1: Ingest NHTSA Text Corpus ----------------------
df = pd.read_csv("data/raw/nhtsa_complaints.csv", low_memory=False)

print(f"Loaded: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Columns: {df.columns.tolist()}")

NARRATIVE_COL = "cdescr"   # <- update to match your column name if different

text_series = df[NARRATIVE_COL].astype(str)
text_series = text_series[text_series.str.strip().str.lower() != "nan"].reset_index(drop=True)

print(f"Non-null complaints extracted: {len(text_series):,}")
print(f"Sample (raw):\n{text_series.iloc[0][:300]}")

# -- STEP 2: Convert to Lowercase --------------------------
text_lower = text_series.str.lower()

print(f"Lowercase sample:\n{text_lower.iloc[0][:300]}")

# -- STEP 3: Remove Punctuation & Extra Whitespace ---------
def clean_text(text: str) -> str:
    text = re.sub(r"[^\w\s]", "", text)   # remove . , ! ? " ' - etc.
    text = re.sub(r"\s+", " ", text)       # collapse multiple spaces to one
    return text.strip()                     # remove leading/trailing spaces

text_clean = text_lower.apply(clean_text)

print(f"Cleaned sample:\n{text_clean.iloc[0][:300]}")

# -- STEP 4: Tokenize with word_tokenize -------------------
tokenized = text_clean.apply(word_tokenize)

print(f"Token sample (first 15 tokens):\n{tokenized.iloc[0][:15]}")
print(f"Type check: {type(tokenized.iloc[0])}")

# -- STEP 5: Remove Stop Words -----------------------------
STOP_WORDS = set(stopwords.words("english"))

def remove_stopwords(tokens: list) -> list:
    return [w for w in tokens if w not in STOP_WORDS]

tokens_no_stop = tokenized.apply(remove_stopwords)

before = tokenized.apply(len).sum()
after  = tokens_no_stop.apply(len).sum()
pct    = (1 - after / before) * 100
print(f"Stop words removed : {before - after:,} ({pct:.1f}% reduction)")
print(f"Sample: {tokens_no_stop.iloc[0][:15]}")

# -- STEP 6: Lemmatize with WordNetLemmatizer --------------
lemmatizer = WordNetLemmatizer()

def lemmatize_tokens(tokens: list) -> list:
    return [lemmatizer.lemmatize(w) for w in tokens]

tokens_lemmatized = tokens_no_stop.apply(lemmatize_tokens)

print(f"Lemmatized sample (first 15):\n{tokens_lemmatized.iloc[0][:15]}")


# -- OUTPUT: Save Preprocessed CSV for Person 3 ------------
preprocessed_df = pd.DataFrame({
    "original_text"         : text_series,
    "cleaned_text"          : text_clean,
    "tokens_lemmatized_str" : tokens_lemmatized.apply(lambda toks: " ".join(toks))
})

os.makedirs("data/processed", exist_ok=True)
OUT_PATH = "data/processed/nhtsa_preprocessed.csv"
preprocessed_df.to_csv(OUT_PATH, index=False)

print(f"\n{'='*60}")
print(f"  Task 3 COMPLETE")
print(f"  Rows saved  : {preprocessed_df.shape[0]:,}")
print(f"  Output file : {OUT_PATH}")
print(f"  -> Hand off nhtsa_preprocessed.csv to Person 3 (Task 4)")
print(f"{'='*60}")
