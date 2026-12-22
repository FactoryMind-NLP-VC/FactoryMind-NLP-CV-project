from collections import Counter
import numpy as np
from sklearn.preprocessing import LabelEncoder

try:
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
except Exception:
    class Tokenizer:  # type: ignore[no-redef]
        def __init__(self, oov_token="<OOV>", lower=True):
            self.oov_token = oov_token
            self.lower = lower
            self.word_counts = Counter()
            self.word_index = {}

        def fit_on_texts(self, texts):
            for item in texts:
                toks = item if isinstance(item, (list, tuple)) else str(item).split()
                for tok in toks:
                    w = str(tok).lower() if self.lower else str(tok)
                    self.word_counts[w] += 1
            self.word_index = {}
            idx = 1
            if self.oov_token is not None:
                self.word_index[self.oov_token] = idx
                idx += 1
            for w, _ in self.word_counts.most_common():
                if w not in self.word_index:
                    self.word_index[w] = idx
                    idx += 1

        def texts_to_sequences(self, texts):
            oov_idx = self.word_index.get(self.oov_token)
            out = []
            for item in texts:
                toks = item if isinstance(item, (list, tuple)) else str(item).split()
                seq = []
                for tok in toks:
                    w = str(tok).lower() if self.lower else str(tok)
                    if w in self.word_index:
                        seq.append(self.word_index[w])
                    elif oov_idx is not None:
                        seq.append(oov_idx)
                out.append(seq)
            return out

    def pad_sequences(sequences, maxlen=None, dtype="int32", padding="pre", truncating="pre", value=0):  # type: ignore[no-redef]
        seqs = list(sequences)
        if maxlen is None:
            maxlen = max((len(s) for s in seqs), default=0)
        arr = np.full((len(seqs), maxlen), value, dtype=dtype)
        for i, s in enumerate(seqs):
            if not s:
                continue
            trunc = s[-maxlen:] if truncating == "pre" else s[:maxlen]
            if padding == "post":
                arr[i, : len(trunc)] = trunc
            else:
                arr[i, -len(trunc) :] = trunc
        return arr

def step1_receive_tokens(token_lists, labels):
    """
    Step 1: Receive and validate lemmatized token lists from Person 2.
    """
    assert isinstance(token_lists, list), "token_lists must be a list"
    assert isinstance(labels, list),      "labels must be a list"
    assert len(token_lists) == len(labels), (
        f"Length mismatch: {len(token_lists)} token lists vs {len(labels)} labels"
    )

    non_empty = sum(1 for t in token_lists if len(t) > 0)
    empty     = len(token_lists) - non_empty
    print(f"[Step 1] Total samples received : {len(token_lists)}")
    print(f"[Step 1] Non-empty token lists  : {non_empty}")
    print(f"[Step 1] Empty token lists      : {empty}")
    print(f"[Step 1] Unique labels          : {set(labels)}")
    print(f"[Step 1] Sample tokens [0]      : {token_lists[0]}")

    return token_lists, labels

def step2_fit_and_encode(token_lists, oov_token="<OOV>"):
    """
    Step 2: Fit Keras Tokenizer and convert token lists to integer sequences.
    """
    tokenizer = Tokenizer(oov_token=oov_token)

    # Fit only on non-empty lists
    non_empty = [tl for tl in token_lists if len(tl) > 0]
    tokenizer.fit_on_texts(non_empty)

    # Convert all lists to integer sequences
    sequences = tokenizer.texts_to_sequences(token_lists)

    vocab_size = len(tokenizer.word_index) + 1  # +1 for reserved padding index 0
    print(f"[Step 2] Vocabulary size    : {vocab_size}")
    print(f"[Step 2] Total sequences    : {len(sequences)}")
    print(f"[Step 2] Sample word_index  : {dict(list(tokenizer.word_index.items())[:5])}")
    print(f"[Step 2] Sequence[0]        : {sequences[0]}")

    return tokenizer, sequences

def step3_check_empty_sequences(sequences, labels, strategy="drop"):
    """
    Step 3: Detect and handle zero-length sequences.
    """
    empty_indices = {i for i, seq in enumerate(sequences) if len(seq) == 0}
    print(f"[Step 3] Empty sequence count: {len(empty_indices)} at {sorted(list(empty_indices))}")

    if strategy == "drop" and empty_indices:
        clean_sequences = [seq for i, seq in enumerate(sequences) if i not in empty_indices]
        clean_labels    = [lab for i, lab in enumerate(labels)    if i not in empty_indices]
    else:
        clean_sequences = sequences
        clean_labels    = labels

    print(f"[Step 3] Remaining after clean: {len(clean_sequences)}")
    return clean_sequences, clean_labels

def step4_pad_sequences(sequences, maxlen=50, padding="post", truncating="post"):
    """
    Step 4: Pad sequences to fixed maxlen equal-dimension 2D numpy array.
    """
    padded = pad_sequences(
        sequences,
        maxlen=maxlen,
        padding=padding,
        truncating=truncating,
        dtype="int32"
    )
    print(f"[Step 4] Padded array shape  : {padded.shape}")
    print(f"[Step 4] Padded row 0 sample : {padded[0]}")
    return padded

def step5_encode_targets(labels):
    """
    Step 5a: Encode string target labels into integer class codes.
    """
    encoder = LabelEncoder()
    encoded = encoder.fit_transform(labels)
    print(f"[Step 5] Encoded {len(labels)} labels into {len(encoder.classes_)} classes.")
    print(f"[Step 5] Classes: {list(encoder.classes_)}")
    return encoder, encoded


def step5_decode_predictions(encoder, predicted_indices):
    """
    Step 5b: Decode model integer predictions back to human-readable strings.
    """
    decoded = list(encoder.inverse_transform(predicted_indices))
    print(f"[Step 5] Decoded predictions: {decoded}")
    return decoded
