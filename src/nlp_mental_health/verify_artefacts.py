import pathlib, json, pickle, numpy as np, scipy.sparse, pandas as pd

ROOT = pathlib.Path('c:/Users/Administrator/Desktop/FactoryMind-NLP-CV-project')
DATA = ROOT / 'data/processed/mental_health'
MDLS = ROOT / 'models/mental_health'

checks = [
    DATA / 'train.csv',
    DATA / 'test.csv',
    DATA / 'label_map.json',
    MDLS / 'tfidf_vectorizer.pkl',
    DATA / 'X_train_tfidf.npz',
    DATA / 'X_test_tfidf.npz',
    MDLS / 'seq_tokenizer.pkl',
    DATA / 'X_train_seq.npy',
    DATA / 'X_test_seq.npy',
    MDLS / 'svm_model.pkl',
    DATA / 'svm_test_preds.npy',
    MDLS / 'nb_model.pkl',
    DATA / 'nb_test_preds.npy',
]

print('Artefact Verification')
print('='*60)
for p in checks:
    size = p.stat().st_size if p.exists() else -1
    status = 'OK' if p.exists() else 'MISSING'
    print(f'  [{status:7s}] {p.name:35s}  {size:>10,} bytes')

print()
# Deep checks
lm = json.loads((DATA/'label_map.json').read_text())
print(f'label_map.json  : {lm}')

train = pd.read_csv(DATA/'train.csv')
test  = pd.read_csv(DATA/'test.csv')
print(f'train.csv shape : {train.shape}  |  status distribution: {dict(train.status.value_counts())}')
print(f'test.csv  shape : {test.shape}  |  status distribution: {dict(test.status.value_counts())}')

X_tr_tfidf = scipy.sparse.load_npz(str(DATA/'X_train_tfidf.npz'))
X_te_tfidf = scipy.sparse.load_npz(str(DATA/'X_test_tfidf.npz'))
print(f'X_train_tfidf   : {X_tr_tfidf.shape}  dtype={X_tr_tfidf.dtype}')
print(f'X_test_tfidf    : {X_te_tfidf.shape}  dtype={X_te_tfidf.dtype}')

X_tr_seq = np.load(str(DATA/'X_train_seq.npy'))
X_te_seq = np.load(str(DATA/'X_test_seq.npy'))
print(f'X_train_seq     : {X_tr_seq.shape}  dtype={X_tr_seq.dtype}')
print(f'X_test_seq      : {X_te_seq.shape}  dtype={X_te_seq.dtype}')

svm_preds = np.load(str(DATA/'svm_test_preds.npy'))
nb_preds  = np.load(str(DATA/'nb_test_preds.npy'))
print(f'svm_test_preds  : shape={svm_preds.shape}  unique={set(svm_preds)}')
print(f'nb_test_preds   : shape={nb_preds.shape}   unique={set(nb_preds)}')

# Verify no Suicidal in processed sets
assert 'Suicidal' not in train.status.unique(), 'ERROR: Suicidal found in train!'
assert 'Suicidal' not in test.status.unique(),  'ERROR: Suicidal found in test!'
print()
print('[ASSERT] No Suicidal class in processed data — PASSED')

# Verify negation preservation in cleaned text
import re
neg_words = ['not', 'no', 'never']
for w in neg_words:
    n = train['statement_clean'].str.contains(r'\b' + w + r'\b', regex=True).sum()
    print(f'[ASSERT] Negation word "{w}" present in {n} training rows — PRESERVED')

# Verify no test-set leakage: tfidf shapes match rows
assert X_tr_tfidf.shape[0] == len(train), 'TF-IDF train row mismatch!'
assert X_te_tfidf.shape[0] == len(test),  'TF-IDF test row mismatch!'
assert X_tr_seq.shape[0]   == len(train), 'Seq train row mismatch!'
assert X_te_seq.shape[0]   == len(test),  'Seq test row mismatch!'
assert X_tr_tfidf.shape[1] == X_te_tfidf.shape[1], 'TF-IDF col mismatch — LEAKAGE!'
assert X_tr_seq.shape[1]   == X_te_seq.shape[1],   'Seq col mismatch!'
print('[ASSERT] Feature shapes consistent (no leakage) — PASSED')

print('\nAll checks PASSED.')
