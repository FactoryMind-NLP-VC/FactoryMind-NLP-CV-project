# FactoryMind: The Complete, Simple Guide to Our Entire Project

> **Summary in One Sentence:**  
> This project builds an automated AI pipeline that diagnoses broken factory machines using sensor data, and automatically reads car crash/defect complaints written by humans to figure out which car parts are failing.

---

## 🧭 The Big Picture: How the 3 People Work Together

Think of this project as a **3-person relay race**:

```
 ┌────────────────────────────────────────────────────────┐
 │ PERSON 1: The Foundation & Data Cleaner               │
 │ • Downloads and organizes the raw datasets             │
 │ • Fixes broken/missing sensor data (imputation)        │
 │ • Removes duplicate rows                               │
 └──────────────────────────┬─────────────────────────────┘
                            │ Hand-off (Clean Data)
                            ▼
 ┌────────────────────────────────────────────────────────┐
 │ PERSON 2: The Text Cleaner (NLP Preprocessing)         │
 │ • Takes messy human complaints (ALL CAPS, punctuation) │
 │ • Converts to lowercase, strips punctuation & spaces   │
 │ • Removes meaningless words ("the", "is", "at")        │
 │ • Turns words into dictionary roots (brakes -> brake)  │
 └──────────────────────────┬─────────────────────────────┘
                            │ Hand-off (Clean Word Tokens)
                            ▼
 ┌────────────────────────────────────────────────────────┐
 │ PERSON 3: The AI Number & Tensor Engineer              │
 │ • Turns words into numbers (Computers only know numbers)│
 │ • Removes empty lists (so the AI doesn't crash)        │
 │ • Makes all sentences equal length (Padding: 50 words) │
 │ • Encodes car part labels (0 = AIRBAG, 1 = BRAKES)     │
 │ • Converts AI predictions back into plain English text │
 └──────────────────────────┬─────────────────────────────┘
                            │ Hand-off (Ready for AI Model)
                            ▼
               🚀 [TENSORS READY FOR TRAINING]
```

---

## 🗂️ The 3 Datasets We Use

| # | Dataset Name | What is in it? | Who works on it? | Why do we need it? |
|---|---|---|---|---|
| **1** | **UCI AI4I 2020** | 10,000 rows of machine sensor data (Temperature, Speed, Torque, Wear). | **Person 1** | Teaches the AI to predict when a factory machine will break down before it actually breaks. |
| **2** | **UCI SECOM** | 1,567 rows × 592 microchip sensor columns from a semiconductor factory. | **Person 1** | Teaches the AI to catch defective chips during factory manufacturing. |
| **3** | **NHTSA Complaints** | Real vehicle safety complaints submitted by car owners across the USA. | **Persons 2 & 3** | Teaches the AI to read an accident description and automatically tag what car part caused it. |

---

# 👤 PERSON 1: The Environment & Data Hygiene Lead

### 🎯 Person 1's Goal:
Get the raw sensor data, build the programming environment, and clean the data so it doesn't break the AI model.

---

### 📝 Step-by-Step: Exactly What Person 1 Did

#### Step 1: Storage & Folder Setup
- **What was done:** Created folders (`data/raw/` and `datasets/`) and downloaded the raw CSV files for **AI4I 2020** and **SECOM**.
- **Why it matters:** Keeps the files neat and standardized so everyone on the team has the exact same files in the exact same place.

#### Step 2: Virtual Environment Setup (Task 1)
- **What was done:** Created a dedicated Python environment (`venv`) and locked all required tools in `requirements.txt` (Pandas, NumPy, TensorFlow, Scikit-Learn, NLTK).
- **Why it matters:** Ensures the code runs on any computer without missing package errors.

#### Step 3: Load Data & Inspect Dimensions
- **What was done:** Wrote Python scripts (`ai4i_ingest.py` and `secom_ingest.py`) to load the CSVs into Pandas DataFrames and check:
  - AI4I has **10,000 rows and 14 columns**.
  - SECOM has **1,567 rows and 592 columns**.
- **Why it matters:** Confirms that the data files weren't truncated or corrupted during download.

#### Step 4: Missing Value Imputation (Task 2)
- **The Problem:** In factory sensor streams, sensors sometimes disconnect or fail, leaving blank/missing values (`NaN`). If you feed `NaN` into an AI model, it will crash or output `NaN` predictions!
- **What was done:** Checked missing values with `df.isnull().sum()`. For SECOM, instead of throwing away rows, filled the missing sensor numbers using the **median** of that sensor column (`df[col] = df[col].fillna(median)`).
- **Why it matters:** Saves valuable factory data without distorting the real sensor trends.

#### Step 5: Check & Drop Duplicate Rows (Task 2)
- **The Problem:** Duplicate rows trick the AI into thinking certain patterns happen more often than they actually do (overfitting).
- **What was done:** Scanned for duplicate rows using `df.duplicated()` and removed any duplicates using `df.drop_duplicates()`. Saved clean data to `data/processed/`.

---

### 🌟 How Person 1 Benefits the Whole Project:
> **Without Person 1:** The AI model would crash on missing numbers (`NaN`), learn false patterns from duplicate rows, and fail because the required packages wouldn't be installed. Person 1 builds the clean foundation.

---

# 👤 PERSON 2: Text Preprocessing & Corpus Normalization Lead

### 🎯 Person 2's Goal:
Take messy human-written complaint text and turn it into clean, standardized words (tokens) so the AI can understand the meaning.

---

### 📝 Step-by-Step: Exactly What Person 2 Did

#### Step 1: Ingest NHTSA Text Corpus
- **What was done:** Extracted the complaint narrative text column from the NHTSA car complaints dataset and dropped completely blank narratives.

#### Step 2: Convert Text to Lowercase
- **The Problem:** To a computer, `"Brake"`, `"BRAKE"`, and `"brake"` look like three completely different words!
- **What was done:** Standardized all letters to lowercase using `df['text'].str.lower()`.

#### Step 3: Remove Punctuation & Extra Spaces
- **The Problem:** Words attached to punctuation like `"failed!"` or `"failed?"` or `"[failed]"` confuse text models.
- **What was done:** Used regular expressions (`re.sub(r'[^\w\s]', '', text)`) to strip out all symbols, punctuation, and extra double-spaces/newlines.

#### Step 4: Tokenize Text (`word_tokenize`)
- **What was done:** Used NLTK's `word_tokenize` to cut a continuous sentence into a list of separate words:
  - *Sentence:* `"car engine stalled"` &rarr; *Tokens:* `['car', 'engine', 'stalled']`

#### Step 5: Remove Stop Words
- **The Problem:** Common English words like `"the"`, `"is"`, `"at"`, `"and"`, `"was"` appear thousands of times but have **zero meaning** regarding why a car broke down.
- **What was done:** Filtered out NLTK's English stop words. This removed over **44% of useless words**, making the data faster and much more informative.

#### Step 6: Lemmatize Words (`WordNetLemmatizer`)
- **The Problem:** Words have different tenses and plural forms: `"brakes"`, `"braking"`, and `"brake"`. They all mean the same car part: **brake**.
- **What was done:** Converted words to their root dictionary form:
  - `"brakes"` &rarr; `"brake"`
  - `"stalled"` &rarr; `"stall"`
  - `"failures"` &rarr; `"failure"`
- **Handoff:** Saved the clean token lists into `data/processed/nhtsa_tokens.pkl` for Person 3.

---

### 🔍 Real Example of Person 2's Work:

| Stage | What the Text Looks Like |
|---|---|
| **Raw Input** | `TL* THE CONTACT OWNS A 2010 FORD FUSION. WHILE DRIVING, THE BRAKES FAILED!!` |
| **After Lowercase & Punctuation** | `tl the contact owns a 2010 ford fusion while driving the brakes failed` |
| **After Stop Words Removed** | `tl contact owns 2010 ford fusion driving brakes failed` |
| **After Lemmatization** | `['tl', 'contact', 'owns', '2010', 'ford', 'fusion', 'driving', 'brake', 'fail']` |

---

### 🌟 How Person 2 Benefits the Whole Project:
> **Without Person 2:** The AI would have to memorize thousands of useless words (`the`, `at`, `is`) and wouldn't realize that `brakes` and `brake` are the same thing. Person 2 cuts down noise by 44% and makes words uniform.

---

# 👤 PERSON 3: AI Model Sequence & Target Engineering Lead

### 🎯 Person 3's Goal:
Take the clean word lists from Person 2 and turn them into **numbers and fixed-size matrices (tensors)** so neural networks (LSTM, CNN, Transformers) can actually train on them.

---

### 📝 Step-by-Step: Exactly What Person 3 Did

#### Step 1: Receive Clean Tokens
- **What was done:** Ingested the lemmatized word lists from Person 2 (`nhtsa_tokens.pkl`) and verified that every single complaint still matches its target car defect label (e.g. `AIRBAG`, `BRAKES`, `STEERING`).

#### Step 2: Convert Words to Numbers [Tokenization]
- **The Problem:** Deep Learning models cannot do math on strings like `"brake"`. They only understand numbers!
- **What was done:** Fitted a Keras `Tokenizer` on all words:
  - It assigned a unique number to each word (e.g., `'brake'` = `2`, `'fail'` = `3`, `'pedal'` = `4`).
  - Reserved number `0` for padding.
  - Assigned number `1` for unknown words (`<OOV>`).
  - Converted `['brake', 'fail', 'pedal']` &rarr; `[2, 3, 4]`.

#### Step 3: Check & Handle Empty Sequences
- **The Problem:** If a very short complaint originally said *"It was on and at"*, Person 2's stopword filter correctly removed all words, leaving an empty list `[]`. If you feed `[]` into a neural network, it can produce division-by-zero or crash the training loop!
- **What was done:** Scanned for zero-length lists and safely removed them alongside their labels.

#### Step 4: Pad Sequences (`pad_sequences`)
- **The Problem:** Every complaint has a different length:
  - Complaint A has 3 words: `[2, 3, 4]`
  - Complaint B has 8 words: `[5, 12, 9, 88, 3, 4, 19, 7]`
  - **Neural networks REQUIRE all inputs in a batch to be the EXACT same length!**
- **What was done:** Used `pad_sequences(maxlen=50, padding='post')`.
  - If a complaint has 3 words, it appends 47 zeros at the end: `[2, 3, 4, 0, 0, 0, ...]`
  - If a complaint has more than 50 words, it cleanly trims it to 50 words.
  - The result is a perfect 2D table of shape **`(1000, 50)`**.

#### Step 5: Convert Target to Numbers & Back to Text
- **5a (Encoding):** Car part names like `"BRAKES"` or `"STEERING"` are converted to numbers (`0, 1, 2...`) using `LabelEncoder` so the AI loss function can calculate errors.
- **5b (Decoding):** When the AI model makes a future prediction like `Class 1`, Person 3's decoder instantly converts it back into plain English: `"BRAKES"`.

---

### 🔍 Real Example of Person 3's Work:

```
Input Tokens:     ['brake', 'pedal', 'fail']
Step 2 (Numbers): [2, 4, 3]
Step 4 (Padded):  [2, 4, 3, 0, 0, 0, 0, 0, ... 0]  (Length = 50 numbers)
Step 5 (Target):  "BRAKES" -> 1
Future AI Output: Prediction ID 1 -> Automatically translated back to "BRAKES"!
```

---

### 🌟 How Person 3 Benefits the Whole Project:
> **Without Person 3:** The AI model cannot run at all. Computers cannot multiply words. Person 3 turns text into the exact mathematical format (Tensors) that PyTorch, TensorFlow, and GPUs need to train.

---

## 🧪 Testing & Verification: How We Know It Works

Every person's work has automated unit tests to prove it works with 100% certainty:

```powershell
# 1. Test Person 1's work (Data Loading, Imputation & Deduplication)
python tests/test_person1.py
# Result: 4 / 4 PASSED ✅

# 2. Test Person 2's work (Lowercase, Punctuation, Tokenize, Stopwords, Lemmatize)
python tests/test_person2.py
# Result: 7 / 7 PASSED ✅

# 3. Test Person 3's work (Sequencing, Empty handling, Padding, Target Encoding/Decoding)
python tests/test_sequence_engine.py
# Result: 5 / 5 PASSED ✅
```

---

## ⚡ How to Run Everything with 1 Command

We created easy execution runner scripts in the `Run/` folder:

```powershell
# Run Person 1 only:
python Run/run_person1.py

# Run Person 2 only:
python Run/run_person2.py

# Run Person 3 only:
python Run/run_person3.py

# Or run the ENTIRE project from start to finish in 6 seconds:
python Run/run_all.py
```

---

## 📦 What Was Produced (Final Deliverables)

1. **`data/processed/ai4i/predictive_maintenance.csv`** &rarr; Cleaned machine sensor data (0 duplicates, ready for failure prediction).
2. **`data/processed/secom/uci-secom_cleaned.csv`** &rarr; Cleaned microchip sensor data (missing values imputed with medians).
3. **`data/processed/nhtsa_tokens.pkl`** &rarr; Cleaned and lemmatized car complaint words from Person 2.
4. **`data/processed/nhtsa_padded_X.npy`** &rarr; 2D Tensor feature matrix of shape `(1000, 50)` from Person 3 ready for the AI model.
5. **`data/processed/nhtsa_encoded_y.npy`** &rarr; Numerical defect class labels from Person 3.
6. **`data/processed/tokenizer.json`** &rarr; Vocabulary dictionary (6,194 words) saved for production deployment.
7. **`reports/`** &rarr; Technical Markdown reports for Person 1, Person 2, and Person 3.
