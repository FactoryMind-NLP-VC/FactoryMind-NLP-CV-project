import sys
import pathlib

# 1. Add project root to sys.path so we can import from src/
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# 2. Import your Step 1 function
from src.sequencing.sequence_engine import step1_receive_tokens

# 3. Test Step 1
def test_step1():
    token_lists = [
        ["brake", "fail", "vehicle"],   # normal
        ["engine", "smoke"],             # normal
        [],                              # empty (stop-word stripped)
        ["tire", "blow", "sudden"]       # normal
    ]
    labels = ["BRAKES", "ENGINE", "TIRES", "TIRES"]

    result_tokens, result_labels = step1_receive_tokens(token_lists, labels)

    assert result_tokens == token_lists          # unchanged
    assert result_labels == labels               # unchanged
    assert len(result_tokens) == 4
    print(">>> TEST STEP 1 PASSED! <<<")


# Import Step 2 function
from src.sequencing.sequence_engine import step2_fit_and_encode

def test_step2():
    token_lists = [
        ["brake", "fail", "vehicle"],
        ["brake", "fire", "engine"],
        [],
        ["tire", "blow"]
    ]

    tokenizer, sequences = step2_fit_and_encode(token_lists)

    assert "brake" in tokenizer.word_index
    assert len(sequences) == 4
    assert sequences[2] == []
    assert all(isinstance(i, int) for i in sequences[0])
    print(">>> TEST STEP 2 PASSED! <<<\n")
# Import Step 3 function
from src.sequencing.sequence_engine import step3_check_empty_sequences

def test_step3():
    sequences = [[2, 3, 4], [], [5, 6], []]
    labels    = ["BRAKES", "ENGINE", "TIRES", "AIRBAGS"]

    clean_seq, clean_lab = step3_check_empty_sequences(sequences, labels, strategy="drop")

    assert len(clean_seq) == 2
    assert [] not in clean_seq
    assert clean_lab == ["BRAKES", "TIRES"]
    print(">>> TEST STEP 3 PASSED! <<<\n")

# Import Step 4 function
import numpy as np
from src.sequencing.sequence_engine import step4_pad_sequences

def test_step4():
    sequences = [[1, 2], [3, 4, 5, 6]]
    padded = step4_pad_sequences(sequences, maxlen=3, padding="post", truncating="post")

    assert padded.shape == (2, 3)
    assert np.array_equal(padded[0], np.array([1, 2, 0]))  # post padding adds zero
    assert np.array_equal(padded[1], np.array([3, 4, 5]))  # post truncation cuts length
    print(">>> TEST STEP 4 PASSED! <<<\n")

# Import Step 5 functions
from src.sequencing.sequence_engine import step5_encode_targets, step5_decode_predictions

def test_step5():
    raw_labels = ["BRAKES", "ENGINE", "BRAKES", "TIRES"]
    encoder, encoded = step5_encode_targets(raw_labels)

    assert len(encoded) == 4
    # Test roundtrip decoding
    decoded = step5_decode_predictions(encoder, encoded)
    assert decoded == raw_labels
    print(">>> TEST STEP 5 PASSED! <<<\n")


test_step1()
test_step2()
test_step3()
test_step4()
test_step5()
