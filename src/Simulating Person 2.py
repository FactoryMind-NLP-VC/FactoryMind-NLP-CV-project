import numpy as np

def get_simulated_person2_tokens(n_samples=100, seed=42):
    """
    Temporary mock representing Person 2's lemmatized token output.
    """
    rng = np.random.default_rng(seed)
    vocab = [
        "brake", "fail", "pedal", "stiff", "engine", "stall", "highway",
        "airbag", "deploy", "sensor", "light", "steering", "lock", "wheel",
        "transmission", "slip", "gear", "fuel", "leak", "fire", "smoke"
    ]
    labels_pool = ["BRAKES", "ENGINE", "AIR_BAGS", "STEERING", "POWER_TRAIN"]

    mock_tokens = []
    mock_labels = []

    for i in range(n_samples):
        # Introduce ~5% empty sequences to simulate stopword-stripped complaints
        if rng.random() < 0.05:
            mock_tokens.append([])
        else:
            length = int(rng.integers(3, 15))
            sample_words = rng.choice(vocab, size=length, replace=True).tolist()
            mock_tokens.append(sample_words)
        
        mock_labels.append(str(rng.choice(labels_pool)))

    return mock_tokens, mock_labels


# --- Execution Block ---
if __name__ == "__main__":
    tokens, labels = get_simulated_person2_tokens(n_samples=5)
    
    print("=" * 40)
    print("--- Simulating Person 2 Output ---")
    print("=" * 40)
    
    for i in range(len(tokens)):
        print(f"Sample {i+1}:")
        print(f"  Tokens: {tokens[i]}")
        print(f"  Label : {labels[i]}")
        print("-" * 30)