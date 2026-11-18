# Task 9 - Analytical Discussion

## 1. Speed vs. Capacity
- Training duration ranged from 40.22s (LSTM) to 258.18s (GRU). Linear SVM / Naive Bayes train on sparse n-gram term frequencies in seconds; recurrent models (RNN, LSTM, GRU) process temporal token sequences via backpropagation through time.
- Recurrent models provide sequence-order awareness at the cost of higher training and inference latency.
- Mean inference latency per unseen text (ms): Simple RNN: 2.92ms, LSTM: 29.12ms, GRU: 31.96ms

## 2. Class Imbalance Impact
- Class distribution on test set: Anxiety: 15.6%, Bipolar: 13.2%, Depression: 32.0%, Normal: 18.0%, Personality disorder: 5.6%, Stress: 15.6%
- The majority class (Depression, 32.0%) allows trivial accuracy inflation, whereas the minority class (Personality disorder, 5.6%) significantly penalizes Macro-F1 if recall on that class is low. Macro-F1 equally weights all classes regardless of support.
- Simple RNN: Accuracy-MacroF1 gap = +0.0061; LSTM: Accuracy-MacroF1 gap = +0.0572; GRU: Accuracy-MacroF1 gap = +0.0781.

## 3. Common Classification Errors
- **Simple RNN** top confusions (true -> predicted): Depression -> Anxiety (22); Depression -> Normal (20); Depression -> Stress (12)
- **LSTM** top confusions (true -> predicted): Depression -> Bipolar (55); Normal -> Bipolar (34); Anxiety -> Bipolar (24)
- **GRU** top confusions (true -> predicted): Depression -> Normal (64); Stress -> Normal (35); Anxiety -> Normal (30)
- Common overlap occurs between semantically and emotionally similar categories (e.g. Stress, Anxiety, and Depression).

## Best Model Selection
- **Simple RNN** is the winning architecture with highest Macro-F1 (0.1579; Accuracy 0.1640, Weighted F1 0.1672). Selection is justified based on balanced minority-class recall and overall robust Macro-F1.