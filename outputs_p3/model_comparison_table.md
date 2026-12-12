| Model                   |   Train Time (s) |   Test Accuracy |   Macro Precision |   Macro Recall |   Macro F1 |   Weighted F1 |
|:------------------------|-----------------:|----------------:|------------------:|---------------:|-----------:|--------------:|
| Linear SVM              |             0.5  |          1      |            1      |         1      |     1      |        1      |
| Multinomial Naive Bayes |             0.1  |          1      |            1      |         1      |     1      |        1      |
| Simple RNN              |             6.57 |          0.9896 |            0.9899 |         0.9896 |     0.9896 |        0.9896 |
| Bidirectional LSTM      |            32.84 |          1      |            1      |         1      |     1      |        1      |
| Bidirectional GRU       |            57.22 |          1      |            1      |         1      |     1      |        1      |