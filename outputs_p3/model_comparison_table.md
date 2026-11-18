| Model                   |   Train Time (s) |   Test Accuracy |   Macro Precision |   Macro Recall |   Macro F1 |   Weighted F1 |
|:------------------------|-----------------:|----------------:|------------------:|---------------:|-----------:|--------------:|
| Linear SVM              |             0.5  |          1      |            1      |         1      |     1      |        1      |
| Multinomial Naive Bayes |             0.1  |          1      |            1      |         1      |     1      |        1      |
| Simple RNN              |             8.46 |          0.9896 |            0.9899 |         0.9896 |     0.9896 |        0.9896 |
| Bidirectional LSTM      |            37.05 |          1      |            1      |         1      |     1      |        1      |
| Bidirectional GRU       |            44.19 |          1      |            1      |         1      |     1      |        1      |