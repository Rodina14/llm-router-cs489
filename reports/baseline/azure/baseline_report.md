# Baseline V1 - TF-IDF + Logistic Regression

## 1. Experiment Objective

Reproduce the traditional routing baseline on Microsoft
Azure and evaluate its routing accuracy, answer quality
and latency efficiency.

## 2. Cloud Environment

- Provider: Microsoft Azure
- Environment: Azure Cloud Shell
- Storage: Azure Blob Storage
- Dedicated VM: None
- Python: 3.12.16
- Scikit-learn: 1.10.0

## 3. Methodology

- Feature extraction: TF-IDF
- N-gram range: (1, 2)
- Maximum features: 10000
- Actual features: 5827
- Classifier: Logistic Regression
- Solver: lbfgs
- C: 1.0
- Threshold: 0.5
- Training samples: 900
- Validation samples: 300
- Test samples: 300
- Training time: 0.1582s

The router predicts whether the large model is needed
to correct an answer that the small model gets wrong.

Only question text is used as the input feature.

## 4. Router Classification Results

| Metric | Training | Validation | Test |
|---|---:|---:|---:|
| Accuracy | 82.89% | 55.67% | 58.00% |
| Balanced accuracy | 78.63% | 48.33% | 50.68% |
| Macro F1 | 0.8019 | 0.4215 | 0.4497 |
| Large-model precision | 98.57% | 33.33% | 43.75% |
| Large-model recall | 57.82% | 9.02% | 11.48% |
| ROC-AUC | 0.9849 | 0.5270 | 0.5555 |

Training-validation accuracy gap:
27.22 percentage points.

## 5. Test Confusion Matrix

| Actual / Predicted | Small | Large |
|---|---:|---:|
| Small | 160 | 18 |
| Large | 108 | 14 |

The router misses 88.52% of the questions
where the large model would correct the small model.

## 6. Test Routing Policy Comparison

| Policy | Answer accuracy | Estimated latency (s) | Large selected |
| --- | --- | --- | --- |
| Always small | 46.00% | 0.4690 | 0.00% |
| Always large | 84.00% | 1.3773 | 100.00% |
| Baseline V1 router | 50.67% | 0.4902 | 10.67% |
| Oracle (true labels) | 86.67% | 0.8290 | 40.67% |

## 7. Latency Results

- Azure mean router latency:
  0.8789 ms
- Azure median router latency:
  0.8458 ms
- Azure P95 router latency:
  1.0355 ms
- Estimated latency reduction versus Always Large:
  64.41%

## 8. Results by Task

| Task | Samples | Always Small | Baseline V1 | Always Large | Large selected |
| --- | --- | --- | --- | --- | --- |
| General Knowledge | 100 | 43.0% | 53.0% | 83.0% | 21.0% |
| Mathematics | 100 | 54.0% | 54.0% | 86.0% | 0.0% |
| Science | 100 | 41.0% | 45.0% | 83.0% | 11.0% |

## 9. Accuracy-Latency Trade-off

Compared with Always Small:

- Answer accuracy improvement:
  4.67 percentage points.
- Estimated latency difference:
  21.20 ms.

Compared with Always Large:

- Answer accuracy loss:
  33.33 percentage points.
- Estimated latency reduction:
  64.41%.

## 10. Research Findings

- The traditional router is computationally lightweight.
- The training-validation gap suggests overfitting.
- Large-model recall is low.
- The router favors the small model.
- Answer quality improves only modestly over Always Small.
- The baseline sacrifices substantial answer accuracy
  compared with Always Large.
- These weaknesses motivate an improved routing approach.

## 11. Research Limitations

- LLM inference latency was previously recorded locally.
- Router latency was measured on Azure Cloud Shell.
- System latency is a hybrid estimate, not a measured
  Azure end-to-end inference latency.
- Router latency was measured in one session using
  sequential predictions, not concurrent production traffic.
- Monetary inference cost was not evaluated.
- The oracle uses known correctness outcomes and is
  not a deployable routing policy.
- No hyperparameters were optimized using the test set.

## 12. Figures

### Test Confusion Matrix

![Confusion Matrix](confusion_matrix_test.png)

### Policy Comparison

![Policy Comparison](policy_comparison_test.png)

### Accuracy-Latency Trade-off

![Accuracy Latency](accuracy_vs_latency_test.png)

### Probability Distribution

![Probability Distribution](probability_distribution_test.png)

### Per-Task Accuracy

![Per Task](per_task_accuracy_test.png)

## 13. Conclusion

Baseline V1 provides a reproducible traditional routing
reference with very low router execution overhead, but
limited generalization and insufficient large-model recall.

The baseline is preserved unchanged for comparison
with the proposed contribution.
