This project represents a staged implementation of a machine learning approach to pneumonia classification. The project aims to being by leveraging a public dataset of chest X-Rays with a simple CNN, eventually building up to app that uses XAI tools to make reliable predictions and show the reasoning in them.

Dataset: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia


## Stage 1:
todo

## Stage 2: Proper evaluation and class-weighted loss
**Objective:** Measure the model beyond accuracy and test whether class-weighted loss and a validation-tuned threshold fix over-prediction of pneumonia.

**Changes**
- Class-weighted `CrossEntropyLoss` (weights NORMAL 1.94, PNEUMONIA 0.67).
- Probability outputs, ROC/AUROC, and a threshold chosen on validation to reach 95% sensitivity.

**Results (test set, n=624):**
| Model | Threshold | AUROC | Sensitivity | Specificity | Precision | Accuracy |
|---|---|---|---|---|---|---|
| Stage 1 baseline | 0.5 | n/a | 0.995 | 0.342 | 0.716 | 0.750 |
| Weighted loss | 0.5 | 0.927 | 0.995 | 0.201 | 0.675 | 0.697 |
| Weighted + tuned | 0.851 | 0.927 | 0.972 | 0.513 | 0.769 | 0.800 |

Validation AUROC was 0.993. Figures: `outputs/stage2_roc_curve.png`, `outputs/stage2_confusion_matrix.png`

**Takeaways:**
- Class weighting alone did not improve test specificity at the default threshold - class imbalance is not the main cause of the false alarms.
- The model ranks cases well (test AUROC 0.927), but its probabilities are miscalibrated on the test set.

**Next step:** Stage 3, transfer learning with a pretrained ResNet.
