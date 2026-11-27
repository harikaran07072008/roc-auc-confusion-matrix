# Confusion Matrix, ROC & AUC in Machine Learning

Binary classification evaluation in Python using `scikit-learn` and `matplotlib` on the Breast Cancer Wisconsin dataset.

## Files
- `evaluate_classifier.py` — Trains a Logistic Regression classifier, prints the confusion matrix and classification report, computes ROC/AUC (`0.9954`), and tests threshold tuning (`0.3`, `0.5`, `0.7`, and Youden's J).
- `compare_models.py` — Compares ROC curves and AUC scores across Logistic Regression, Random Forest, and Decision Tree.

## Output
![Confusion Matrix and ROC Curve](confusion_matrix_roc.png)

## How to Run
```bash
pip install scikit-learn matplotlib numpy
python evaluate_classifier.py
python compare_models.py
```
