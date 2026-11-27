import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    auc,
    classification_report,
    confusion_matrix,
    roc_curve,
)
from sklearn.model_selection import train_test_split

# 1. Load a binary classification dataset
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Split into train (80%) and test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Train a binary classifier
model = LogisticRegression(max_iter=10000)
model.fit(X_train, y_train)

# 4. Get hard class predictions (default threshold = 0.5) and probabilities
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]  # Probability of class 1

# 5. Confusion Matrix & Classification Report
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print("Confusion Matrix:\n", cm)
print(f"TN={tn}, FP={fp}, FN={fn}, TP={tp}")
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=data.target_names))

# 6. ROC Curve & AUC
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)
print(f"ROC AUC: {roc_auc:.4f}")

# 7. Threshold tuning comparison
print("\n--- Threshold Experiment ---")
for thresh in [0.3, 0.5, 0.7]:
    custom_pred = (y_prob >= thresh).astype(int)
    t_tn, t_fp, t_fn, t_tp = confusion_matrix(y_test, custom_pred).ravel()
    print(f"Threshold {thresh}: TP={t_tp}, FP={t_fp}, FN={t_fn}, TN={t_tn}")

best_idx = np.argmax(tpr - fpr)
print(f"Optimal threshold (Youden's J): {thresholds[best_idx]:.3f}")

# 8. Plot Confusion Matrix and ROC Curve side by side
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=data.target_names)
disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
axes[0].set_title("Confusion Matrix (Threshold = 0.5)")

axes[1].plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {roc_auc:.3f})")
axes[1].plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--", label="Random (AUC = 0.500)")
axes[1].set_xlim([0.0, 1.0])
axes[1].set_ylim([0.0, 1.05])
axes[1].set_xlabel("False Positive Rate (FPR)")
axes[1].set_ylabel("True Positive Rate (TPR / Recall)")
axes[1].set_title("Receiver Operating Characteristic (ROC)")
axes[1].legend(loc="lower right")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()
