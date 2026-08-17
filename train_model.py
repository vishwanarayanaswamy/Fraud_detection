"""
train_model.py

Train Random Forest model for Credit Card Fraud Detection
and save evaluation figures as PDF.
"""

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# ======================================================
# Project Paths
# ======================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "creditcard.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "fraud_model.pkl")

print("="*60)
print("PROJECT DIRECTORY")
print(BASE_DIR)
print("="*60)

# ======================================================
# Load Dataset
# ======================================================

print("\nLoading Dataset...")

df = pd.read_csv(DATA_PATH)

print(f"Dataset Shape : {df.shape}")
print(f"Fraud Cases   : {df['Class'].sum()}")
print(f"Normal Cases  : {len(df)-df['Class'].sum()}")

# ======================================================
# Split Dataset
# ======================================================

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# ======================================================
# Train Model
# ======================================================

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Training Completed Successfully!")

# ======================================================
# Predictions
# ======================================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

# ======================================================
# Metrics
# ======================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

print("\n"+"="*60)
print("MODEL EVALUATION")
print("="*60)

print(f"Accuracy : {accuracy:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall   : {recall:.6f}")
print(f"F1 Score : {f1:.6f}")
print(f"ROC-AUC  : {roc_auc:.6f}")

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# ======================================================
# Confusion Matrix
# ======================================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix")
print(cm)

fig, ax = plt.subplots(figsize=(7,6))

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal","Fraud"]
)

disp.plot(ax=ax, cmap="Blues", colorbar=True)

plt.title("Confusion Matrix")
plt.tight_layout()

conf_path = os.path.join(RESULTS_DIR, "confusion_matrix.pdf")

plt.savefig(conf_path, format="pdf")

plt.close(fig)

print("\nSaved:", conf_path)

# ======================================================
# ROC Curve
# ======================================================

fig, ax = plt.subplots(figsize=(7,6))

RocCurveDisplay.from_predictions(
    y_test,
    y_prob,
    ax=ax
)

plt.title("ROC Curve")
plt.grid(True)
plt.tight_layout()

roc_path = os.path.join(RESULTS_DIR, "roc_curve.pdf")

plt.savefig(roc_path, format="pdf")

plt.close(fig)

print("Saved:", roc_path)

# ======================================================
# Feature Importance
# ======================================================

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Features\n")
print(importance.head(10))

fig, ax = plt.subplots(figsize=(10,6))

ax.barh(
    importance.head(10)["Feature"],
    importance.head(10)["Importance"]
)

ax.invert_yaxis()

plt.title("Top 10 Feature Importance")

plt.tight_layout()

feature_path = os.path.join(
    RESULTS_DIR,
    "feature_importance.pdf"
)

plt.savefig(feature_path, format="pdf")

plt.close(fig)

print("Saved:", feature_path)

# ======================================================
# Save Model
# ======================================================

joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully")
print(MODEL_PATH)

print("\nGenerated Files")

print("-----------------------------------")
print("✓ confusion_matrix.pdf")
print("✓ roc_curve.pdf")
print("✓ feature_importance.pdf")
print("✓ fraud_model.pkl")
print("-----------------------------------")

print("\nTraining Completed Successfully!")