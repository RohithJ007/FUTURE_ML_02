"""
Churn Prediction System - Internship Project
Predicts customer churn probability and saves comprehensive results
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance

# Try XGBoost (optional)
try:
    from xgboost import XGBClassifier
    XGB_OK = True
except Exception:
    XGB_OK = False

print("=" * 70)
print("CUSTOMER CHURN PREDICTION SYSTEM - INTERNSHIP PROJECT")
print("=" * 70)

# =========================
# 1) Load Data
# =========================
DATA_PATH = "Churn_Modelling.csv"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)

print(f"\n[1/7] Loading dataset from {DATA_PATH}...")
df_original = pd.read_csv(DATA_PATH)
print(f"      Dataset shape: {df_original.shape[0]} rows, {df_original.shape[1]} columns")

# Keep Customer IDs for final output
customer_ids = df_original[["RowNumber", "CustomerId", "Surname"]].copy() if all(c in df_original.columns for c in ["RowNumber", "CustomerId", "Surname"]) else None

df = df_original.copy()

# Drop columns that don't help prediction
drop_cols = [c for c in ["RowNumber", "CustomerId", "Surname"] if c in df.columns]
df.drop(columns=drop_cols, inplace=True)

# Target variable
target_col = "Exited"
if target_col not in df.columns:
    raise ValueError("Target column 'Exited' not found in dataset.")

# Handle missing values
df = df.dropna().reset_index(drop=True)
print(f"      After cleaning: {df.shape[0]} rows")

# =========================
# 2) Feature Engineering
# =========================
print("\n[2/7] Feature engineering...")

# Balance to Salary Ratio
if all(c in df.columns for c in ["Balance", "EstimatedSalary"]):
    df["balance_to_salary"] = df["Balance"] / (df["EstimatedSalary"] + 1)
    print("      - Created: balance_to_salary ratio")

# Age Groups (for business insights)
if "Age" in df.columns:
    df["age_group"] = pd.cut(
        df["Age"],
        bins=[0, 25, 35, 45, 55, 65, 200],
        labels=["<=25", "26-35", "36-45", "46-55", "56-65", "65+"]
    )
    print("      - Created: age_group categories")

# =========================
# 3) Train-Test Split
# =========================
print("\n[3/7] Splitting data (80% train, 20% test)...")
X = df.drop(columns=[target_col])
y = df[target_col].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"      Train: {len(X_train)} samples | Test: {len(X_test)} samples")
print(f"      Churn rate: {y.mean():.2%} overall | {y_train.mean():.2%} train | {y_test.mean():.2%} test")

# =========================
# 4) Preprocessing Pipeline
# =========================
print("\n[4/7] Setting up preprocessing pipeline...")
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()

print(f"      Numeric features: {len(num_cols)}")
print(f"      Categorical features: {len(cat_cols)}")

preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
        ("cat", Pipeline([("ohe", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ],
    remainder="drop"
)

# =========================
# 5) Train Classification Models
# =========================
print("\n[5/7] Training classification models...")

models = {
    "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "RandomForest": RandomForestClassifier(
        n_estimators=400, random_state=42, class_weight="balanced", max_depth=None
    ),
}

if XGB_OK:
    models["XGBoost"] = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=42,
        eval_metric="logloss"
    )

def evaluate_model(name, pipe, X_test, y_test):
    """Evaluate model and return metrics"""
    probs = pipe.predict_proba(X_test)[:, 1]
    preds = (probs >= 0.5).astype(int)
    
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    
    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds, zero_division=0),
        "Recall": recall_score(y_test, preds, zero_division=0),
        "F1_Score": f1_score(y_test, preds, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probs),
        "True_Positives": int(tp),
        "False_Positives": int(fp),
        "True_Negatives": int(tn),
        "False_Negatives": int(fn)
    }
    return metrics, preds, probs

trained = {}
results = []

print(f"\n{'='*70}")
print("MODEL TRAINING TIME ANALYSIS")
print(f"{'='*70}")

total_training_start = time.time()

for name, model in models.items():
    print(f"\n      Training {name}...")
    
    # Time the training
    start_time = time.time()
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    pipe.fit(X_train, y_train)
    training_time = time.time() - start_time
    
    metrics, preds, probs = evaluate_model(name, pipe, X_test, y_test)
    metrics['Training_Time_Seconds'] = training_time
    results.append(metrics)
    trained[name] = {"pipe": pipe, "preds": preds, "probs": probs, "metrics": metrics}
    
    print(f"         -> ROC-AUC: {metrics['ROC_AUC']:.4f} | Accuracy: {metrics['Accuracy']:.4f}")
    print(f"         -> Training Time: {training_time:.2f} seconds")

total_training_time = time.time() - total_training_start

print(f"\n{'='*70}")
print(f"TOTAL TRAINING TIME: {total_training_time:.2f} seconds ({total_training_time/60:.2f} minutes)")
print(f"{'='*70}")

# Select best model based on ROC-AUC
results_df = pd.DataFrame(results).sort_values(by="ROC_AUC", ascending=False)
best_name = results_df.iloc[0]["Model"]
best = trained[best_name]

print("\n" + "=" * 70)
print("MODEL COMPARISON RESULTS")
print("=" * 70)
print(results_df.to_string(index=False))
print("\n" + "=" * 70)
print(f"BEST MODEL SELECTED: {best_name}")
print("=" * 70)
print(f"ROC-AUC:   {best['metrics']['ROC_AUC']:.4f}")
print(f"Accuracy:  {best['metrics']['Accuracy']:.4f}")
print(f"Precision: {best['metrics']['Precision']:.4f}")
print(f"Recall:    {best['metrics']['Recall']:.4f}")
print(f"F1-Score:  {best['metrics']['F1_Score']:.4f}")

# Display Confusion Matrix
print("\n" + "-" * 70)
print("CONFUSION MATRIX - " + best_name)
print("-" * 70)
tn = best['metrics']['True_Negatives']
fp = best['metrics']['False_Positives']
fn = best['metrics']['False_Negatives']
tp = best['metrics']['True_Positives']

print(f"\n                    Predicted Negative    Predicted Positive")
print(f"Actual Negative          {tn:>6}                 {fp:>6}")
print(f"Actual Positive          {fn:>6}                 {tp:>6}")
print(f"\nTrue Negatives (TN):  {tn:>6}  - Correctly predicted non-churners")
print(f"False Positives (FP): {fp:>6}  - Incorrectly predicted as churners")
print(f"False Negatives (FN): {fn:>6}  - Missed churners")
print(f"True Positives (TP):  {tp:>6}  - Correctly predicted churners")
print("-" * 70)

# =========================
# 6) Feature Importance Analysis
# =========================
print(f"\n[6/7] Computing feature importance for {best_name}...")
pipe = best["pipe"]

# Compute permutation importance
r = permutation_importance(
    pipe, X_test, y_test,
    n_repeats=10,
    random_state=42,
    scoring="roc_auc"
)

# Get feature names
n_features = len(r.importances_mean)
try:
    ohe = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["ohe"]
    ohe_names = ohe.get_feature_names_out(cat_cols) if len(cat_cols) else []
    feature_names = list(num_cols) + list(ohe_names)
    
    if len(feature_names) != n_features:
        print(f"      Note: Feature count mismatch. Using generic names.")
        feature_names = [f"feature_{i}" for i in range(n_features)]
except:
    feature_names = [f"feature_{i}" for i in range(n_features)]

# Create feature importance dataframe
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": r.importances_mean,
    "Std": r.importances_std
}).sort_values(by="Importance", ascending=False)

print(f"      Top 5 Most Important Features:")
for idx, row in importance_df.head(5).iterrows():
    print(f"         {row['Feature']}: {row['Importance']:.4f}")

# Create feature importance visualization
print(f"      Creating feature importance chart...")
fig, ax = plt.subplots(figsize=(10, 6))
top_features = importance_df.head(10)
bars = ax.barh(range(len(top_features)), top_features['Importance'], color='#3498DB', edgecolor='black')
ax.set_yticks(range(len(top_features)))
ax.set_yticklabels(top_features['Feature'])
ax.set_xlabel('Feature Importance (ROC-AUC Impact)', fontsize=12, fontweight='bold')
ax.set_title(f'Top 10 Churn Prediction Drivers - {best_name}', fontsize=14, fontweight='bold', pad=20)
ax.invert_yaxis()
ax.grid(axis='x', alpha=0.3)

# Add value labels on bars
for i, (idx, row) in enumerate(top_features.iterrows()):
    ax.text(row['Importance'] + 0.001, i, f"{row['Importance']:.4f}", 
            va='center', fontsize=9, fontweight='bold')

plt.tight_layout()
feature_chart_path = os.path.join(OUT_DIR, "feature_importance_chart.png")
plt.savefig(feature_chart_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"      Saved: {feature_chart_path}")

# Create confusion matrix visualization
print(f"      Creating confusion matrix chart...")
fig, ax = plt.subplots(figsize=(8, 6))
cm_array = np.array([[tn, fp], [fn, tp]])
im = ax.imshow(cm_array, cmap='Blues', alpha=0.7)

# Add text annotations
for i in range(2):
    for j in range(2):
        text_color = 'white' if cm_array[i, j] > cm_array.max() / 2 else 'black'
        ax.text(j, i, f'{cm_array[i, j]:,}', ha='center', va='center', 
                fontsize=24, fontweight='bold', color=text_color)

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(['Predicted\nNo Churn', 'Predicted\nChurn'], fontsize=11, fontweight='bold')
ax.set_yticklabels(['Actual\nNo Churn', 'Actual\nChurn'], fontsize=11, fontweight='bold')
ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold', labelpad=10)
ax.set_ylabel('Actual Label', fontsize=12, fontweight='bold', labelpad=10)
ax.set_title(f'Confusion Matrix - {best_name}\nTest Set Performance', fontsize=14, fontweight='bold', pad=20)

# Add colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Count', fontsize=11, fontweight='bold')

# Add metrics text
metrics_text = f"Accuracy: {best['metrics']['Accuracy']:.1%} | Precision: {best['metrics']['Precision']:.1%} | Recall: {best['metrics']['Recall']:.1%} | F1: {best['metrics']['F1_Score']:.3f}"
plt.figtext(0.5, 0.02, metrics_text, ha='center', fontsize=10, 
            bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8))

plt.tight_layout()
cm_chart_path = os.path.join(OUT_DIR, "confusion_matrix_chart.png")
plt.savefig(cm_chart_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"      Saved: {cm_chart_path}")

# =========================
# 7) Generate Predictions and Save Results
# =========================
print(f"\n[7/7] Generating predictions and saving results...")

# Predict on entire dataset
best_pipe = best["pipe"]
all_probs = best_pipe.predict_proba(X)[:, 1]
all_preds = (all_probs >= 0.5).astype(int)

# Create comprehensive predictions dataframe
predictions = df.copy()

# Add customer identifiers if available
if customer_ids is not None:
    predictions = pd.concat([customer_ids, predictions], axis=1)

# Add prediction results
predictions["churn_prediction"] = all_preds
predictions["churn_probability"] = all_probs

# Risk segmentation
def assign_risk_segment(prob):
    if prob >= 0.70:
        return "High Risk"
    elif prob >= 0.40:
        return "Medium Risk"
    else:
        return "Low Risk"

predictions["risk_segment"] = predictions["churn_probability"].apply(assign_risk_segment)

# Sort by churn probability (highest risk first)
predictions = predictions.sort_values(by="churn_probability", ascending=False)

# Save predictions
predictions_path = os.path.join(OUT_DIR, "churn_predictions.csv")
predictions.to_csv(predictions_path, index=False)
print(f"      Saved: {predictions_path}")

# Save model performance metrics
metrics_path = os.path.join(OUT_DIR, "model_metrics.csv")
results_df.to_csv(metrics_path, index=False)
print(f"      Saved: {metrics_path}")

# Save feature importance
importance_path = os.path.join(OUT_DIR, "feature_importance.csv")
importance_df.to_csv(importance_path, index=False)
print(f"      Saved: {importance_path}")

# =========================
# Summary Statistics
# =========================
print("\n" + "=" * 70)
print("PREDICTION SUMMARY")
print("=" * 70)

risk_counts = predictions["risk_segment"].value_counts()
total = len(predictions)

print(f"\nTotal Customers Analyzed: {total:,}")
print(f"\nChurn Distribution:")
print(f"  Predicted to Churn:     {predictions['churn_prediction'].sum():,} ({predictions['churn_prediction'].mean():.1%})")
print(f"  Predicted to Stay:      {total - predictions['churn_prediction'].sum():,} ({1 - predictions['churn_prediction'].mean():.1%})")

print(f"\nRisk Segmentation:")
print(f"  High Risk (>70%):       {risk_counts.get('High Risk', 0):,} customers ({risk_counts.get('High Risk', 0)/total:.1%})")
print(f"  Medium Risk (40-70%):   {risk_counts.get('Medium Risk', 0):,} customers ({risk_counts.get('Medium Risk', 0)/total:.1%})")
print(f"  Low Risk (<40%):        {risk_counts.get('Low Risk', 0):,} customers ({risk_counts.get('Low Risk', 0)/total:.1%})")

print(f"\nAverage Churn Probability: {predictions['churn_probability'].mean():.2%}")
print(f"Median Churn Probability:  {predictions['churn_probability'].median():.2%}")

# Show sample of high-risk customers
print(f"\nTop 10 High-Risk Customers:")
high_risk_sample = predictions.head(10)[['CustomerId', 'churn_probability', 'risk_segment']].copy() if 'CustomerId' in predictions.columns else predictions.head(10)[['churn_probability', 'risk_segment']].copy()
print(high_risk_sample.to_string(index=False))

print("\n" + "=" * 70)
print("OUTPUT FILES SAVED")
print("=" * 70)
print(f"  {predictions_path}")
print(f"  {metrics_path}")
print(f"  {importance_path}")
print("=" * 70)
print()
