

# --- 1. Import Libraries ---
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

# --- 2. Load Dataset ---
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
column_names = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"
]
data = pd.read_csv(url, names=column_names, na_values=" ?", skipinitialspace=True)

print("Dataset shape:", data.shape)
print(data.head())

# --- 3. Handle Missing Values ---
data.dropna(inplace=True)
print("After dropping missing values:", data.shape)

# --- 4. Feature Engineering ---
X = data.drop("income", axis=1)
y = data["income"].apply(lambda x: 1 if x == ">50K" else 0)

# Separate categorical and numerical features
categorical_features = X.select_dtypes(include=["object"]).columns.tolist()
numerical_features = X.select_dtypes(exclude=["object"]).columns.tolist()

# --- 5. Preprocessing Pipelines ---
numeric_transformer = Pipeline(steps=[
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numerical_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# --- 6. Split Dataset ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 7. Define Models ---
log_reg = LogisticRegression(max_iter=500, solver='liblinear', C=1.0)
rf_clf = RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)

# --- 8. Create Pipelines for Each Model ---
pipe_lr = Pipeline(steps=[('preprocessor', preprocessor),
                          ('classifier', log_reg)])
pipe_rf = Pipeline(steps=[('preprocessor', preprocessor),
                          ('classifier', rf_clf)])

# --- 9. Train Models & Record Time ---
def train_and_evaluate(pipe, model_name):
    start_train = time.time()
    pipe.fit(X_train, y_train)
    end_train = time.time()

    start_pred = time.time()
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    end_pred = time.time()

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-score": f1_score(y_test, y_pred),
        "ROC-AUC": roc_auc_score(y_test, y_prob),
        "Train Time (s)": end_train - start_train,
        "Predict Time (s)": end_pred - start_pred
    }
    return metrics, y_pred, y_prob

results_lr, y_pred_lr, y_prob_lr = train_and_evaluate(pipe_lr, "Logistic Regression")
results_rf, y_pred_rf, y_prob_rf = train_and_evaluate(pipe_rf, "Random Forest")

# --- 10. Compare Results ---
results_df = pd.DataFrame([results_lr, results_rf])
print("\n=== Model Comparison ===")
print(results_df.round(4))

# --- 11. Detailed Classification Report ---
print("\n--- Logistic Regression Report ---")
print(classification_report(y_test, y_pred_lr, digits=4))
print("\n--- Random Forest Report ---")
print(classification_report(y_test, y_pred_rf, digits=4))

# --- 12. Plot ROC Curves ---
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_prob_lr)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_prob_rf)

plt.figure(figsize=(7, 6))
plt.plot(fpr_lr, tpr_lr, label=f"Logistic Regression (AUC = {results_lr['ROC-AUC']:.3f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {results_rf['ROC-AUC']:.3f})")
plt.plot([0, 1], [0, 1], 'k--')
plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(True)
plt.show()

# --- 13. Visualization: Comparison Bar Chart ---
metrics_to_plot = ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC"]
results_df.set_index("Model")[metrics_to_plot].plot(kind="bar", figsize=(8,5), rot=0)
plt.title("Model Performance Comparison")
plt.ylabel("Score")
plt.ylim(0.5, 1.0)
plt.grid(axis="y")
plt.show()
