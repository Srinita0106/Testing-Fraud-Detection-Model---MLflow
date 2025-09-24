# app.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow.tracking import MlflowClient
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# --------------------------
# MLflow Setup
# --------------------------
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Fraud_Detection")

st.title("🕵️ Fraud Detection Streamlit App")
st.write("Monitor and test fraud detection models")

# --------------------------
# Generate Synthetic Fraud Data
# --------------------------
def generate_fraud_data(n_samples=10000):
    np.random.seed(42)
    data = {
        'transaction_amount': np.random.exponential(100, n_samples),
        'user_history_days': np.random.randint(1, 365, n_samples),
        'time_of_day': np.random.randint(0, 24, n_samples),
        'location_mismatch': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
        'device_risk_score': np.random.uniform(0, 1, n_samples),
        'ip_risk_score': np.random.uniform(0, 1, n_samples),
        'previous_chargebacks': np.random.poisson(0.1, n_samples)
    }
    df = pd.DataFrame(data)

    fraud_prob = (
        0.3 * (df['transaction_amount'] > 500) +
        0.2 * (df['location_mismatch'] == 1) +
        0.4 * (df['device_risk_score'] > 0.8) +
        0.3 * (df['ip_risk_score'] > 0.7) +
        0.5 * (df['previous_chargebacks'] > 0)
    )
    df['is_fraud'] = np.random.binomial(1, fraud_prob.clip(0, 0.9))
    return df

fraud_data = generate_fraud_data(10000)
X = fraud_data.drop('is_fraud', axis=1)
y = fraud_data['is_fraud']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# --------------------------
# Train & Log Models
# --------------------------
def train_and_log_model(model, model_name, params):
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]

        auc_score = roc_auc_score(y_test, y_pred_proba)
        precision = classification_report(y_test, y_pred, output_dict=True)['1']['precision']
        recall = classification_report(y_test, y_pred, output_dict=True)['1']['recall']
        f1 = classification_report(y_test, y_pred, output_dict=True)['1']['f1-score']

        mlflow.log_metrics({
            'auc_score': auc_score,
            'precision': precision,
            'recall': recall,
            'f1_score': f1
        })

        # Log model
        if hasattr(model, 'save_model'):
            mlflow.xgboost.log_model(model, "model")
        else:
            mlflow.sklearn.log_model(model, "model")

        return {
            'model_name': model_name,
            'auc_score': auc_score,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'model': model
        }

@st.cache_data(show_spinner=False)
def initial_train_all():
    results = []

    # Logistic Regression
    lr_params = {'C': 1.0, 'penalty': 'l2', 'solver': 'liblinear'}
    results.append(train_and_log_model(LogisticRegression(**lr_params), "LogisticRegression", lr_params))

    # Random Forest
    rf_params = {'n_estimators': 100, 'max_depth': 10, 'random_state': 42}
    results.append(train_and_log_model(RandomForestClassifier(**rf_params), "RandomForest", rf_params))

    # XGBoost
    xgb_params = {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1, 'random_state': 42}
    results.append(train_and_log_model(XGBClassifier(**xgb_params), "XGBoost", xgb_params))

    # Choose best model based on AUC
    best_model_result = max(results, key=lambda x: x['auc_score'])
    return results, best_model_result['model_name'], best_model_result['auc_score']

training_results, best_model_name, best_auc_val = initial_train_all()

st.write(f"**Best Model:** {best_model_name} (AUC: {best_auc_val:.4f})")

# --------------------------
# Fraud Detection Predictor
# --------------------------
class FraudDetectionPredictor:
    def __init__(self, model_name):
        self.model_name = model_name
        self.load_best_model()

    def load_best_model(self):
        client = MlflowClient()
        runs = client.search_runs(experiment_ids=[mlflow.get_experiment_by_name("Fraud_Detection").experiment_id],
                                  order_by=["metrics.auc_score DESC"], max_results=1)
        run_id = runs[0].info.run_id
        model_uri = f"runs:/{run_id}/model"
        if "XGBoost" in self.model_name:
            self.model = mlflow.xgboost.load_model(model_uri)
        else:
            self.model = mlflow.sklearn.load_model(model_uri)

    def predict(self, transaction_data):
        pred = self.model.predict(transaction_data)[0]
        prob = self.model.predict_proba(transaction_data)[:,1][0]
        return {
            'is_fraud': bool(pred),
            'fraud_confidence': float(prob)
        }

predictor = FraudDetectionPredictor(best_model_name)

# --------------------------
# Streamlit UI
# --------------------------
st.header("🎯 Test Fraud Detection")

with st.form("prediction_form"):
    amount = st.number_input("Transaction Amount", value=150.0)
    history_days = st.number_input("User History (days)", value=180)
    time_of_day = st.slider("Time of Day", 0, 23, value=14)
    location_mismatch = st.radio("Location Mismatch", [0,1], index=0)
    device_risk = st.slider("Device Risk Score", 0.0, 1.0, value=0.3)
    ip_risk = st.slider("IP Risk Score", 0.0, 1.0, value=0.2)
    chargebacks = st.number_input("Previous Chargebacks", value=0)
    submitted = st.form_submit_button("🔍 Predict Fraud")

if submitted:
    input_df = pd.DataFrame([{
        'transaction_amount': amount,
        'user_history_days': history_days,
        'time_of_day': time_of_day,
        'location_mismatch': location_mismatch,
        'device_risk_score': device_risk,
        'ip_risk_score': ip_risk,
        'previous_chargebacks': chargebacks
    }])
    result = predictor.predict(input_df)
    if result['is_fraud']:
        st.error(f"🔴 HIGH RISK - Fraud Confidence: {result['fraud_confidence']*100:.1f}%")
    else:
        st.success(f"🟢 LOW RISK - Fraud Confidence: {result['fraud_confidence']*100:.1f}%")

# --------------------------
# Performance Dashboard
# --------------------------
st.header("📊 Model Performance Comparison")
fig, ax = plt.subplots(figsize=(8,5))
model_names = [r['model_name'] for r in training_results]
auc_scores = [r['auc_score'] for r in training_results]
f1_scores = [r['f1_score'] for r in training_results]
ax.bar(model_names, auc_scores, color='skyblue', label='AUC')
ax.bar(model_names, f1_scores, color='orange', alpha=0.5, label='F1')
ax.set_ylim(0,1)
ax.set_ylabel("Score")
ax.legend()
st.pyplot(fig)

# Confusion Matrix for best model
st.header("🔍 Confusion Matrix for Best Model")
best_model = next(r['model'] for r in training_results if r['model_name']==best_model_name)
y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)
fig_cm, ax_cm = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=['Legit','Fraud'], yticklabels=['Legit','Fraud'], ax=ax_cm)
ax_cm.set_xlabel("Predicted")
ax_cm.set_ylabel("Actual")
st.pyplot(fig_cm)

st.info("✅ Models trained and logged locally using MLflow (no registry required).")
