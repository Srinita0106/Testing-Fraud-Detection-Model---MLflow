# app.py
import mlflow
import mlflow.sklearn
import mlflow.xgboost
from mlflow.tracking import MlflowClient

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier

import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Fraud Detection Dashboard", layout="wide")

# --- MLflow setup ---
mlflow.set_tracking_uri("sqlite:///mlflow.db")
EXPERIMENT_NAME = "Fraud_Detection"
mlflow.set_experiment(EXPERIMENT_NAME)


# --- Data generation (same logic as your notebook) ---
@st.cache_data
def generate_fraud_data(n_samples=10000, seed=42):
    np.random.seed(seed)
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

df = generate_fraud_data(10000)
X = df.drop('is_fraud', axis=1)
y = df['is_fraud']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)


# --- Training + MLflow logging helper ---
def train_and_log_model(model, model_name, params, X_train, y_train, X_test, y_test):
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        if hasattr(model, "predict_proba"):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:
            # fallback: use decision_function scaled
            try:
                scores = model.decision_function(X_test)
                y_pred_proba = (scores - scores.min()) / (scores.max() - scores.min())
            except Exception:
                y_pred_proba = np.zeros(len(y_test))

        auc_score = roc_auc_score(y_test, y_pred_proba) if y_pred_proba.sum() > 0 else 0.0
        cr = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        precision = cr.get('1', {}).get('precision', 0.0)
        recall = cr.get('1', {}).get('recall', 0.0)
        f1 = cr.get('1', {}).get('f1-score', 0.0)

        mlflow.log_metrics({
            'auc_score': float(auc_score),
            'precision': float(precision),
            'recall': float(recall),
            'f1_score': float(f1)
        })

        # Log model to registry-friendly name
        registered_name = f"Fraud_{model_name}"
        try:
            if hasattr(model, 'save_model') or isinstance(model, XGBClassifier):
                mlflow.xgboost.log_model(model, "model", registered_model_name=registered_name)
            else:
                mlflow.sklearn.log_model(model, "model", registered_model_name=registered_name)
        except Exception as e:
            # If registration fails due to duplicate name, just log as artifact
            mlflow.sklearn.log_model(model, "model")

        return {
            'model_name': model_name,
            'auc_score': auc_score,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'run_id': mlflow.active_run().info.run_id
        }


# --- Model Registry management: promote best to Production, others to Staging ---
def manage_model_registry():
    client = MlflowClient()
    # Ensure experiment exists
    registered_models = client.list_registered_models()
    # We'll look for the registered model names matching our patterns
    candidate_names = ["Fraud_LogisticRegression", "Fraud_RandomForest", "Fraud_XGBoost"]
    best_model = None
    best_auc = -1.0

    for name in candidate_names:
        try:
            # get latest versions across stages
            versions = client.get_latest_versions(name)
            for v in versions:
                # get run metrics
                try:
                    run = mlflow.get_run(v.run_id)
                    auc = float(run.data.metrics.get('auc_score', 0.0))
                    if auc > best_auc:
                        best_auc = auc
                        best_model = name
                except Exception:
                    continue
        except Exception:
            continue

    # Promote or stage accordingly
    for name in candidate_names:
        try:
            versions = client.get_latest_versions(name)
            for v in versions:
                # v.version is a string; transition every version to appropriate stage
                if best_model and name == best_model:
                    try:
                        client.transition_model_version_stage(name=name, version=v.version, stage="Production", archive_existing_versions=False)
                    except Exception:
                        pass
                else:
                    try:
                        client.transition_model_version_stage(name=name, version=v.version, stage="Staging", archive_existing_versions=False)
                    except Exception:
                        pass
        except Exception:
            continue

    return best_model, best_auc


# --- Initial training on startup (mirrors your notebook) ---
@st.cache_resource
def initial_train_all():
    results = []
    # Logistic Regression
    lr_params = {'C': 1.0, 'penalty': 'l2', 'solver': 'liblinear'}
    lr = LogisticRegression(**lr_params)
    results.append(train_and_log_model(lr, "LogisticRegression", lr_params, X_train, y_train, X_test, y_test))

    # Random Forest
    rf_params = {'n_estimators': 100, 'max_depth': 10, 'random_state': 42}
    rf = RandomForestClassifier(**rf_params)
    results.append(train_and_log_model(rf, "RandomForest", rf_params, X_train, y_train, X_test, y_test))

    # XGBoost
    xgb_params = {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.1, 'random_state': 42, 'use_label_encoder': False, 'verbosity': 0}
    xgb = XGBClassifier(**xgb_params)
    results.append(train_and_log_model(xgb, "XGBoost", xgb_params, X_train, y_train, X_test, y_test))

    # Manage registry
    best_model, best_auc = manage_model_registry()
    return results, best_model, best_auc

# Run initial training only once per session
if "training_done" not in st.session_state:
    with st.spinner("Training initial models and logging to MLflow (this may take ~30s)..."):
        training_results, best_model_name, best_auc_val = initial_train_all()
    st.session_state["training_done"] = True
else:
    training_results = None
    best_model_name = None
    best_auc_val = None


# --- Predictor class (loads production model from registry) ---
class FraudDetectionPredictor:
    def __init__(self):
        self.model = None
        self.model_name = None
        self.model_version = None
        self.load_production_model()

    def load_production_model(self):
        client = MlflowClient()
        candidates = ["Fraud_XGBoost", "Fraud_RandomForest", "Fraud_LogisticRegression"]
        for cand in candidates:
            try:
                prod_versions = client.get_latest_versions(cand, stages=["Production"])
                if prod_versions:
                    # use the first production version
                    v = prod_versions[0]
                    model_uri = f"models:/{cand}/Production"
                    try:
                        if "XGBoost" in cand:
                            self.model = mlflow.xgboost.load_model(model_uri)
                        else:
                            self.model = mlflow.sklearn.load_model(model_uri)
                        self.model_name = cand
                        self.model_version = v.version
                        return
                    except Exception:
                        continue
            except Exception:
                continue
        # if none found, fall back to the most recently trained local models from experiment
        self.model = None

    def predict(self, transaction_data: pd.DataFrame):
        if self.model is None:
            raise ValueError("No production model loaded.")
        pred = self.model.predict(transaction_data)
        proba = self.model.predict_proba(transaction_data)[:, 1] if hasattr(self.model, "predict_proba") else np.zeros(len(transaction_data))
        return {
            'prediction': int(pred[0]),
            'probability': float(proba[0]),
            'is_fraud': bool(pred[0]),
            'fraud_confidence': float(proba[0]),
            'model_name': self.model_name,
            'model_version': self.model_version
        }

# keep predictor in session state to reuse
if "predictor" not in st.session_state:
    st.session_state["predictor"] = FraudDetectionPredictor()


# --- Utility: get model registry status for display ---
def get_model_registry_status():
    client = MlflowClient()
    production_models = []
    staging_models = []
    archived_models = []
    candidate_names = ["Fraud_LogisticRegression", "Fraud_RandomForest", "Fraud_XGBoost"]

    for model_name in candidate_names:
        try:
            prod_versions = client.get_latest_versions(model_name, stages=["Production"])
            for v in prod_versions:
                run = mlflow.get_run(v.run_id)
                production_models.append({
                    'name': model_name.replace("Fraud_", ""),
                    'version': v.version,
                    'metrics': run.data.metrics,
                    'run_id': v.run_id
                })

            staging_versions = client.get_latest_versions(model_name, stages=["Staging"])
            for v in staging_versions:
                run = mlflow.get_run(v.run_id)
                staging_models.append({
                    'name': model_name.replace("Fraud_", ""),
                    'version': v.version,
                    'metrics': run.data.metrics,
                    'run_id': v.run_id
                })

            archived_versions = client.get_latest_versions(model_name, stages=["Archived"])
            for v in archived_versions:
                run = mlflow.get_run(v.run_id)
                archived_models.append({
                    'name': model_name.replace("Fraud_", ""),
                    'version': v.version,
                    'metrics': run.data.metrics,
                    'run_id': v.run_id
                })

        except Exception:
            continue

    return production_models, staging_models, archived_models


# --- Plotting helpers (use matplotlib only) ---
def create_performance_comparison_plot():
    production_models, staging_models, _ = get_model_registry_status()
    all_models = production_models + staging_models
    if not all_models:
        return None
    model_names = [m['name'] for m in all_models]
    auc_scores = [m['metrics'].get('auc_score', 0) for m in all_models]
    f1_scores = [m['metrics'].get('f1_score', 0) for m in all_models]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(model_names, auc_scores)
    axes[0].set_title("AUC Score by Model")
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("AUC")

    axes[1].bar(model_names, f1_scores)
    axes[1].set_title("F1 Score by Model")
    axes[1].set_ylim(0, 1)
    plt.tight_layout()
    return fig


def create_confusion_matrix_plot_for(model_name):
    client = MlflowClient()
    try:
        model_versions = client.get_latest_versions(f"Fraud_{model_name}", stages=["Production", "Staging"])
        if not model_versions:
            return None
        v = model_versions[0]
        model_uri = f"models:/Fraud_{model_name}/Production" if v.current_stage == "Production" else f"models:/Fraud_{model_name}/Staging"
        if "XGBoost" in model_name:
            model = mlflow.xgboost.load_model(model_uri)
        else:
            model = mlflow.sklearn.load_model(model_uri)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5,4))
        sns.heatmap(cm, annot=True, fmt="d", ax=ax, cmap="Blues",
                    xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix - {model_name}")
        plt.tight_layout()
        return fig
    except Exception:
        return None


def get_historical_df():
    experiments = mlflow.search_experiments()
    historical = []
    for exp in experiments:
        if exp.name == EXPERIMENT_NAME:
            runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            for _, r in runs.iterrows():
                historical.append({
                    'run_id': r['run_id'],
                    'model_name': r.get('tags.mlflow.runName', 'unknown'),
                    'auc_score': float(r.get('metrics.auc_score', 0)),
                    'f1_score': float(r.get('metrics.f1_score', 0)),
                    'timestamp': r['start_time']
                })
    return pd.DataFrame(historical)


def create_historical_trend_plot():
    df_hist = get_historical_df()
    if df_hist.empty:
        return None
    df_hist['timestamp'] = pd.to_datetime(df_hist['timestamp'])
    df_hist = df_hist.sort_values('timestamp')
    fig, ax = plt.subplots(figsize=(10, 4))
    for model in df_hist['model_name'].unique():
        tmp = df_hist[df_hist['model_name'] == model]
        ax.plot(tmp['timestamp'], tmp['auc_score'], marker='o', label=model)
    ax.set_title("Historical Model Performance (AUC)")
    ax.set_ylabel("AUC")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    return fig


# --- Streamlit UI ---
st.title("🕵️ Fraud Detection Model Dashboard (Streamlit)")

tabs = st.tabs(["Model Monitoring", "Model Analysis", "Fraud Prediction", "Model Management"])

# --- Tab: Model Monitoring ---
with tabs[0]:
    st.subheader("Model Registry Status")
    prod_models, stag_models, arch_models = get_model_registry_status()
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Production Models")
        if prod_models:
            for m in prod_models:
                st.info(f"{m['name']} v{m['version']} — AUC: {m['metrics'].get('auc_score', 0):.4f} | F1: {m['metrics'].get('f1_score', 0):.4f}")
                st.caption(f"Run: {m['run_id']}")
        else:
            st.write("No models in Production")

    with col2:
        st.markdown("#### Staging Models")
        if stag_models:
            for m in stag_models:
                st.warning(f"{m['name']} v{m['version']} — AUC: {m['metrics'].get('auc_score', 0):.4f} | F1: {m['metrics'].get('f1_score', 0):.4f}")
                st.caption(f"Run: {m['run_id']}")
        else:
            st.write("No models in Staging")

    st.markdown("---")
    st.subheader("Performance Comparison")
    perf_fig = create_performance_comparison_plot()
    if perf_fig:
        st.pyplot(perf_fig)
    else:
        st.info("No performance information available yet.")

    st.subheader("Historical Performance")
    hist_fig = create_historical_trend_plot()
    if hist_fig:
        st.pyplot(hist_fig)
    else:
        st.info("No historical run data found yet.")


# --- Tab: Model Analysis ---
with tabs[1]:
    st.subheader("Model Analysis & Confusion Matrix")
    model_choice = st.selectbox("Select model", options=["LogisticRegression", "RandomForest", "XGBoost"], index=2)
    if st.button("Show Confusion Matrix"):
        cm_fig = create_confusion_matrix_plot_for(model_choice)
        if cm_fig:
            st.pyplot(cm_fig)
        else:
            st.warning("Confusion matrix not available for selected model.")


# --- Tab: Fraud Prediction ---
with tabs[2]:
    st.subheader("Test Fraud Prediction")
    with st.form("predict_form"):
        col1, col2 = st.columns(2)
        with col1:
            amount = st.number_input("Transaction Amount", value=150.0, format="%.2f")
            history_days = st.number_input("User History (days)", value=180, min_value=0)
            time_of_day = st.slider("Time of Day (0-23)", 0, 23, 14)
            location_mismatch = st.radio("Location Mismatch", options=[0, 1], index=0)
        with col2:
            device_risk = st.slider("Device Risk Score (0-1)", 0.0, 1.0, 0.3)
            ip_risk = st.slider("IP Risk Score (0-1)", 0.0, 1.0, 0.2)
            chargebacks = st.number_input("Previous Chargebacks", value=0, min_value=0)

        submit = st.form_submit_button("Predict Fraud Risk")
    if submit:
        input_row = pd.DataFrame([{
            'transaction_amount': float(amount),
            'user_history_days': int(history_days),
            'time_of_day': int(time_of_day),
            'location_mismatch': int(location_mismatch),
            'device_risk_score': float(device_risk),
            'ip_risk_score': float(ip_risk),
            'previous_chargebacks': int(chargebacks)
        }])
        predictor = st.session_state["predictor"]
        try:
            res = predictor.predict(input_row)
            if res['is_fraud']:
                st.error(f"🔴 HIGH RISK — Fraud Confidence: {res['fraud_confidence']*100:.1f}%")
            else:
                st.success(f"🟢 LOW RISK — Fraud Confidence: {res['fraud_confidence']*100:.1f}%")
            st.write("Model:", res['model_name'], "Version:", res['model_version'])
            st.write("Raw probability:", res['fraud_confidence'])
        except Exception as e:
            st.exception(e)


# --- Tab: Model Management (retrain + promote) ---
with tabs[3]:
    st.subheader("Retrain Models & Promote Best")
    st.markdown("Click the button to retrain models with updated hyperparameters. The best performer (by AUC) will be promoted to Production; others will move to Staging.")
    if st.button("🚀 Retrain All Models"):
        with st.spinner("Retraining..."):
            # retrain with new params similar to your notebook
            retrain_results = []
            lr_params_new = {'C': 0.8, 'penalty': 'l2', 'solver': 'liblinear'}
            retrain_results.append(train_and_log_model(LogisticRegression(**lr_params_new), "LogisticRegression", lr_params_new, X_train, y_train, X_test, y_test))

            rf_params_new = {'n_estimators': 120, 'max_depth': 12, 'random_state': 42}
            retrain_results.append(train_and_log_model(RandomForestClassifier(**rf_params_new), "RandomForest", rf_params_new, X_train, y_train, X_test, y_test))

            xgb_params_new = {'n_estimators': 150, 'max_depth': 8, 'learning_rate': 0.08, 'random_state': 42, 'use_label_encoder': False, 'verbosity': 0}
            retrain_results.append(train_and_log_model(XGBClassifier(**xgb_params_new), "XGBoost", xgb_params_new, X_train, y_train, X_test, y_test))

            best_model, best_auc = manage_model_registry()
            # refresh predictor
            st.session_state["predictor"] = FraudDetectionPredictor()
            st.success(f"Retrain finished. Best model: {best_model} (AUC={best_auc:.4f})")
            st.balloons()

    st.markdown("---")
    st.markdown("**Manual operations**")
    st.write("You can open the MLflow UI to inspect runs and model versions.")

    st.markdown("**MLflow UI**: run in terminal -> `mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000`")

# footer
st.markdown("---")
st.caption(f"Dashboard last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
