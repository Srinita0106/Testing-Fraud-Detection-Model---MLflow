# app.py
# Fraud Detection Dashboard with MLflow & Streamlit
# Run: streamlit run app.py

# Install required packages (uncomment if running in a fresh environment)
# !pip install mlflow scikit-learn xgboost pandas numpy matplotlib seaborn streamlit pyngrok

import mlflow
import mlflow.sklearn
import mlflow.xgboost
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import time
from mlflow.tracking import MlflowClient

# ================= MLflow Setup =================
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Fraud_Detection")

# ================= Data Generation =================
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

# Generate & split data
fraud_data = generate_fraud_data(10000)
X = fraud_data.drop('is_fraud', axis=1)
y = fraud_data['is_fraud']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# ================= Model Training & Logging =================
def train_and_log_model(model, model_name, params, X_train, y_train, X_test, y_test):
    with mlflow.start_run(run_name=model_name):
        mlflow.log_params(params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc_score = roc_auc_score(y_test, y_pred_proba)
        precision = classification_report(y_test, y_pred, output_dict=True)['1']['precision']
        recall = classification_report(y_test, y_pred, output_dict=True)['1']['recall']
        f1 = classification_report(y_test, y_pred, output_dict=True)['1']['f1-score']
        mlflow.log_metrics({'auc_score': auc_score, 'precision': precision, 'recall': recall, 'f1_score': f1})
        if hasattr(model, 'save_model'):  # XGBoost
            mlflow.xgboost.log_model(model, "model", registered_model_name=f"Fraud_{model_name}")
        else:
            mlflow.sklearn.log_model(model, "model", registered_model_name=f"Fraud_{model_name}")
        return {'model_name': model_name, 'auc_score': auc_score, 'precision': precision, 'recall': recall, 'f1_score': f1, 'model': model}

# Train initial models
models_to_train = [
    ('LogisticRegression', LogisticRegression(C=1.0, penalty='l2', solver='liblinear'), {'C': 1.0, 'penalty': 'l2', 'solver': 'liblinear'}),
    ('RandomForest', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42), {'n_estimators':100, 'max_depth':10}),
    ('XGBoost', XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, random_state=42), {'n_estimators':100, 'max_depth':6, 'learning_rate':0.1})
]
training_results = []
for model_name, model, params in models_to_train:
    result = train_and_log_model(model, model_name, params, X_train, y_train, X_test, y_test)
    training_results.append(result)

# ================= Model Registry Management =================
def manage_model_registry():
    client = MlflowClient()
    registered_models = client.search_registered_models()
    best_model_name, best_auc = None, 0
    for model_info in registered_models:
        model_name = model_info.name
        latest_version = client.get_latest_versions(model_name, stages=["None"])[0]
        run = mlflow.get_run(latest_version.run_id)
        auc_score = run.data.metrics.get('auc_score', 0)
        if auc_score > best_auc:
            best_auc = auc_score
            best_model_name = model_name
    for model_info in registered_models:
        model_name = model_info.name
        latest_version = client.get_latest_versions(model_name, stages=["None"])[0]
        version = latest_version.version
        if model_name == best_model_name:
            client.transition_model_version_stage(name=model_name, version=version, stage="Production")
        else:
            client.transition_model_version_stage(name=model_name, version=version, stage="Staging")
    return best_model_name

best_model = manage_model_registry()

# ================= Inference Class =================
class FraudDetectionPredictor:
    def __init__(self):
        self.model = None
        self.model_name = None
        self.model_version = None
        self.load_production_model()
    def load_production_model(self):
        client = MlflowClient()
        for candidate in ["Fraud_XGBoost","Fraud_RandomForest","Fraud_LogisticRegression"]:
            prod = client.get_latest_versions(candidate, stages=["Production"])
            if prod:
                model_uri = f"models:/{prod[0].name}/{prod[0].current_stage}"
                if "XGBoost" in candidate:
                    self.model = mlflow.xgboost.load_model(model_uri)
                else:
                    self.model = mlflow.sklearn.load_model(model_uri)
                self.model_name = prod[0].name
                self.model_version = prod[0].version
                return
    def predict(self, transaction_data):
        prediction = self.model.predict(transaction_data)
        probability = self.model.predict_proba(transaction_data)[:, 1]
        return {'prediction': prediction[0], 'probability': probability[0], 'is_fraud': bool(prediction[0]), 'fraud_confidence': float(probability[0]), 'model_name': self.model_name, 'model_version': self.model_version}

predictor = FraudDetectionPredictor()

# ================= Streamlit Functions =================
def get_model_registry_status():
    client = MlflowClient()
    production_models, staging_models, archived_models = [], [], []
    for model_name in ["Fraud_LogisticRegression", "Fraud_RandomForest", "Fraud_XGBoost"]:
        for stage, store in [("Production", production_models), ("Staging", staging_models), ("Archived", archived_models)]:
            try:
                versions = client.get_latest_versions(model_name, stages=[stage])
                for version in versions:
                    run = mlflow.get_run(version.run_id)
                    store.append({'name': model_name.replace('Fraud_',''), 'version':version.version, 'metrics':run.data.metrics, 'stage':stage, 'run_id':version.run_id})
            except:
                pass
    return production_models, staging_models, archived_models

def create_performance_chart():
    production_models, staging_models, _ = get_model_registry_status()
    all_models = production_models + staging_models
    if not all_models: return None
    model_names = [m['name'] for m in all_models]
    auc_scores = [m['metrics'].get('auc_score',0) for m in all_models]
    f1_scores = [m['metrics'].get('f1_score',0) for m in all_models]
    fig, (ax1, ax2) = plt.subplots(1,2,figsize=(12,5))
    colors = ['#28a745' if m['stage']=='Production' else '#ffc107' for m in all_models]
    bars1 = ax1.bar(model_names, auc_scores, color=colors)
    for bar, score in zip(bars1, auc_scores): ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,f'{score:.3f}',ha='center')
    ax1.set_title('AUC Score'); ax1.set_ylim(0,1)
    bars2 = ax2.bar(model_names, f1_scores, color=colors)
    for bar, score in zip(bars2, f1_scores): ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,f'{score:.3f}',ha='center')
    ax2.set_title('F1 Score'); ax2.set_ylim(0,1)
    plt.tight_layout(); return fig

def create_confusion_matrix_plot(model_name):
    client = MlflowClient()
    try:
        versions = client.get_latest_versions(f"Fraud_{model_name}", stages=["Production","Staging"])
        if not versions: return None
        uri = f"models:/{versions[0].name}/{versions[0].current_stage}"
        model = mlflow.xgboost.load_model(uri) if "XGBoost" in model_name else mlflow.sklearn.load_model(uri)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Legit','Fraud'],yticklabels=['Legit','Fraud'])
        plt.title(f'Confusion Matrix - {model_name}'); plt.ylabel('Actual'); plt.xlabel('Predicted')
        return plt.gcf()
    except: return None

def get_historical_comparison():
    experiments = mlflow.search_experiments()
    historical_data = []
    for exp in experiments:
        if exp.name=="Fraud_Detection":
            runs = mlflow.search_runs(experiment_ids=[exp.experiment_id])
            for _, run in runs.iterrows():
                historical_data.append({'run_id': run['run_id'], 'model_name': run['tags.mlflow.runName'], 'auc_score': run.get('metrics.auc_score',0), 'f1_score': run.get('metrics.f1_score',0), 'timestamp': run['start_time']})
    return pd.DataFrame(historical_data)

def create_historical_trend_chart():
    df = get_historical_comparison()
    if df.empty: return None
    df['timestamp'] = pd.to_datetime(df['timestamp']); df = df.sort_values('timestamp')
    plt.figure(figsize=(10,6))
    for model in df['model_name'].unique():
        model_data = df[df['model_name']==model]
        plt.plot(model_data['timestamp'], model_data['auc_score'], marker='o', label=model)
    plt.title('Historical Model Performance (AUC)'); plt.xlabel('Timestamp'); plt.ylabel('AUC Score')
    plt.legend(); plt.xticks(rotation=45); plt.tight_layout()
    return plt.gcf()

def predict_fraud(amount, history_days, time_of_day, location_mismatch, device_risk, ip_risk, chargebacks):
    input_data = pd.DataFrame([{'transaction_amount':float(amount),'user_history_days':int(history_days),'time_of_day':int(time_of_day),'location_mismatch':int(location_mismatch),'device_risk_score':float(device_risk),'ip_risk_score':float(ip_risk),'previous_chargebacks':int(chargebacks)}])
    return predictor.predict(input_data)

# ================= Streamlit App =================
def main():
    st.set_page_config(page_title="Fraud Detection Dashboard", page_icon="🕵️", layout="wide")
    st.markdown('<h1 style="text-align:center;color:#1f77b4;">🕵️ Fraud Detection Model Dashboard</h1>', unsafe_allow_html=True)
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox("Choose a page", ["📊 Model Monitoring","🔍 Model Analysis","🎯 Fraud Prediction","🔄 Model Management"])
    if st.sidebar.button("🔄 Refresh Data"): st.experimental_rerun()
    
    # ----- Model Monitoring -----
    if app_mode=="📊 Model Monitoring":
        st.header("📊 Model Monitoring Dashboard")
        production_models, staging_models, archived_models = get_model_registry_status()
        col1,col2,col3 = st.columns(3)
        col1.metric("Production Models",len(production_models))
        col2.metric("Staging Models",len(staging_models))
        col3.metric("Archived Models",len(archived_models))
        st.subheader("🚀 Production Environment")
        for m in production_models: st.write(f"✅ {m['name']} v{m['version']} | AUC:{m['metrics'].get('auc_score',0):.3f} F1:{m['metrics'].get('f1_score',0):.3f}")
        st.subheader("⚡ Staging Environment")
        for m in staging_models: st.write(f"🔄 {m['name']} v{m['version']} | AUC:{m['metrics'].get('auc_score',0):.3f} F1:{m['metrics'].get('f1_score',0):.3f}")
        st.subheader("📈 Performance Comparison")
        chart = create_performance_chart()
        if chart: st.pyplot(chart)
        st.subheader("📊 Historical Trends")
        hist_chart = create_historical_trend_chart()
        if hist_chart: st.pyplot(hist_chart)
    
    # ----- Model Analysis -----
    elif app_mode=="🔍 Model Analysis":
        st.header("🔍 Model Analysis")
        selected_model = st.selectbox("Select Model",["LogisticRegression","RandomForest","XGBoost"],index=2)
        cm_plot = create_confusion_matrix_plot(selected_model)
        if cm_plot: st.pyplot(cm_plot)
    
    # ----- Fraud Prediction -----
    elif app_mode=="🎯 Fraud Prediction":
        st.header("🎯 Fraud Prediction")
        amount = st.number_input("Transaction Amount",0.0,10000.0,150.0,10.0)
        history_days = st.number_input("User History (days)",1,365,180,1)
        time_of_day = st.slider("Time of Day",0,23,14)
        location_mismatch = st.radio("Location Mismatch",[0,1], format_func=lambda x:"No" if x==0 else "Yes")
        device_risk = st.slider("Device Risk Score",0.0,1.0,0.3,0.1)
        ip_risk = st.slider("IP Risk Score",0.0,1.0,0.2,0.1)
        chargebacks = st.number_input("Previous Chargebacks",0,10,0,1)
        if st.button("🔍 Predict Fraud Risk"):
            result = predict_fraud(amount,history_days,time_of_day,location_mismatch,device_risk,ip_risk,chargebacks)
            if result['is_fraud']:
                st.error("🔴 HIGH FRAUD RISK")
            else:
                st.success("🟢 LOW FRAUD RISK")
            st.metric("Fraud Confidence",f"{result['fraud_confidence']*100:.1f}%")
            st.info(f"Model Used: {result['model_name']} v{result['model_version']}")
    
    # ----- Model Management -----
    elif app_mode=="🔄 Model Management":
        st.header("🔄 Model Management")
        st.info("Model retraining and promotion not implemented in minimal version.")

if __name__=="__main__":
    main()
