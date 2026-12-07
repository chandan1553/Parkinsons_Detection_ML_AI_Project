import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.data_utils import load_dataset, feature_columns
from src.model_utils import load_or_train, evaluate_models, predict_one, get_feature_importance
from src.ai_assistant import answer_question

st.set_page_config(page_title="Parkinson's ML & AI Lab", page_icon="🧠", layout="wide")

st.markdown("""
<style>
.main {background: #f7f9fc;}
.block-container {padding-top: 1.6rem;}
.hero {padding: 1.4rem 1.6rem; border-radius: 18px; background: linear-gradient(120deg,#102a43,#2563a6); color: white;}
.hero h1 {color: white; margin-bottom: .3rem;}
.small-note {color:#52606d; font-size:.9rem;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>🧠 Parkinson’s Disease Detection</h1><p>Machine Learning • Neural Network • Explainable AI • Data Analytics</p></div>', unsafe_allow_html=True)
st.warning("Educational research prototype only. This tool cannot diagnose Parkinson’s disease or replace a qualified healthcare professional. Do not use its output for medical decisions.")

DATA_PATH = ROOT / "data" / "parkinsons.data"

@st.cache_data
def get_data():
    return load_dataset(DATA_PATH)

try:
    df = get_data()
except Exception as e:
    st.error(str(e))
    st.info("Download the UCI Parkinson's dataset and save the file as data/parkinsons.data. See README.md for instructions.")
    st.stop()

if "name" in df.columns:
    df = df.drop(columns=["name"])

X, y, features = feature_columns(df)
bundle = load_or_train(X, y, ROOT / "models" / "best_model.joblib")
best_name = bundle["name"]
model = bundle["model"]

menu = st.sidebar.radio("Navigation", ["Overview", "Predict", "Model Performance", "Explainable AI", "AI Learning Assistant", "Dataset Explorer"])
st.sidebar.caption("Project: Parkinson’s Detection using ML & AI")
st.sidebar.markdown("---")
st.sidebar.caption("Dataset: UCI Parkinson’s voice measurements")

if menu == "Overview":
    st.subheader("Project overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset records", len(df))
    c2.metric("Input features", len(features))
    c3.metric("Target classes", int(y.nunique()))
    c4.metric("Selected model", best_name)
    st.markdown("### What this project demonstrates")
    st.write("- Data loading, validation and preprocessing")
    st.write("- Comparison of Logistic Regression, SVM, Random Forest, KNN, Decision Tree and an MLP neural network")
    st.write("- Hold-out evaluation with accuracy, precision, recall, F1-score and ROC-AUC")
    st.write("- Feature importance as an explainability aid")
    st.write("- Interactive prediction form and an educational AI assistant")
    st.info("The dataset contains voice-derived biomedical measurements. A prediction is a model output, not a clinical conclusion.")

elif menu == "Predict":
    st.subheader("Voice-measurement prediction")
    st.write("Enter measurements from a properly prepared dataset record. Values should use the same units and feature definitions as the UCI dataset.")
    defaults = X.median(numeric_only=True).to_dict()
    values = {}
    with st.form("prediction_form"):
        cols = st.columns(3)
        for i, feature in enumerate(features):
            with cols[i % 3]:
                values[feature] = st.number_input(feature, value=float(defaults[feature]), format="%.6f")
        submitted = st.form_submit_button("Run model prediction")
    if submitted:
        pred, probability = predict_one(model, pd.DataFrame([values], columns=features))
        st.subheader("Model output")
        if pred == 1:
            st.error("Model output: positive class (status = 1)")
        else:
            st.success("Model output: negative class (status = 0)")
        if probability is not None:
            st.metric("Estimated model probability for status = 1", f"{probability:.1%}")
        st.caption("This probability is not a personal medical risk estimate. Consult a clinician for assessment.")

elif menu == "Model Performance":
    st.subheader("Model comparison")
    results = evaluate_models(X, y)
    table = pd.DataFrame(results).sort_values("F1-score", ascending=False)
    st.dataframe(table, use_container_width=True, hide_index=True)
    st.bar_chart(table.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]])
    st.caption("Metrics are calculated on a stratified hold-out split. Small datasets can produce unstable estimates; use cross-validation and external validation for research.")

elif menu == "Explainable AI":
    st.subheader("Explainable AI – feature importance")
    st.write("This section estimates which input features influence the fitted model. Importance does not establish causation or clinical relevance.")
    importance = get_feature_importance(model, X, y, features)
    st.dataframe(importance, use_container_width=True, hide_index=True)
    st.bar_chart(importance.set_index("Feature")["Importance"].head(15))
    st.info("For a more advanced extension, install SHAP and add SHAP summary plots. Feature importance can vary across samples and models.")

elif menu == "AI Learning Assistant":
    st.subheader("AI learning assistant")
    st.write("Ask educational questions about Parkinson’s disease, voice features, machine learning or this project.")
    question = st.text_input("Your question", placeholder="What is jitter in voice analysis?")
    if st.button("Ask AI assistant") and question.strip():
        st.write(answer_question(question))

elif menu == "Dataset Explorer":
    st.subheader("Dataset explorer")
    st.write("Preview")
    st.dataframe(df.head(20), use_container_width=True)
    st.write("Class distribution")
    st.bar_chart(y.value_counts().sort_index().rename(index={0: "status 0", 1: "status 1"}))
    st.write("Descriptive statistics")
    st.dataframe(X.describe().T, use_container_width=True)
    st.write("Correlation matrix")
    corr = X.corr(numeric_only=True)
    st.dataframe(corr.style.background_gradient(cmap="coolwarm"), use_container_width=True)

st.markdown("---")
st.markdown('<p class="small-note">Academic prototype • Use responsibly • Not a medical device</p>', unsafe_allow_html=True)
