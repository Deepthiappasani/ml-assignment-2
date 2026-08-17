import os
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

st.set_page_config(
    page_title="ML Classification Dashboard", page_icon="📊", layout="wide"
)

st.title("📊 Machine Learning Classification Dashboard")
st.markdown(
    "Load test data, choose a classification model, and evaluate performance."
)

# Initialize Session State
if "df_test" not in st.session_state:
    st.session_state["df_test"] = None
if "dataset_label" not in st.session_state:
    st.session_state["dataset_label"] = ""

# Sidebar Section 1: Data Loading
st.sidebar.header("1. Load Dataset")
uploaded_file = st.sidebar.file_uploader(
    "Upload Custom CSV Test Data", type=["csv"]
)

st.sidebar.caption("OR")
if st.sidebar.button("📁 Load Default test_data.csv", use_container_width=True):
    default_path = "test_data.csv"
    if os.path.exists(default_path):
        st.session_state["df_test"] = pd.read_csv(default_path)
        st.session_state["dataset_label"] = "Default test_data.csv"
    else:
        st.sidebar.error("`test_data.csv` not found in root directory.")

if uploaded_file is not None:
    st.session_state["df_test"] = pd.read_csv(uploaded_file)
    st.session_state["dataset_label"] = f"Uploaded ({uploaded_file.name})"

# Sidebar Section 2: Model Selection (Enabled only when data is loaded)
st.sidebar.divider()
st.sidebar.header("2. Choose Model")

model_options = [
    "-- Select Model --",
    "Logistic Regression",
    "Decision Tree",
    "kNN",
    "Naive Bayes",
    "Random Forest",
    "Gradient Boosting",
]

if st.session_state["df_test"] is not None:
    st.sidebar.info(f"**Active Data:** {st.session_state['dataset_label']}")
    selected_model_name = st.sidebar.selectbox(
        "Select Classification Model", model_options
    )
else:
    selected_model_name = st.sidebar.selectbox(
        "Select Classification Model",
        model_options,
        disabled=True,
        help="Please load a dataset first.",
    )


@st.cache_resource
def load_artifacts():
    scaler = joblib.load("model/scaler.pkl")
    models = {}
    for name in model_options[1:]:  # Skip placeholder option
        file_key = name.lower().replace(" ", "_")
        models[name] = joblib.load(f"model/{file_key}.pkl")
    return scaler, models


# Main Display Area Logic
if st.session_state["df_test"] is None:
    st.info(
        "👈 **Step 1:** Upload a CSV test dataset or click **'Load Default test_data.csv'** in the sidebar to begin."
    )
else:
    df_test = st.session_state["df_test"]

    # Clean dataset preview box
    with st.expander("📋 **Dataset Preview**", expanded=True):
        st.dataframe(df_test.head(), use_container_width=True)

    if "target" not in df_test.columns:
        st.error(
            "⚠️ The loaded dataset must contain a `'target'` column for model evaluation."
        )
    elif selected_model_name == "-- Select Model --":
        st.warning(
            "👈 **Step 2:** Select a model from the sidebar dropdown to calculate and view performance metrics."
        )
    else:
        # Load artifacts and compute evaluation outputs
        try:
            scaler, models = load_artifacts()
        except Exception as e:
            st.error(f"Error loading saved model artifacts: {e}")
            st.stop()

        X_test = df_test.drop(columns=["target"])
        y_test = df_test["target"]

        model = models[selected_model_name]

        # Feature scaling for distance/gradient based algorithms
        if selected_model_name in ["Logistic Regression", "kNN"]:
            X_eval = scaler.transform(X_test)
        else:
            X_eval = X_test

        preds = model.predict(X_eval)
        probs = (
            model.predict_proba(X_eval)[:, 1]
            if hasattr(model, "predict_proba")
            else None
        )

        # Calculate metrics
        acc = accuracy_score(y_test, preds)
        auc = roc_auc_score(y_test, probs) if probs is not None else 0.0
        prec = precision_score(y_test, preds, zero_division=0)
        rec = recall_score(y_test, preds, zero_division=0)
        f1 = f1_score(y_test, preds, zero_division=0)
        mcc = matthews_corrcoef(y_test, preds)

        st.divider()
        st.markdown(f"### 🎯 Results for **{selected_model_name}**")

        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("Accuracy", f"{acc:.4f}")
        m2.metric("AUC Score", f"{auc:.4f}")
        m3.metric("Precision", f"{prec:.4f}")
        m4.metric("Recall", f"{rec:.4f}")
        m5.metric("F1 Score", f"{f1:.4f}")
        m6.metric("MCC", f"{mcc:.4f}")

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Confusion Matrix")
            cm = confusion_matrix(y_test, preds)
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                ax=ax,
                cbar=False,
                annot_kws={"size": 12},
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            st.pyplot(fig, use_container_width=True)

        with col2:
            st.subheader("Classification Report")
            report_dict = classification_report(
                y_test, preds, output_dict=True
            )
            report_df = pd.DataFrame(report_dict).transpose()
            st.dataframe(
                report_df.style.format(precision=4), use_container_width=True
            )