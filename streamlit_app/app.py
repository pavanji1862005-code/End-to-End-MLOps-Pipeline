
import os
import sys
import json
import pickle

import pandas as pd
import streamlit as st
import plotly.express as px

# ==========================================
# PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide"
)

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
sys.path.append(BASE_DIR)

DROPDOWN_PATH = os.path.join(
    BASE_DIR, "data", "interim",
    "fraud_data", "drop_down_values.json"
)

PIPELINE_PATH = os.path.join(
    BASE_DIR, "streamlit_app", "pipeline.pkl"
)

# ==========================================
# HEADER
# ==========================================
st.title("💳 Credit Card Fraud Detection System")

st.markdown("""
#### Automated Fraud Detection Using Machine Learning

This application analyses transaction data and
identifies potentially fraudulent transactions.
""")

st.warning(
    "Academic demonstration only. Use dummy transaction "
    "details. Never enter real card numbers or personal data."
)

# ==========================================
# LOAD DATA AND MODEL
# ==========================================
@st.cache_data
def load_dropdown():
    with open(DROPDOWN_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource
def load_pipeline():
    with open(PIPELINE_PATH, "rb") as f:
        return pickle.load(f)


try:
    dd_dict = load_dropdown()
    pipe = load_pipeline()

except Exception as e:
    st.error(f"Unable to load model or data: {e}")
    st.stop()


@st.cache_data
def get_options(key):
    values = dd_dict.get(key, [])
    return values if values else ["Not available"]


def get_default_str(key, fallback=""):
    values = dd_dict.get(key, [])
    return str(values[0]) if values else fallback


def get_default_int(key, fallback=0):
    values = dd_dict.get(key, [])
    if values:
        try:
            return int(float(values[0]))
        except (ValueError, TypeError):
            pass
    return fallback


def get_default_float(key, fallback=0.0):
    values = dd_dict.get(key, [])
    if values:
        try:
            return float(values[0])
        except (ValueError, TypeError):
            pass
    return fallback


def get_fraud_probability(model, data):
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(data)
    classes = list(model.classes_)

    if 1 in classes:
        return probabilities[:, classes.index(1)]

    return probabilities[:, -1]


# ==========================================
# SIDEBAR
# ==========================================
st.sidebar.title("Navigation")

menu = st.sidebar.radio(
    "Select Module",
    [
        "Dashboard",
        "Single Transaction",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info("AI & DS Engineering Project")

# ==========================================
# DASHBOARD
# ==========================================
if menu == "Dashboard":

    st.header("📊 Fraud Detection Dashboard")

    uploaded_file = st.file_uploader(
        "Upload Transaction CSV File",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:
            data = pd.read_csv(uploaded_file)

            if data.empty:
                st.warning("Uploaded CSV is empty.")
                st.stop()

            st.subheader("Dataset Preview")
            st.dataframe(
                data.head(10),
                use_container_width=True
            )

            with st.spinner("Analysing transactions..."):
                predictions = pipe.predict(data)
                probabilities = get_fraud_probability(pipe, data)

            results = data.copy()
            results["prediction"] = predictions

            if probabilities is not None:
                results["fraud_probability"] = probabilities

            total = len(predictions)
            fraud = int((predictions == 1).sum())
            legitimate = total - fraud

            fraud_percentage = (
                fraud / total * 100 if total else 0
            )

            # METRICS
            st.subheader("Transaction Summary")

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Total Transactions", total)
            col2.metric("Fraud Cases", fraud)
            col3.metric("Legitimate Cases", legitimate)
            col4.metric(
                "Fraud Percentage",
                f"{fraud_percentage:.2f}%"
            )

            # CHARTS
            st.subheader("Transaction Analysis")

            chart_data = pd.DataFrame({
                "Transaction Type": [
                    "Fraud", "Legitimate"
                ],
                "Count": [fraud, legitimate]
            })

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("#### Transaction Distribution")

                fig = px.pie(
                    chart_data,
                    names="Transaction Type",
                    values="Count",
                    hole=0.4
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            with col2:
                st.markdown("#### Transaction Comparison")

                st.bar_chart(
                    chart_data.set_index(
                        "Transaction Type"
                    )
                )

            # RESULTS
            st.subheader("Prediction Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            # DOWNLOAD
            csv = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "⬇️ Download Prediction Report",
                data=csv,
                file_name="fraud_detection_results.csv",
                mime="text/csv"
            )

        except Exception as e:
            st.error(
                "Prediction failed. Please check the CSV "
                "columns and data types expected by the model."
            )
            st.exception(e)

    else:
        st.info(
            "Upload a compatible CSV file to view "
            "the fraud detection dashboard."
        )


# ==========================================
# SINGLE TRANSACTION PREDICTION
# ==========================================
elif menu == "Single Transaction":

    st.header("🔍 Single Transaction Prediction")

    st.write(
        "Enter sample transaction details below and click Predict Fraud."
    )

    with st.form("single_input"):

        col1, col2 = st.columns(2)

        with col1:
            trans_date_trans_time = st.text_input(
                "Transaction DateTime",
                value="2020-06-21 12:14:25"
            )
            cc_num = st.text_input(
                "Dummy Card Number",
                value="4000000000000000",
                help="Use fictional sample data only."
            )
            merchant = st.text_input(
                "Merchant",
                value=get_default_str("merchant", "fraud_Rippin, Kub and Mann")
            )
            category = st.selectbox(
                "Category", get_options("category")
            )
            amt = st.number_input(
                "Transaction Amount",
                min_value=0.0,
                value=50.0
            )
            first_name = st.text_input("First Name", value="John")
            last_name = st.text_input("Last Name", value="Doe")
            gender = st.selectbox("Gender", ["M", "F"])
            dob = st.text_input("Date of Birth", value="1990-01-01")
            job = st.text_input(
                "Job",
                value=get_default_str("job", "Engineer")
            )

        with col2:
            street = st.text_input(
                "Street",
                value=get_default_str("street", "123 Sample St")
            )
            city = st.text_input(
                "City",
                value=get_default_str("city", "New York")
            )
            state = st.selectbox(
                "State", get_options("state")
            )
            zip_code = st.number_input(
                "ZIP Code",
                min_value=0,
                value=get_default_int("zip", 10001),
                step=1
            )
            city_pop = st.number_input(
                "City Population",
                min_value=0,
                value=50000,
                step=100
            )
            lat = st.number_input(
                "Latitude",
                value=get_default_float("lat", 40.7128),
                format="%.6f"
            )
            long_value = st.number_input(
                "Longitude",
                value=get_default_float("long", -74.0060),
                format="%.6f"
            )
            merch_lat = st.number_input(
                "Merchant Latitude",
                value=get_default_float("merch_lat", 40.7128),
                format="%.6f"
            )
            merch_long = st.number_input(
                "Merchant Longitude",
                value=get_default_float("merch_long", -74.0060),
                format="%.6f"
            )
            trans_num = st.text_input(
                "Transaction Number",
                value="TXN_SAMPLE_001"
            )
            unix_time = st.number_input(
                "Unix Time",
                min_value=0,
                value=1371816865,
                step=1
            )

        submitted = st.form_submit_button(
            "Predict Fraud",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame([{
            "trans_date_trans_time": trans_date_trans_time,
            "cc_num": cc_num,
            "merchant": merchant,
            "category": category,
            "amt": amt,
            "first": first_name,
            "last": last_name,
            "gender": gender,
            "street": street,
            "city": city,
            "state": state,
            "zip": zip_code,
            "lat": lat,
            "long": long_value,
            "city_pop": city_pop,
            "job": job,
            "dob": dob,
            "trans_num": trans_num,
            "unix_time": unix_time,
            "merch_lat": merch_lat,
            "merch_long": merch_long
        }])

        try:
            with st.spinner("Running prediction..."):
                prediction = pipe.predict(input_df)[0]
                probabilities = get_fraud_probability(
                    pipe, input_df
                )

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error(
                    "⚠️ Fraudulent Transaction Detected"
                )
            else:
                st.success(
                    "✅ Legitimate Transaction"
                )

            if probabilities is not None:
                st.metric(
                    "Fraud Probability",
                    f"{probabilities[0] * 100:.2f}%"
                )

            st.caption(
                "This is an academic ML prediction, "
                "not a confirmed financial decision."
            )

        except Exception as e:
            st.error(
                "Prediction failed. Please check the "
                "input values and model requirements."
            )
            st.exception(e)


# ==========================================
# ABOUT PROJECT
# ==========================================
else:

    st.header("📘 About the Project")

    st.write("""
**Project Title:** Automated Credit Card Fraud
Detection System Using Machine Learning

**Objective:**

To analyse financial transaction data and identify
potentially fraudulent transactions using a trained
machine-learning pipeline.

**Technologies Used:**
- Python
- Streamlit
- Pandas
- Scikit-learn
- Plotly

**Main Features:**
1. CSV Batch Prediction
2. Single Transaction Prediction
3. Fraud Probability
4. Interactive Dashboard
5. Prediction Report Download

**Limitations:**

Model predictions depend on the training dataset
and model quality. This academic application is
not a production banking security system.
""")
