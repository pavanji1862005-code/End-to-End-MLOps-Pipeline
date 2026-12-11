
 import os
import sys
import json
import math
import pickle
import random
from datetime import datetime, date, time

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

INDIAN_CITIES = {
    "Jodhpur": ("RJ", 342001, 1500000, 26.2389, 73.0243),
    "Jaipur": ("RJ", 302001, 4000000, 26.9124, 75.7873),
    "Mumbai": ("MH", 400001, 20400000, 19.0760, 72.8777),
    "New Delhi": ("DL", 110001, 18900000, 28.6139, 77.2090),
    "Bengaluru": ("KA", 560001, 12700000, 12.9716, 77.5946),
    "Ahmedabad": ("GJ", 380001, 8200000, 23.0225, 72.5714),
    "Pune": ("MH", 411001, 7400000, 18.5204, 73.8567),
    "Hyderabad": ("TS", 500001, 10500000, 17.3850, 78.4867),
}

INDIAN_MERCHANTS = [
    "fraud_Bharat Mart", "fraud_Desi Electronics", "fraud_Rajasthan Traders",
    "fraud_Metro Fuel Hub", "fraud_Indus Retail", "fraud_Surya Supermarket",
    "fraud_Shakti Stores", "fraud_Deccan Bazaar"
]

INDIAN_FIRST_NAMES = [
    ("Pawan", "M"), ("Rohan", "M"), ("Vikram", "M"), ("Arjun", "M"),
    ("Ananya", "F"), ("Priya", "F"), ("Neha", "F"), ("Kavita", "F")
]

INDIAN_LAST_NAMES = ["Meena", "Sharma", "Verma", "Patel", "Gupta", "Singh", "Joshi", "Rao"]

INDIAN_STREETS = [
    "101 Station Road", "24 MG Road", "18 Residency Road",
    "45 Nehru Nagar", "12 Shastri Nagar", "78 Civil Lines"
]

INDIAN_JOBS = [
    "Software Engineer", "Data Analyst", "Bank Manager",
    "Teacher", "Doctor", "Chartered Accountant", "Business Owner"
]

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


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def get_fraud_probability(model, data):
    if not hasattr(model, "predict_proba"):
        return None

    probabilities = model.predict_proba(data)
    classes = list(model.classes_)

    if 1 in classes:
        return probabilities[:, classes.index(1)]

    return probabilities[:, -1]


def build_sample_txn(mode="Legitimate", randomize=False):
    categories = get_options("category")
    if randomize:
        is_suspicious = random.random() < 0.4
        city = random.choice(list(INDIAN_CITIES.keys()))
        fn, gen = random.choice(INDIAN_FIRST_NAMES)
        ln = random.choice(INDIAN_LAST_NAMES)
        street = random.choice(INDIAN_STREETS)
        job = random.choice(INDIAN_JOBS)
        merch = random.choice(INDIAN_MERCHANTS)
        txn_day = date(2026, 12, random.randint(1, 11))
        cc = f"400000000000{random.randint(1000, 9999)}"
        txn_id = f"TXN_IND_{random.randint(1000, 9999)}"
        dob_str = f"{random.randint(1975, 2003)}-{random.randint(1, 12):02d}-{random.randint(1, 28):02d}"
    else:
        is_suspicious = (mode == "Suspicious High-Risk Transaction")
        city = "Jodhpur"
        fn, gen = "Pawan", "M"
        ln = "Meena"
        street = "101 Station Road"
        job = "Software Engineer"
        merch = "fraud_Desi Electronics" if is_suspicious else "fraud_Bharat Mart"
        txn_day = date(2026, 12, 1)
        cc = "4000000000001001"
        txn_id = "TXN_IND_9001" if is_suspicious else "TXN_IND_1001"
        dob_str = "2005-06-18"

    city_state, city_pin, city_pop, city_lat, city_lon = INDIAN_CITIES[city]

    if is_suspicious:
        txn_tm = time(random.choice([0, 1, 2, 23]) if randomize else 1, random.randint(0, 59) if randomize else 42)
        amt = round(random.uniform(650.0, 1850.0), 2) if randomize else 1285.75
        preferred_cats = [c for c in ["shopping_net", "misc_net", "grocery_pos"] if c in categories]
        cat = random.choice(preferred_cats) if preferred_cats else categories[0]
        offset_lat = (random.choice([-1, 1]) * round(random.uniform(0.75, 1.30), 6)) if randomize else 0.95
        offset_lon = (random.choice([-1, 1]) * round(random.uniform(0.75, 1.30), 6)) if randomize else 0.90
    else:
        txn_tm = time(random.randint(9, 19) if randomize else 14, random.randint(0, 59) if randomize else 15)
        amt = round(random.uniform(8.0, 95.0), 2) if randomize else 45.50
        preferred_cats = [c for c in ["grocery_pos", "food_dining", "gas_transport", "home"] if c in categories]
        cat = random.choice(preferred_cats) if preferred_cats else categories[0]
        offset_lat = round(random.uniform(-0.02, 0.02), 6) if randomize else 0.008
        offset_lon = round(random.uniform(-0.02, 0.02), 6) if randomize else 0.008

    return {
        "city": city,
        "state": city_state,
        "zip": city_pin,
        "city_pop": city_pop,
        "lat": city_lat,
        "long": city_lon,
        "merch_lat": round(city_lat + offset_lat, 6),
        "merch_long": round(city_lon + offset_lon, 6),
        "txn_date": txn_day,
        "txn_time": txn_tm,
        "amt": amt,
        "merchant": merch,
        "category": cat,
        "trans_num": txn_id,
        "cc_num": cc,
        "first": fn,
        "last": ln,
        "gender": gen,
        "dob": dob_str,
        "job": job,
        "street": street,
    }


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

    if "sample_txn" not in st.session_state:
        st.session_state["sample_txn"] = build_sample_txn("Legitimate Indian Transaction")
        st.session_state["last_preset"] = "Legitimate Indian Transaction"

    ctrl1, ctrl2 = st.columns([3, 1])

    with ctrl1:
        preset = st.radio(
            "Quick Sample Preset",
            ["Legitimate Indian Transaction", "Suspicious High-Risk Transaction"],
            horizontal=True
        )
        if preset != st.session_state.get("last_preset"):
            st.session_state["sample_txn"] = build_sample_txn(preset)
            st.session_state["last_preset"] = preset

    with ctrl2:
        st.write("")
        if st.button("🎲 Randomize Sample", use_container_width=True):
            st.session_state["sample_txn"] = build_sample_txn(randomize=True)

    s = st.session_state["sample_txn"]
    categories = get_options("category")
    city_list = list(INDIAN_CITIES.keys())

    selected_city = st.selectbox(
        "Customer City (Auto-fills State, PIN & Coordinates)",
        city_list,
        index=city_list.index(s["city"]) if s["city"] in city_list else 0
    )
    city_state, city_pin, city_pop_default, city_lat, city_lon = INDIAN_CITIES[selected_city]

    # Adjust coordinates when city selector changes manually
    if selected_city != s["city"]:
        lat_diff = s["merch_lat"] - s["lat"]
        lon_diff = s["merch_long"] - s["long"]
        s["city"] = selected_city
        s["state"] = city_state
        s["zip"] = city_pin
        s["city_pop"] = city_pop_default
        s["lat"] = city_lat
        s["long"] = city_lon
        s["merch_lat"] = round(city_lat + lat_diff, 6)
        s["merch_long"] = round(city_lon + lon_diff, 6)

    cat_index = categories.index(s["category"]) if s["category"] in categories else 0

    with st.form("single_input"):

        st.subheader("1. Transaction & Merchant Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            txn_date = st.date_input("Transaction Date", value=s["txn_date"])
            txn_time = st.time_input("Transaction Time", value=s["txn_time"])
            amt = st.number_input("Transaction Amount", min_value=0.0, value=float(s["amt"]), step=10.0)

        with c2:
            merchant = st.text_input("Merchant Name", value=s["merchant"])
            category = st.selectbox("Category", categories, index=cat_index)
            trans_num = st.text_input("Transaction Reference ID", value=s["trans_num"])

        with c3:
            cc_num = st.text_input(
                "Dummy Card Number",
                value=s["cc_num"],
                help="Use fictional sample data only."
            )
            merch_lat = st.number_input("Merchant Latitude", value=float(s["merch_lat"]), format="%.6f")
            merch_long = st.number_input("Merchant Longitude", value=float(s["merch_long"]), format="%.6f")

        st.subheader("2. Cardholder Profile & Location")
        p1, p2, p3 = st.columns(3)

        with p1:
            first_name = st.text_input("First Name", value=s["first"])
            last_name = st.text_input("Last Name", value=s["last"])
            gender = st.selectbox("Gender", ["M", "F"], index=0 if s["gender"] == "M" else 1)
            dob = st.text_input("Date of Birth (YYYY-MM-DD)", value=s["dob"])

        with p2:
            job = st.text_input("Occupation", value=s["job"])
            street = st.text_input("Street Address", value=s["street"])
            state = st.text_input("State Code", value=s["state"])
            zip_code = st.number_input("PIN Code", min_value=0, value=int(s["zip"]), step=1)

        with p3:
            city_pop = st.number_input("City Population", min_value=0, value=int(s["city_pop"]), step=10000)
            lat = st.number_input("Customer Latitude", value=float(s["lat"]), format="%.6f")
            long_value = st.number_input("Customer Longitude", value=float(s["long"]), format="%.6f")

        submitted = st.form_submit_button(
            "Analyze Transaction",
            use_container_width=True
        )

    if submitted:
        dt_combined = datetime.combine(txn_date, txn_time)
        trans_date_trans_time = dt_combined.strftime("%Y-%m-%d %H:%M:%S")
        unix_time = int(dt_combined.timestamp())
        distance_km = haversine_km(lat, long_value, merch_lat, merch_long)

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
            "city": selected_city,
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
            with st.spinner("Evaluating transaction risk..."):
                prediction = pipe.predict(input_df)[0]
                probabilities = get_fraud_probability(pipe, input_df)

            st.subheader("Risk Assessment Result")

            if prediction == 1:
                st.error("⚠️ Fraudulent Transaction Detected")
            else:
                st.success("✅ Legitimate Transaction")

            r1, r2, r3, r4 = st.columns(4)
            prob_pct = float(probabilities[0] * 100) if probabilities is not None else (100.0 if prediction == 1 else 0.0)
            risk_level = "High" if prob_pct >= 70 else ("Medium" if prob_pct >= 30 else "Low")

            r1.metric("Verdict", "Fraud" if prediction == 1 else "Legitimate")
            r2.metric("Fraud Probability", f"{prob_pct:.2f}%")
            r3.metric("Risk Level", risk_level)
            r4.metric("Merchant Distance", f"{distance_km:.1f} km")

            st.caption(
                f"Evaluated {trans_num} for {first_name} {last_name} ({selected_city}, {state}) "
                f"at {trans_date_trans_time}. Academic ML prediction only."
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
