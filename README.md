# End-to-End Machine Learning Pipeline (MLOps-Inspired System)

An industry-style machine learning project demonstrating an end-to-end ML workflow including data ingestion, exploratory data analysis (EDA), data validation, feature engineering, model training, evaluation, and a live interactive inference application.

## Live Application

- **Streamlit App:** [https://end-to-end-mlops-pipeline-xpn38ves3wsxds9o3zyuel.streamlit.app/](https://end-to-end-mlops-pipeline-xpn38ves3wsxds9o3zyuel.streamlit.app/)
- **GitHub Repository:** [https://github.com/pavanji1862005-code/End-to-End-MLOps-Pipeline](https://github.com/pavanji1862005-code/End-to-End-MLOps-Pipeline)

## Problem Statements

1. **Customer Churn Prediction** (Telecom Churn Dataset — classification, customer retention analytics): Predict whether a telecom customer is likely to leave the service to support targeted retention strategies and reduce churn-related revenue loss.
2. **Credit Card Fraud Detection** (Credit Card Fraud Dataset — imbalanced classification, financial fraud detection): Detect fraudulent financial transactions using ML models to reduce financial fraud risk and improve transaction security.

## System Architecture & Pipeline Overview

Raw Data -> Exploratory Data Analysis -> Data Ingestion -> Data Validation -> Feature Engineering -> Scikit-learn Pipeline -> Model Training -> Model Evaluation -> Streamlit Inference Application

### Pipeline Stages
1. **Data Ingestion:** Load raw datasets, train-test split, and store processed artifacts.
2. **Data Validation:** Schema validation, missing value checks, and data consistency checks.
3. **Feature Engineering:** Categorical encoding, numerical scaling, and feature transformation pipeline.
4. **Model Training & Evaluation:** Train multiple ML models, hyperparameter tuning, performance comparison, and best model serialization (`pipeline.pkl`).
5. **Streamlit Deployment:** Interactive single-transaction prediction (with Indian presets & random sample generator) and batch CSV prediction dashboard.

## Project Status (Version 1)

- **Completed Components:** Data ingestion and preprocessing pipeline, EDA notebooks, feature engineering pipeline, model training and evaluation pipeline, Scikit-learn pipeline integration, unit tests (`tests/`), and Streamlit UI (`streamlit_app/`).
- **Work in Progress (MLOps Layer):** FastAPI deployment layer (`api/main.py`), MLflow experiment tracking stabilization (`mlflow.db`), Evidently AI monitoring and drift detection, Docker containerization (`docker/docker.yml`), and CI/CD pipeline improvements.

## Technology Stack

- **Data Science & ML:** Python, Pandas, NumPy, Scikit-learn, XGBoost, LightGBM, SHAP
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Serving & UI:** Streamlit, FastAPI, Uvicorn
- **MLOps & Testing:** MLflow, Evidently AI, Pytest, Docker, GitHub Actions

## Local Setup

git clone https://github.com/pavanji1862005-code/End-to-End-MLOps-Pipeline.git
cd End-to-End-MLOps-Pipeline
pip install -r streamlit_app/requirements.txt
streamlit run streamlit_app/app.py
