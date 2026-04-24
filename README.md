# Credit Risk Prediction

A machine learning web application that predicts whether a loan applicant is a **Good** or **Bad** credit risk, using the German Credit Dataset.

## Overview

This project trains and compares multiple classification models on historical German credit data, then serves the best-performing model through an interactive Streamlit web app.

## Demo

Enter applicant details (age, job, housing, savings, credit amount, duration) and get an instant credit risk prediction.

## Project Structure

```
credit_risk_modelling/
├── analysis_model.ipynb          # EDA and model training notebook
├── app.py                        # Streamlit web app
├── german_credit_data.csv        # Source dataset (1000 records)
├── extra_trees_credit_model.pkl  # Trained Extra Trees model
├── Sex_encoder.pkl               # Label encoders for categorical features
├── Housing_encoder.pkl
├── Saving accounts_encoder.pkl
├── Checking account_encoder.pkl
└── target_encoder.pkl
```

## Dataset

- **Source:** German Credit Dataset
- **Records:** 1,000 applicants (after dropping rows with missing values: 522 usable records)
- **Target:** `Risk` — `good` (lower risk) or `bad` (higher risk)
- **Class distribution:** ~56% good, ~44% bad

**Features used for prediction:**

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Applicant age (19–75) |
| Sex | Categorical | male / female |
| Job | Numeric | Job skill level (0–3) |
| Housing | Categorical | own / free / rent |
| Saving accounts | Categorical | little / moderate / rich / quite rich |
| Checking account | Categorical | little / moderate / rich |
| Credit amount | Numeric | Loan amount in DM |
| Duration | Numeric | Loan duration in months |

## Model Selection

Four classifiers were trained and tuned with `GridSearchCV` (5-fold CV):

| Model | Test Accuracy |
|---|---|
| Decision Tree | 56.2% |
| Random Forest | 61.0% |
| XGBoost | 61.9% |
| **Extra Trees** | **65.7%** |

The **Extra Trees Classifier** achieved the best accuracy and was saved as the production model.

Best hyperparameters: `max_depth=10`, `min_samples_leaf=2`, `min_samples_split=10`, `n_estimators=100`, `class_weight='balanced'`.

## Setup

**Prerequisites:** Python 3.8+

```bash
pip install streamlit pandas scikit-learn xgboost joblib
```

**Run the app:**

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

1. Fill in the applicant's details in the sidebar form
2. Click **Predict**
3. The app returns either **Credit Risk: Good** or **Credit Risk: Bad**

## Notebook

`analysis_model.ipynb` covers:
- Exploratory data analysis (distributions, correlations, risk breakdowns by feature)
- Data preprocessing and label encoding
- Model training with GridSearchCV
- Model comparison and final model export
