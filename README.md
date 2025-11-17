# Interpretable Machine Learning for Credit Risk Prediction using SHAP

## Project Description
This project builds a credit risk classification model to predict loan defaults.  
The focus is on both predictive performance and interpretability using SHAP  
(SHapley Additive exPlanations), providing insights into the factors driving  
credit risk. The model can help banks make informed lending decisions  
while maintaining transparency and fairness.

## Dataset
- Dataset: Home Credit Default Risk dataset (Kaggle)
- Includes anonymized customer information, financial history, and loan details
- Key features engineered: debt-to-income ratio, credit utilization
- Target variable: `TARGET` (1 = default, 0 = no default)

## Features & Preprocessing
- Handled missing values for numerical and categorical features
- Encoded categorical variables using one-hot encoding (without sparse output)
- Scaled numeric features using StandardScaler
- Engineered domain-specific features:
  - `debt_to_income` = monthly loan payment / monthly income
  - `credit_utilization` = revolving balance / total balance
- Converted employment length to numeric values for modeling

## Model Training
- Model: XGBoost Classifier
- Hyperparameter tuning: RandomizedSearchCV optimizing AUC
- Evaluation metrics: AUC, Precision, Recall, F1-score
- Train/Test split: 80/20

## Interpretability
- Global feature importance: SHAP summary plots and top 10 features explained
- Local explanations: Selected three loan applications (high risk, low risk, borderline)
  - Generated SHAP force plots and waterfall plots
  - Produced textual explanations for each case

## Outputs / Deliverables
All outputs are saved in the `outputs/` folder:
- `metrics.json` – Test set performance metrics
- `top10_shap_interpretations.json` – Explanation of top features
- `local_explanations.json` – Textual explanations for three sample loans
- SHAP summary plots and waterfall plots
- `best_model.joblib` – Trained XGBoost model

## How to Run
1. Clone the repository
2. Create and activate a virtual environment
3. Install dependencies: `pip install -r requirements.txt`
4. Run the script: `python credit_risk_shap_real.py`

## Key Findings / Executive Summary
- The most important features influencing default risk: `debt_to_income`, FICO score, `interest_rate`
- High debt-to-income and low FICO score increase default probability
- The model balances predictive performance with interpretability, making it suitable for credit risk assessment in a regulatory environment
