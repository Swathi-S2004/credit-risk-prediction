# credit_risk_shap_real.py
import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from xgboost import XGBClassifier
import shap
import matplotlib.pyplot as plt
import joblib
import json

# Create outputs folder
os.makedirs("outputs", exist_ok=True)

##########################
# 1) Load dataset
##########################
DATA_PATH = "data/application_train.csv"

if os.path.exists(DATA_PATH):
    print("Loading real dataset from", DATA_PATH)
    df = pd.read_csv(DATA_PATH)
else:
    # If not found, generate synthetic small dataset
    print("Dataset not found! Generating synthetic dataset.")
    def generate_synthetic_loan_data(n=5000, random_state=42):
        rng = np.random.RandomState(random_state)
        df = pd.DataFrame({
            "AMT_INCOME_TOTAL": np.round(rng.normal(55000, 25000, n)).clip(8000, 300000),
            "AMT_CREDIT": np.round(rng.normal(15000, 10000, n)).clip(500, 100000),
            "AMT_ANNUITY": np.round(rng.normal(5000, 2000, n)).clip(100, 30000),
            "EXT_SOURCE_1": np.clip(rng.normal(0.5,0.2,n),0,1),
            "EXT_SOURCE_2": np.clip(rng.normal(0.5,0.2,n),0,1),
            "EXT_SOURCE_3": np.clip(rng.normal(0.5,0.2,n),0,1),
            "DAYS_BIRTH": -rng.randint(20*365, 70*365, n),
            "DAYS_EMPLOYED": -rng.randint(0, 40*365, n),
            "TARGET": rng.binomial(1,0.1,n),
            "CODE_GENDER": rng.choice(["M","F"], n),
            "NAME_CONTRACT_TYPE": rng.choice(["Cash loans","Revolving loans"], n)
        })
        return df
    df = generate_synthetic_loan_data()

print("Dataset shape:", df.shape)
print(df.head(3).T)

##########################
# 2) Feature engineering
##########################
def engineer_features(df):
    df = df.copy()
    # Debt to income: monthly credit / monthly income
    df["monthly_income"] = df["AMT_INCOME_TOTAL"] / 12
    df["monthly_credit"] = df["AMT_CREDIT"] / 12  # approximation
    df["debt_to_income"] = (df["monthly_credit"] / (df["monthly_income"] + 1)).clip(0, 10)
    
    # Credit utilization: approximated using EXT_SOURCE_1 as proxy if needed
    if "AMT_CREDIT" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
        df["credit_utilization"] = (df["AMT_CREDIT"] / (df["AMT_INCOME_TOTAL"] + 1)).clip(0,10)
    else:
        df["credit_utilization"] = 0.0
    
    return df

df = engineer_features(df)

# Target
TARGET = "TARGET"
y = df[TARGET].astype(int)

# Candidate numeric and categorical features
numeric_features = df.select_dtypes(include=[np.number]).drop(columns=[TARGET]).columns.tolist()
categorical_features = df.select_dtypes(include=['object']).columns.tolist()

X = df.drop(columns=[TARGET])

##########################
# 3) Preprocessing
##########################
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="constant", fill_value="MISSING")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))  # No sparse parameter
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

##########################
# 4) Train/test split
##########################
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("Train:", X_train.shape, "Test:", X_test.shape)

##########################
# 5) Model training
##########################
xgb = XGBClassifier(use_label_encoder=False, eval_metric="logloss", random_state=42, n_jobs=4)
param_dist = {
    "n_estimators": [100, 200],
    "max_depth": [3,5],
    "learning_rate": [0.01,0.05,0.1],
    "subsample": [0.6,0.8,1.0],
    "colsample_bytree": [0.6,0.8,1.0]
}

pipe = Pipeline(steps=[("preprocessor", preprocessor), ("clf", xgb)])
rs = RandomizedSearchCV(
    pipe, {"clf__" + k:v for k,v in param_dist.items()},
    n_iter=10, scoring="roc_auc", cv=3, random_state=42, verbose=1
)

print("Starting RandomizedSearchCV...")
rs.fit(X_train, y_train)

best_model = rs.best_estimator_
joblib.dump(best_model, "outputs/best_model.joblib")

print("Best params:", rs.best_params_)
print("Best CV AUC:", rs.best_score_)

##########################
# 6) Evaluate
##########################
y_pred_proba = best_model.predict_proba(X_test)[:,1]
y_pred = (y_pred_proba >= 0.5).astype(int)

metrics = {
    "AUC": float(np.round(roc_auc_score(y_test, y_pred_proba),4)),
    "Precision": float(np.round(precision_score(y_test, y_pred),4)),
    "Recall": float(np.round(recall_score(y_test, y_pred),4)),
    "F1": float(np.round(f1_score(y_test, y_pred),4)),
    "ConfusionMatrix": confusion_matrix(y_test, y_pred).tolist()
}
print("Test metrics:", metrics)

with open("outputs/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

##########################
# 7) SHAP explanations
##########################
preprocessor_fit = best_model.named_steps["preprocessor"]
xgb_model = best_model.named_steps["clf"]

# Transform X_test
X_test_transformed = preprocessor_fit.transform(X_test)

explainer = shap.TreeExplainer(xgb_model)
shap_values = explainer.shap_values(X_test_transformed)

# Feature names
num_names = numeric_features
cat_names = list(preprocessor_fit.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(categorical_features))
feature_names = num_names + cat_names
print("Number of features after preprocessing:", len(feature_names))

# Global feature importance
mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
shap_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap}).sort_values("mean_abs_shap", ascending=False)
top10 = shap_df.head(10)
print("Top 10 SHAP features:\n", top10)

# Save summary plot
plt.figure(figsize=(8,6))
shap.summary_plot(shap_values, X_test_transformed, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("outputs/shap_summary_plot.png", dpi=150)
plt.close()

# Save mean abs bar
plt.figure(figsize=(8,6))
top = shap_df.head(20).sort_values("mean_abs_shap")
plt.barh(top["feature"], top["mean_abs_shap"])
plt.title("Mean |SHAP value| (top 20)")
plt.tight_layout()
plt.savefig("outputs/shap_mean_abs_bar.png", dpi=150)
plt.close()

# Local explanations for 3 cases
test_df = X_test.reset_index(drop=True).copy()
test_df["y_true"] = y_test.reset_index(drop=True)
test_df["y_proba"] = y_pred_proba
test_df["y_pred"] = y_pred

high_idx = test_df["y_proba"].idxmax()
low_idx = test_df["y_proba"].idxmin()
border_idx = (test_df["y_proba"]-0.5).abs().idxmin()
selected_indices = {"high_risk":high_idx,"low_risk":low_idx,"borderline":border_idx}

local_explanations = {}
for label, idx in selected_indices.items():
    sv = shap_values[idx]
    instance_raw = test_df.loc[idx].drop(["y_true","y_proba","y_pred"])
    x_row_transformed = preprocessor_fit.transform(instance_raw.to_frame().T)
    
    # Force plot (HTML)
    force_html = shap.force_plot(explainer.expected_value, sv, x_row_transformed, feature_names=feature_names, matplotlib=False)
    shap.save_html(f"outputs/force_{label}.html", force_html)
    
    # Waterfall plot
    plt.figure(figsize=(8,4))
    try:
        shap.plots._waterfall.waterfall_legacy(explainer.expected_value, sv, feature_names=feature_names)
        plt.tight_layout()
        plt.savefig(f"outputs/waterfall_{label}.png", dpi=150)
        plt.close()
    except:
        # fallback
        contribs = pd.Series(sv, index=feature_names).abs().sort_values(ascending=False).head(12)
        plt.figure(figsize=(8,4))
        contribs.plot.barh()
        plt.tight_layout()
        plt.savefig(f"outputs/waterfall_{label}.png", dpi=150)
        plt.close()
    
    # Textual explanation
    contribs = pd.Series(sv, index=feature_names).sort_values(key=lambda s: np.abs(s), ascending=False).head(8)
    expl_text = [f"Case: {label} (index {idx})",
                 f"Predicted probability: {test_df.loc[idx,'y_proba']:.3f}, Predicted class: {int(test_df.loc[idx,'y_pred'])}, Actual: {int(test_df.loc[idx,'y_true'])}",
                 "Top contributing features:"]
    for f,v in contribs.items():
        direction = "increases" if v>0 else "decreases"
        reason = "contributes to higher risk" if v>0 else "pushes toward lower risk"
        expl_text.append(f" - {f}: shap={v:.4f} -> {direction} risk ({reason})")
    local_explanations[label] = "\n".join(expl_text)

with open("outputs/local_explanations.json","w") as f:
    json.dump(local_explanations,f,indent=2)

# Top 10 textual interpretation
top10_interpretations = []
for _, row in top10.iterrows():
    top10_interpretations.append({
        "feature": row["feature"],
        "mean_abs_shap": float(np.round(row["mean_abs_shap"],6)),
        "interpretation": f"{row['feature']} has measurable impact on default risk. Higher values may increase risk."
    })
with open("outputs/top10_shap_interpretations.json","w") as f:
    json.dump(top10_interpretations,f,indent=2)

print("All outputs saved in outputs/: metrics, model, SHAP plots, local explanations.")
print("Project ready for GitHub submission!")
