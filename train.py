import os
import pickle
import pandas as pd
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, log_loss)

DATASET_URL = "https://drive.google.com/uc?id=1Gho4uw2E8ZKj_HMxXJyrekGm6BJBLQ1e"

print("Carregando dataset...")
dataset = pd.read_csv(DATASET_URL)

df = dataset.copy()
df = df.drop(columns=["person_id", "country",
                       "sleep_disorder_risk",
                       "cognitive_performance_score"])

ordinal_cols = {
    "mental_health_condition": ["Healthy", "Anxiety", "Depression", "Both"],
    "chronotype":              ["Morning", "Neutral", "Evening"],
}
encoders = {}
for col, order in ordinal_cols.items():
    enc = OrdinalEncoder(categories=[order])
    df[col] = enc.fit_transform(df[[col]])
    encoders[col] = enc

df = pd.get_dummies(df, columns=["gender", "occupation", "season", "day_type"],
                    drop_first=True)

df["sleep_quality_x_duration"] = df["sleep_quality_score"] * df["sleep_duration_hrs"]
df["stress_x_work_hours"]      = df["stress_score"] * df["work_hours_that_day"]
df["latency_x_wake_episodes"]  = df["sleep_latency_mins"] * df["wake_episodes_per_night"]
df["rem_plus_deep"]            = df["rem_percentage"] + df["deep_sleep_percentage"]

y = df["felt_rested"]
X = df.drop("felt_rested", axis=1)
feature_columns = X.columns.tolist()
ohe_columns = [c for c in feature_columns
               if c.startswith(("gender_", "occupation_", "season_", "day_type_"))]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

print(f"Treino: {X_train.shape} | Teste: {X_test.shape}")

print("\n[1/3] Logistic Regression...")
model_lr = LogisticRegression(class_weight="balanced", max_iter=1000)
model_lr.fit(X_train_s, y_train)
pred_lr = model_lr.predict(X_test_s)

print("[2/3] Random Forest...")
param_dist = {
    "n_estimators":      [200, 300],
    "max_depth":         [None, 20, 30],
    "min_samples_split": [5, 10],
    "min_samples_leaf":  [10, 20, 40],
    "max_features":      ["sqrt", 0.5],
}
search = RandomizedSearchCV(
    RandomForestClassifier(class_weight="balanced", random_state=42),
    param_distributions=param_dist,
    n_iter=15, cv=3, scoring="f1",
    random_state=42, n_jobs=-1,
)
search.fit(X_train_s, y_train)
model_rf = search.best_estimator_
pred_rf  = model_rf.predict(X_test_s)
print("  Melhores params:", search.best_params_)

print("[3/3] HistGradientBoosting...")
model_hgb = HistGradientBoostingClassifier(
    max_iter=300, learning_rate=0.05,
    max_leaf_nodes=31, min_samples_leaf=20,
    l2_regularization=1.0, random_state=42,
)
model_hgb.fit(X_train, y_train)
pred_hgb = model_hgb.predict(X_test)

def calc_metrics(y_true, y_pred, y_proba):
    return {
        "Accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
        "LogLoss":   round(log_loss(y_true, y_proba), 4),
    }

metrics = {
    "Logistic Regression":    calc_metrics(y_test, pred_lr,  model_lr.predict_proba(X_test_s)),
    "Random Forest":          calc_metrics(y_test, pred_rf,  model_rf.predict_proba(X_test_s)),
    "Hist Gradient Boosting": calc_metrics(y_test, pred_hgb, model_hgb.predict_proba(X_test)),
}

print("\nMétricas:")
for name, m in metrics.items():
    print(f"  {name}: {m}")

rf_importances = (
    pd.Series(model_rf.feature_importances_, index=feature_columns)
    .sort_values(ascending=False)
    .head(15)
)

os.makedirs("models", exist_ok=True)

artifacts = {
    "models/logistic_regression.pkl":    model_lr,
    "models/random_forest.pkl":          model_rf,
    "models/hist_gradient_boosting.pkl": model_hgb,
    "models/scaler.pkl":                 scaler,
    "models/feature_columns.pkl":        feature_columns,
    "models/ohe_columns.pkl":            ohe_columns,
    "models/ordinal_encoders.pkl":       encoders,
    "models/metrics.pkl":                metrics,
    "models/rf_importances.pkl":         rf_importances,
}

for path, obj in artifacts.items():
    with open(path, "wb") as f:
        pickle.dump(obj, f)
    print(f"Salvo: {path}")

print("\nConcluido.")
