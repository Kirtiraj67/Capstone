import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

FEATURE_COLS = [
    "block_idx",
    "start_hour",
    "duration_hours",
    "trains_affected",
    "high_priority_trains",
    "priority_weight_sum",
    "is_peak_hour",
]


def train_and_save_models():
    df = pd.read_csv("historical_maintenance.csv")

    X = df[FEATURE_COLS]
    y_delay = df["total_delay_min"]
    y_conflict = df["has_conflict"]

    X_train, X_test, yd_train, yd_test, yc_train, yc_test = train_test_split(
        X, y_delay, y_conflict, test_size=0.2, random_state=42
    )

    # 1. Delay Prediction Model (Regression)
    delay_model = RandomForestRegressor(
        n_estimators=150, max_depth=12, random_state=42
    )
    delay_model.fit(X_train, yd_train)
    yd_pred = delay_model.predict(X_test)

    print("--- Delay Prediction Model ---")
    print(f"MAE : {mean_absolute_error(yd_test, yd_pred):.2f} minutes")
    print(f"R2  : {r2_score(yd_test, yd_pred):.4f}")

    # 2. Operational Conflict Model (Classification)
    conflict_model = RandomForestClassifier(
        n_estimators=150, max_depth=10, random_state=42
    )
    conflict_model.fit(X_train, yc_train)
    yc_pred = conflict_model.predict(X_test)

    print("\n--- Conflict Risk Model ---")
    print(f"Accuracy: {accuracy_score(yc_test, yc_pred) * 100:.2f}%")

    # Save compressed models for backend API / optimizer
    joblib.dump(delay_model, "delay_model.joblib", compress=3)
    joblib.dump(conflict_model, "conflict_model.joblib", compress=3)
    print("\nModels saved: delay_model.joblib, conflict_model.joblib")


if __name__ == "__main__":
    train_and_save_models()
