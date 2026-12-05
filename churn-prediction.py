import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def generate_customer_data(n_samples: int = 1000) -> pd.DataFrame:
    np.random.seed(42)
    tenure = np.random.randint(1, 72, n_samples)
    monthly_charges = np.round(np.random.uniform(20, 120, n_samples), 2)
    contract_type = np.random.choice([0, 1, 2], n_samples, p=[0.5, 0.3, 0.2])
    support_calls = np.random.poisson(1.5, n_samples)

    high_risk = ((contract_type == 0) & (monthly_charges > 75) & (tenure < 24)) | (
        support_calls >= 3
    )
    noise = np.random.rand(n_samples) < 0.12
    churn = np.where(noise, 1 - high_risk.astype(int), high_risk.astype(int))

    return pd.DataFrame(
        {
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "contract_type": contract_type,
            "support_calls": support_calls,
            "churn": churn,
        }
    )


def evaluate_model(name: str, y_true: pd.Series, y_pred: np.ndarray) -> None:
    print(f"\n{name} Results")
    print("-" * 35)
    print(f"Accuracy  : {accuracy_score(y_true, y_pred) * 100:.2f}%")
    print(f"Precision : {precision_score(y_true, y_pred) * 100:.2f}%")
    print(f"Recall    : {recall_score(y_true, y_pred) * 100:.2f}%")
    print(f"F1-Score  : {f1_score(y_true, y_pred) * 100:.2f}%")
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


def main() -> None:
    df = generate_customer_data()
    X = df.drop("churn", axis=1)
    y = df["churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr_model = LogisticRegression(random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    evaluate_model("Logistic Regression", y_test, lr_model.predict(X_test_scaled))

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    evaluate_model("Random Forest Classifier", y_test, rf_model.predict(X_test))


if __name__ == "__main__":
    main()
