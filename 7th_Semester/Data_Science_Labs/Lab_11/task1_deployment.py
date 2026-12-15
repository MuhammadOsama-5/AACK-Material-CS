"""Lab 11 - Task 1: Deploy a Logistic Regression Subscription Predictor.

Train:  python task1_deployment.py --train
Run:    python -m streamlit run task1_deployment.py
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FOLDER = Path(__file__).resolve().parent
DATA_FILE = FOLDER / "bank.csv"
MODEL_FILE = FOLDER / "logistic_model.joblib"


def train_model():
    # Read the same dataset used in Lab 10.
    df = pd.read_csv(DATA_FILE, sep=";")
    columns = ["age", "balance", "y"]
    print("Dataset rows:", len(df))

    # LLM suggestion: use isna().sum() and an equality check.
    print("Missing values:\n", df[columns].isna().sum())
    print("Zero balances:", (df["balance"] == 0).sum())

    # Verify the suggested checks independently on the actual data.
    print("Missing balance (check):", len(df) - df["balance"].count())
    print("Zero balances (check):", len(df[df["balance"] == 0]))

    # Zero is a possible real balance, not automatically missing data.
    # Keep zeros; remove only rows missing a required value for this lab.
    df = df.dropna(subset=columns)
    print("Rows after cleaning:", len(df))

    # Train a pipeline so scaling is saved with the classifier.
    X = df[["age", "balance"]]
    y = df["y"].map({"no": 0, "yes": 1})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = Pipeline([
        ("scale", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])
    model.fit(X_train, y_train)
    print("Training:", len(X_train), "Testing:", len(X_test))
    print("Test accuracy:", round(model.score(X_test, y_test), 3))

    # Save the fitted pipeline for later use.
    joblib.dump(model, MODEL_FILE)
    print("Model saved:", MODEL_FILE.name)


def show_app():
    import streamlit as st

    st.title("Bank Subscription Predictor")
    st.write("Enter the customer's age and account balance.")

    # On the first run, train only if the saved model is missing.
    if not MODEL_FILE.exists():
        if not DATA_FILE.exists():
            st.error("Place bank.csv beside your Python file, then rerun.")
            st.stop()
        train_model()

    # Load only a model file that you created or trust.
    model = joblib.load(MODEL_FILE)
    age = st.number_input("Age", min_value=18, max_value=100, value=35)
    balance = st.number_input("Balance (EUR)", value=1000, step=100)

    # Use the same feature names as the training data.
    if st.button("Predict"):
        customer = pd.DataFrame({"age": [age], "balance": [balance]})
        prediction = model.predict(customer)[0]
        probability = model.predict_proba(customer)[0][1]
        st.write("Prediction:", "Yes" if prediction == 1 else "No")
        st.write(f"Probability of subscription (Yes): {probability:.2%}")


if __name__ == "__main__":
    if "--train" in sys.argv:
        if not DATA_FILE.exists():
            sys.exit("Place bank.csv beside your Python file before training.")
        train_model()
    else:
        show_app()
