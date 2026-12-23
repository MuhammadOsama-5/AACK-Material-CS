from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (confusion_matrix, mean_absolute_error,
                             precision_score, recall_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "data" / "hour.csv"
MODEL_PATH = ROOT / "model" / "models.joblib"

SEED = 42
CUTOFF = 100            # bicycles available at the station (scenario assumption)
MIN_PRECISION = 0.80    # stops us choosing a model that simply always alerts
CATEGORICAL = ["hour", "weekday", "month", "holiday"]
NUMERIC = ["temperature_c", "humidity_pct"]
FEATURES = CATEGORICAL + NUMERIC


def heading(text):
    print(f"\n{'=' * 64}\n{text}\n{'=' * 64}")


def load_and_clean():
    if not CSV_PATH.exists():
        raise SystemExit(f"CSV not found. Put hour.csv here: {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)

    heading("1. INSPECT THE DATA")
    df.info()
    print("\nMissing values per column:")
    print(df.isna().sum())
    print("\nRepeated rows:", df.duplicated().sum())
    print("Repeated date + hour:", df.duplicated(["dteday", "hr"]).sum())

    heading("2. CLEANING DECISION")
    print("Rows before cleaning:", len(df))

    bad = df["hum"] == 0
    print("Rows with 0% humidity:", bad.sum(),
          "| date(s):", ", ".join(df.loc[bad, "dteday"].unique()))
    df["hum"] = df["hum"].mask(bad)
    print("Rows after cleaning:", len(df), "(rows kept, humidity set to missing)")

    clean = pd.DataFrame({
        "date": pd.to_datetime(df["dteday"]),
        "hour": df["hr"],
        "weekday": df["weekday"],               # 0 = Sunday ... 6 = Saturday
        "month": df["mnth"],
        "holiday": df["holiday"],               # 1 = public holiday
        "temperature_c": df["temp"] * 47 - 8,   # UCI scale: -8 to 39 C
        "humidity_pct": df["hum"] * 100,
        "rentals": df["cnt"],                   # regression target
    })
    clean["alert"] = (clean["rentals"] >= CUTOFF).astype(int)  # class target
    return clean.sort_values(["date", "hour"]).reset_index(drop=True)


def split_by_time(df):
    """60% train, 20% validation, 20% test, oldest to newest, whole days only."""
    days = df["date"].drop_duplicates().tolist()
    first_val = days[int(len(days) * 0.6)]
    first_test = days[int(len(days) * 0.8)]
    train = df[df["date"] < first_val]
    val = df[(df["date"] >= first_val) & (df["date"] < first_test)]
    test = df[df["date"] >= first_test]
    return train, val, test


def make_pipeline(model):
    """Preprocessing and model together, so everything is fitted on train only."""
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
    ])
    return Pipeline([("prep", prep), ("model", model)])


def main():
    df = load_and_clean()

    heading("3. SPLIT IN TIME ORDER")
    train, val, test = split_by_time(df)
    for name, part in [("Train", train), ("Validation", val), ("Test", test)]:
        counts = part["alert"].value_counts()
        print(f"{name:<11}{len(part):>6} rows | {part['date'].min().date()} to "
              f"{part['date'].max().date()} | class 0: {counts[0]:>5} | "
              f"class 1: {counts[1]:>5}")

    heading("4. EXPLORE THE TRAINING ROWS")
    print("Class counts (1 = 100 or more rentals):")
    print(train["alert"].value_counts().to_string())
    print("\nRentals by hour of day:")
    print(train.groupby("hour")["rentals"].agg(["count", "median", "mean"])
          .round(1).to_string())

    heading("5. LINEAR REGRESSION vs BASELINE (validation)")
    regressor = make_pipeline(LinearRegression())
    regressor.fit(train[FEATURES], train["rentals"])
    median = train["rentals"].median()
    base_mae = mean_absolute_error(val["rentals"], [median] * len(val))
    reg_mae = mean_absolute_error(val["rentals"], regressor.predict(val[FEATURES]))
    print(f"Baseline (always {median:.0f}) MAE: {base_mae:.1f} rentals per hour")
    print(f"Linear Regression MAE:     {reg_mae:.1f} rentals per hour")

    heading("6. COMPARE FOUR CLASSIFIERS (validation)")
    print("Primary metric, chosen in advance: RECALL")
    print(f"Condition: precision must be at least {MIN_PRECISION:.2f}\n")
    classifiers = {
        "Logistic Regression": LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20, class_weight="balanced",
            random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=5, class_weight="balanced",
            random_state=SEED, n_jobs=-1),
        "Support Vector Machine (SVM)": SVC(
            kernel="rbf", C=1.0, class_weight="balanced"),
    }
    fitted, rows = {}, []
    for name, model in classifiers.items():
        fitted[name] = make_pipeline(model).fit(train[FEATURES], train["alert"])
        pred = fitted[name].predict(val[FEATURES])
        rows.append({"Classifier": name,
                     "Recall": recall_score(val["alert"], pred),
                     "Precision": precision_score(val["alert"], pred),
                     "Missed": int(((val["alert"] == 1) & (pred == 0)).sum()),
                     "False alerts": int(((val["alert"] == 0) & (pred == 1)).sum())})
    table = pd.DataFrame(rows)
    print(table.round(3).to_string(index=False))
    allowed = table[table["Precision"] >= MIN_PRECISION]
    if allowed.empty:
        raise SystemExit("No classifier reached the minimum precision.")
    best = allowed.sort_values("Recall", ascending=False).iloc[0]["Classifier"]
    print("\nSelected classifier:", best)

    heading("7. FINAL TEST (used once)")
    test_base = mean_absolute_error(test["rentals"], [median] * len(test))
    test_mae = mean_absolute_error(test["rentals"], regressor.predict(test[FEATURES]))
    pred = fitted[best].predict(test[FEATURES])
    print(f"Baseline test MAE:          {test_base:.1f} rentals per hour")
    print(f"Linear Regression test MAE: {test_mae:.1f} rentals per hour")
    print(f"{best} test recall:    {recall_score(test['alert'], pred):.3f}")
    print(f"{best} test precision: {precision_score(test['alert'], pred):.3f}")
    print("\nConfusion matrix:")
    print(pd.DataFrame(confusion_matrix(test["alert"], pred),
                       index=["Actual: no alert", "Actual: alert"],
                       columns=["Predicted: no alert", "Predicted: alert"]).to_string())

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "regressor": regressor,
        "regressor_name": "Linear Regression",
        "classifier": fitted[best],
        "classifier_name": best,
        "features": FEATURES,
        "units": {"hour": "0-23", "weekday": "0 = Sunday to 6 = Saturday",
                  "month": "1-12", "holiday": "0 = no, 1 = yes",
                  "temperature_c": "degrees C", "humidity_pct": "%",
                  "target": "rentals per hour"},
        "cutoff": CUTOFF,
        "class_labels": {0: "No alert: below 100 rentals expected",
                         1: "ALERT: 100 or more rentals expected"},
        "test_mae": test_mae,
        "sklearn_version": sklearn.__version__,
    }, MODEL_PATH)
    print(f"\nSaved: {MODEL_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
