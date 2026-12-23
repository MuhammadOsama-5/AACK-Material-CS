from pathlib import Path

import joblib
import pandas as pd

models = joblib.load(Path(__file__).resolve().parent / "model" / "models.joblib")

cases = {
    "Test 1 - quiet hour (3 AM, Tuesday, January, 2 C, 60 %)":
        dict(hour=3, weekday=2, month=1, holiday=0, temperature_c=2.0, humidity_pct=60.0),
    "Test 2 - busy hour (5 PM, Wednesday, June, 27 C, 50 %)":
        dict(hour=17, weekday=3, month=6, holiday=0, temperature_c=27.0, humidity_pct=50.0),
}
for name, values in cases.items():
    row = pd.DataFrame([values])[models["features"]]
    print(name)
    print(f"  Regression output: {models['regressor'].predict(row)[0]:.6f}")
    print(f"  Classifier output: {models['classifier'].predict(row)[0]}\n")
