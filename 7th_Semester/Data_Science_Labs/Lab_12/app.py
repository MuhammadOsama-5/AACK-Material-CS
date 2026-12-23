"""Lab 12 - bicycle demand website.  Run:  python -m streamlit run app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model" / "models.joblib"
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
            "Saturday"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

st.set_page_config(page_title="Bicycle Demand Planner", page_icon="🚲")


@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)


def find_errors(hour, weekday, month, temperature, humidity):
    """Return one message for every field that needs correction."""
    errors = []
    if hour is None:
        errors.append("**Hour** is missing. Enter a whole number from 0 to 23.")
    elif not 0 <= hour <= 23:
        errors.append(f"**Hour** is {hour}. It must be from 0 to 23.")
    if weekday is None:
        errors.append("**Day of week** is missing. Choose a day.")
    if month is None:
        errors.append("**Month** is missing. Choose a month.")
    if temperature is None:
        errors.append("**Temperature** is missing. Enter a value from -8 to 39 °C.")
    elif not -8 <= temperature <= 39:
        errors.append(f"**Temperature** is {temperature} °C. It must be from -8 to 39 °C.")
    if humidity is None:
        errors.append("**Humidity** is missing. Enter a value from 1 to 100 %.")
    elif not 1 <= humidity <= 100:
        errors.append(f"**Humidity** is {humidity} %. It must be from 1 to 100 %.")
    return errors


st.title("🚲 Bicycle Demand Planner")
st.write(
    "**Who is this for?** A bicycle rental operator deciding whether to arrange "
    "extra bicycles for a particular hour."
)
st.info(
    "**What does the cutoff mean?** The operator has 100 bicycles. If 100 or more "
    "rentals are expected in one hour, bicycles may run out, so an alert is shown."
)

if not MODEL_PATH.exists():
    st.error("Model file not found. Run `python train_model.py` first.")
    st.stop()
models = load_models()

with st.form("inputs"):
    st.subheader("Date and time")
    left, right = st.columns(2)
    hour = left.number_input("Hour (24-hour clock, 0 to 23)", value=None, step=1,
                             placeholder="e.g. 17 for 5 PM")
    weekday = right.selectbox("Day of week", WEEKDAYS, index=None)
    month = left.selectbox("Month", MONTHS, index=None)
    holiday = right.radio("Public holiday?", ["No", "Yes"], horizontal=True)

    st.subheader("Weather forecast")
    left, right = st.columns(2)
    temperature = left.number_input("Temperature (°C, -8 to 39)", value=None,
                                    step=0.5, format="%.1f", placeholder="e.g. 25")
    humidity = right.number_input("Humidity (%, 1 to 100)", value=None,
                                  step=1.0, format="%.1f", placeholder="e.g. 50")
    submitted = st.form_submit_button("Predict", type="primary")

# Results are drawn only after a valid submission, so an invalid one hides them.
if submitted:
    errors = find_errors(hour, weekday, month, temperature, humidity)
    if errors:
        st.error("Please correct the following:\n\n" +
                 "\n".join(f"- {message}" for message in errors))
        st.stop()

    row = pd.DataFrame([{
        "hour": hour,
        "weekday": WEEKDAYS.index(weekday),
        "month": MONTHS.index(month) + 1,
        "holiday": 1 if holiday == "Yes" else 0,
        "temperature_c": temperature,
        "humidity_pct": humidity,
    }])[models["features"]]

    raw_estimate = float(models["regressor"].predict(row)[0])
    alert = int(models["classifier"].predict(row)[0])
    estimate = max(0.0, raw_estimate)   # rentals cannot be negative
    cutoff = models["cutoff"]

    st.subheader("Result")
    left, right = st.columns(2)
    left.metric("Estimated demand", f"{estimate:.0f} rentals per hour")
    left.caption(f"Model: {models['regressor_name']}")
    message = models["class_labels"][alert]
    if alert:
        right.warning(message, icon="⚠️")
    else:
        right.success(message, icon="✅")
    right.caption(f"Model: {models['classifier_name']}")

    if raw_estimate < 0:
        st.caption("The linear model gave a value below zero, so 0 is shown.")

    if (estimate >= cutoff) != bool(alert):
        st.warning(
            "**The two results disagree.** The models learned different objectives: "
            "one estimates a quantity, the other only decides whether demand "
            f"reaches {cutoff}. Before acting, check recent rentals for the same "
            "hour, the weather forecast and any local events."
        )

    st.caption(
        f"**Limitation:** the estimate was wrong by about {models['test_mae']:.0f} "
        "rentals on average in testing. The data is from Washington, D.C. "
        "in 2011-2012, so check it against your own recent rentals."
    )
    with st.expander("Values before rounding (for checking against Python)"):
        st.write(f"Regression output: `{raw_estimate:.6f}`")
        st.write(f"Classifier output: `{alert}`")
        st.dataframe(row, hide_index=True)
