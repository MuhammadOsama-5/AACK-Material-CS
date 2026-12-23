# Lab 12: Bicycle Demand Prediction Website

**Name:** Muhammad Osama Khattak
**Reg#:** 235140
**Course:** Data Science Lab (CS-402L)

## 1. User and decision

The user is a bicycle rental operator. For a given hour, they need to decide whether to arrange extra bicycles.

The website answers two questions from the same inputs:

1. How many rentals should I expect in this hour? (Linear Regression)
2. Is demand likely to reach 100 or more? (Decision Tree)

**Cutoff:** 100 rentals per hour. This is a scenario assumption: the operator has 100 bicycles, so at 100 rentals they may run out.

**Inputs:** hour, day of week, month, public holiday, temperature (°C) and humidity (%). All are known in advance or available from a weather forecast.

## 2. Dataset

- **Source:** Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
- **File:** `hour.csv`, one row per hour, 2011 to 2012, Capital Bikeshare
- **License:** CC BY 4.0
- **Target:** `cnt`, rentals per hour
- **Units:** `temp` is converted back to °C with `temp * 47 - 8`, and `hum` to % with `hum * 100`

Place the CSV at `data/hour.csv`.

## 3. How to run

```
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open the local URL shown in the terminal. Press Ctrl+C to stop.

## 4. Pandas findings

- 17,379 rows and 17 columns
- No missing values and no repeated rows
- **Cleaning decision:** 22 rows on 2011-03-10 have 0% humidity, which is not realistic outdoors. I treated it as a sensor failure. The rental counts are still useful, so I kept the rows and marked only the humidity as missing. The pipeline fills it with the training median.
- **Rows before cleaning:** 17,379. **Rows after cleaning:** 17,379.
- **Columns not used:** `casual` and `registered` add up to the target, so they would reveal the answer. `instant` is only an identifier.
- **Pattern found:** in the training rows, median rentals are 281 at 8 AM and 356 at 5 PM, but only 5 at 3 AM. Demand goes up and down twice in a day, so I used hour as a category instead of a plain number.

## 5. Data split

The website predicts future hours, so I split by time (oldest to newest, whole days). All models use the same split.

| Part | Dates | Rows | Below 100 | 100 or more |
|---|---|---|---|---|
| Train (60%) | 2011-01-01 to 2012-03-13 | 10,389 | 4,871 | 5,518 |
| Validation (20%) | 2012-03-14 to 2012-08-06 | 3,502 | 1,022 | 2,480 |
| Test (20%) | 2012-08-07 to 2012-12-31 | 3,488 | 1,117 | 2,371 |

The random seed for the models is 42.

## 6. Regression and baseline

| Model | Validation MAE | Test MAE |
|---|---|---|
| Baseline (always predicts the training median, 110) | 199.5 rentals | 188.6 rentals |
| Linear Regression | 115.4 rentals | 117.0 rentals |

Linear Regression has a lower error than the baseline.

## 7. Classifier comparison

**Primary metric: recall.** A missed shortage means customers leave without a bicycle. An unnecessary delivery only costs one trip. So missing an alert is worse. I also required precision of at least 0.80, so that a model cannot win by always giving an alert.

All four classifiers use `class_weight="balanced"`.

| Classifier | Key settings | Validation recall | Validation precision | Trade-off |
|---|---|---|---|---|
| Logistic Regression | C=1.0, scaled inputs | 0.892 | 0.968 | Simple, but misses the most alerts (267) |
| **Decision Tree** | max_depth=8, min_samples_leaf=20 | **0.969** | 0.924 | Misses the fewest (76), but gives the most false alerts (198) |
| Random Forest | 200 trees, min_samples_leaf=5 | 0.917 | 0.969 | Few false alerts, but misses 206 |
| Support Vector Machine (SVM) | RBF kernel, C=1.0, scaled inputs | 0.897 | 0.983 | Fewest false alerts (38), but misses 255 |

**Selected: Decision Tree**, because it has the highest recall and its precision is above 0.80.

## 8. Final test results

The test rows were used once, after the model was selected.

- Decision Tree recall: **0.868**
- Decision Tree precision: **0.932**

| | Predicted: no alert | Predicted: alert |
|---|---|---|
| **Actual: no alert** | 968 | 149 |
| **Actual: alert** | 314 | 2,057 |

Recall is lower on the test rows than on validation (0.969). The test period covers different months, so the validation score was too optimistic for it.

## 9. Website checks

| Test | Inputs | Expected | Actual |
|---|---|---|---|
| 1. Below cutoff | 3, Tuesday, January, not a holiday, 2 °C, 60% | Low estimate, no alert | 0 rentals, no alert |
| 2. At or above cutoff | 17, Wednesday, June, not a holiday, 27 °C, 50% | Estimate above 100, alert | 400 rentals, alert |
| 3. Invalid entry | Same as test 2, but hour is 25 | Error naming Hour, old result hidden | "Hour is 25. It must be from 0 to 23.", no result shown |

**Agreement with Python** (`python check_predictions.py`, before rounding):

| Test | Website regression | Python regression | Website class | Python class |
|---|---|---|---|---|
| 1 | -27.082488 | -27.082488 | 0 | 0 |
| 2 | 400.105602 | 400.105602 | 1 | 1 |

In test 1 the linear model gives a negative number. Rentals cannot be negative, so the website shows 0.

### Screenshots

**Test 1: below cutoff**

![Below cutoff](screenshots/1_below.png)

Values before rounding:

![Values before rounding](screenshots/1_below_values.png)

**Test 2: at or above cutoff**

![Above cutoff](screenshots/2_above.png)

Values before rounding:

![Values before rounding](screenshots/2_above_values.png)

**Test 3: invalid entry**

![Invalid entry](screenshots/3_invalid.png)

## 10. One error and limitation

On Wednesday 14 November 2012 at 7 AM (3.3 °C, 65% humidity) there were **415** rentals. The Decision Tree gave **no alert**, while Linear Regression estimated about **141**. The two results disagreed and the alert was wrong. In this case the website shows a warning, and the user should check recent rentals for the same hour before acting.

**Limitation:** the data is from 2011 to 2012 in one bike-share system, and the average error is about 117 rentals. The operator should compare the result with their own recent data.
