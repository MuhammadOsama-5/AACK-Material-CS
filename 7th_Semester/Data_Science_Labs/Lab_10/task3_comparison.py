# Lab 10 - Task 3: Compare Two Classifiers Fairly
# Muhammad Osama Khattak - 235140

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score
)

lines = []


def show(text=""):
    print(text)
    lines.append(str(text))


# 1. Load data
df = pd.read_csv("bank.csv", sep=";")
show("Task 3: Compare Two Classifiers Fairly")
show("Dataset rows: " + str(len(df)))

# 2. Choose inputs and target
numeric = ["age", "balance", "campaign", "previous"]
categorical = ["job", "education", "housing", "loan"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. 60 / 20 / 20 stratified split
# First take out 20% as the untouched test set.
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
# Then split the remaining 80% into 60% train and 20% validation (0.25 x 80% = 20%).
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp
)
show("Train/validation/test rows: " + str(len(X_train)) + " / "
     + str(len(X_val)) + " / " + str(len(X_test)))


# Same preprocessing steps for every model
def make_preprocessing():
    return ColumnTransformer([
        ("numbers", StandardScaler(), numeric),
        ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
    ])


# 4. Six candidate models
candidates = []
for k in [3, 5, 9]:
    candidates.append(("KNN", "n_neighbors=" + str(k), KNeighborsClassifier(n_neighbors=k)))
for depth in [3, 5, 8]:
    candidates.append(("Decision Tree", "max_depth=" + str(depth),
                       DecisionTreeClassifier(max_depth=depth, random_state=42)))

show()
show("Validation F1-scores of the six candidates:")
best_f1 = -1
best = None
for name, setting, model in candidates:
    pipe = Pipeline([("prepare", make_preprocessing()), ("model", model)])
    pipe.fit(X_train, y_train)
    val_f1 = f1_score(y_val, pipe.predict(X_val), zero_division=0)
    show("  " + (name + " (" + setting + ")").ljust(28) + " F1 = " + format(val_f1, ".3f"))
    if val_f1 > best_f1:
        best_f1 = val_f1
        best = (name, setting, pipe)

name, setting, chosen = best
show()
show("Chosen classifier: " + name + " with " + setting
     + " (validation F1 = " + format(best_f1, ".3f") + ")")

# 5. Evaluate ONLY the chosen pipeline on the untouched test set
predicted = chosen.predict(X_test)
probability = chosen.predict_proba(X_test)[:, 1]
cm = confusion_matrix(y_test, predicted)
recall = recall_score(y_test, predicted, zero_division=0)

show()
show("Final test results:")
show("Confusion matrix (rows = actual, columns = predicted, order: no, yes):")
show(cm)
show("Precision: " + format(precision_score(y_test, predicted, zero_division=0), ".3f"))
show("Recall:    " + format(recall, ".3f"))
show("F1-score:  " + format(f1_score(y_test, predicted, zero_division=0), ".3f"))
show("ROC-AUC:   " + format(roc_auc_score(y_test, probability), ".3f"))

# 6. Conclusion
fn = cm[1][0]
tp = cm[1][1]
show()
show("Conclusion:")
show("The chosen model still has " + str(fn) + " false negatives, meaning it missed "
     + str(fn) + " of the " + str(fn + tp) + " customers who actually subscribed.")
show("Its recall of " + format(recall, ".3f") + " is low, so the bank would miss most real subscribers "
     + "if it only called the customers this model predicts as yes.")
show("Because 'yes' is rare in this data, recall matters more than accuracy here, "
     + "and better features or class balancing would be needed to raise it.")

# 7. Save output to text file
with open("task3_results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
