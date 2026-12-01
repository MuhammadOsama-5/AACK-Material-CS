# Lab 10 - Task 2: Decision Tree Client Classifier
# Muhammad Osama Khattak - 235140

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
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
show("Task 2: Decision Tree Client Classifier")
show("Dataset rows: " + str(len(df)))

# 2. Choose inputs and target
numeric = ["balance", "campaign"]
categorical = ["education", "marital"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
show("Train/test rows: " + str(len(X_train)) + " / " + str(len(X_test)))

preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

# 4. Train and evaluate the tree with depth 4 and depth 8
results = {}
for depth in [4, 8]:
    tree = Pipeline([
        ("prepare", preprocessing),
        ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))
    ])
    tree.fit(X_train, y_train)

    predicted = tree.predict(X_test)
    probability = tree.predict_proba(X_test)[:, 1]

    f1 = f1_score(y_test, predicted, zero_division=0)
    auc = roc_auc_score(y_test, probability)
    results[depth] = (f1, auc)

    show()
    show("Depth " + str(depth) + ":")
    show("Confusion matrix (rows = actual, columns = predicted, order: no, yes):")
    show(confusion_matrix(y_test, predicted))
    show("Precision: " + format(precision_score(y_test, predicted, zero_division=0), ".3f"))
    show("Recall:    " + format(recall_score(y_test, predicted, zero_division=0), ".3f"))
    show("F1-score:  " + format(f1, ".3f"))
    show("ROC-AUC:   " + format(auc, ".3f"))

# 5. Comparison table
show()
show("Comparison:")
show("depth | F1-score | ROC-AUC")
show("------+----------+--------")
for depth in [4, 8]:
    f1, auc = results[depth]
    show(str(depth).ljust(5) + " | " + format(f1, ".3f").ljust(8) + " | " + format(auc, ".3f"))

f1_4, auc_4 = results[4]
f1_8, auc_8 = results[8]
show()
if round(f1_4, 3) == round(f1_8, 3):
    better_auc = 4 if auc_4 > auc_8 else 8
    show("Neither depth has a better test F1 (both are " + format(f1_4, ".3f")
         + ", so neither tree correctly finds any 'yes' customer), but depth "
         + str(better_auc) + " ranks customers better with the higher ROC-AUC.")
elif f1_4 > f1_8:
    show("Depth 4 has the better test F1-score (" + format(f1_4, ".3f") + " vs " + format(f1_8, ".3f") + ").")
else:
    show("Depth 8 has the better test F1-score (" + format(f1_8, ".3f") + " vs " + format(f1_4, ".3f") + ").")

# 6. Save output to text file
with open("task2_results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
