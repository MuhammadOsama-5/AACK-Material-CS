# Lab 10 - Task 1: KNN Subscription Classifier
# Muhammad Osama Khattak - 235140

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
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
show("Task 1: KNN Subscription Classifier")
show("Dataset rows: " + str(len(df)))

# 2. Choose inputs and target
numeric = ["age", "balance"]
categorical = ["job", "housing"]
X = df[numeric + categorical]
y = df["y"].map({"no": 0, "yes": 1})

# 3. 80/20 stratified split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
show("Train/test rows: " + str(len(X_train)) + " / " + str(len(X_test)))

# 4. Pipeline: scaling + one-hot encoding + KNN (k = 3)
preprocessing = ColumnTransformer([
    ("numbers", StandardScaler(), numeric),
    ("categories", OneHotEncoder(handle_unknown="ignore"), categorical)
])

knn = Pipeline([
    ("prepare", preprocessing),
    ("model", KNeighborsClassifier(n_neighbors=3))
])
knn.fit(X_train, y_train)

# 5. Evaluate
predicted = knn.predict(X_test)
probability = knn.predict_proba(X_test)[:, 1]

show()
show("Confusion matrix (rows = actual, columns = predicted, order: no, yes):")
show(confusion_matrix(y_test, predicted))
show("Precision: " + format(precision_score(y_test, predicted, zero_division=0), ".3f"))
show("Recall:    " + format(recall_score(y_test, predicted, zero_division=0), ".3f"))
show("F1-score:  " + format(f1_score(y_test, predicted, zero_division=0), ".3f"))
show("ROC-AUC:   " + format(roc_auc_score(y_test, probability), ".3f"))

show()
show("False positive (FP): the model says a customer will subscribe but they do not, so the bank wastes calls on them.")
show("False negative (FN): the model says a customer will not subscribe but they would, so the bank misses a real customer.")

# 6. Save output to text file
with open("task1_results.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
