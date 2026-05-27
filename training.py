import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import LabelEncoder

from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================
# LOAD DATA
# ==========================

df = pd.read_csv(
    "data/students.csv"
)

print("Shape:", df.shape)

# ==========================
# TARGET VARIABLE
# ==========================

df["Pass_Fail"] = df["math score"].apply(
    lambda x: 1 if x >= 40 else 0
)

# ==========================
# ENCODE CATEGORICALS
# ==========================

categorical_cols = [

    "gender",

    "race/ethnicity",

    "parental level of education",

    "lunch",

    "test preparation course"

]

encoders = {}

for col in categorical_cols:

    encoder = LabelEncoder()

    df[col] = encoder.fit_transform(
        df[col].astype(str)
    )

    encoders[col] = encoder

# ==========================
# FEATURES
# ==========================

X = df[[
    "gender",
    "race/ethnicity",
    "parental level of education",
    "lunch",
    "test preparation course",
    "reading score",
    "writing score"
]]

y = df["Pass_Fail"]

# ==========================
# SAVE FEATURE ORDER
# ==========================

joblib.dump(
    X.columns.tolist(),
    "models/features.pkl"
)

# ==========================
# TRAIN TEST SPLIT
# ==========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# ==========================
# HYPERPARAMETER TUNING
# ==========================

params = {

    "criterion": [
        "gini",
        "entropy"
    ],

    "max_depth": [
        3,
        5,
        7,
        10,
        None
    ],

    "min_samples_split": [
        2,
        5,
        10
    ],

    "min_samples_leaf": [
        1,
        2,
        4
    ]
}

grid = GridSearchCV(
    DecisionTreeClassifier(
        random_state=42
    ),
    params,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

grid.fit(
    X_train,
    y_train
)

model = grid.best_estimator_

# ==========================
# EVALUATION
# ==========================

preds = model.predict(
    X_test
)

print(
    "\nAccuracy:",
    accuracy_score(
        y_test,
        preds
    )
)

print(
    classification_report(
        y_test,
        preds
    )
)

print(
    confusion_matrix(
        y_test,
        preds
    )
)

# ==========================
# SAVE FILES
# ==========================

joblib.dump(
    model,
    "models/decision_tree_classifier.pkl"
)

joblib.dump(
    encoders,
    "models/label_encoders.pkl"
)

print("\nModel Saved")