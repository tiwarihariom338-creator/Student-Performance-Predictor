from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "student_performance.csv"
RESULTS_PATH = ROOT / "reports" / "model_results.csv"
BEST_MODEL_PATH = ROOT / "models" / "best_model.pkl"
EVALUATION_PATH = ROOT / "models" / "model_evaluation.pkl"
FEATURES = [
    "attendance",
    "internal_marks",
    "study_hours",
    "previous_performance",
    "assignment_score",
]
TARGET = "result"


def build_preprocessor(scale=False):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_models():
    return [
        (
            "Logistic Regression",
            Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale=True)),
                    ("model", LogisticRegression(max_iter=2000, random_state=42)),
                ]
            ),
        ),
        (
            "Decision Tree",
            Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    ("model", DecisionTreeClassifier(max_depth=5, random_state=42)),
                ]
            ),
        ),
        (
            "Random Forest",
            Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    (
                        "model",
                        RandomForestClassifier(
                            n_estimators=200,
                            random_state=42,
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
        ),
        (
            "Gradient Boosting",
            Pipeline(
                [
                    ("preprocessor", build_preprocessor()),
                    ("model", GradientBoostingClassifier(random_state=42)),
                ]
            ),
        ),
        (
            "Support Vector Machine",
            Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale=True)),
                    (
                        "model",
                        CalibratedClassifierCV(
                            SVC(random_state=42),
                            cv=3,
                        ),
                    ),
                ]
            ),
        ),
        (
            "K-Nearest Neighbors",
            Pipeline(
                [
                    ("preprocessor", build_preprocessor(scale=True)),
                    ("model", KNeighborsClassifier(n_neighbors=5)),
                ]
            ),
        ),
    ]


def fail_probability(model, X):
    class_index = list(model.classes_).index("Fail")
    return model.predict_proba(X)[:, class_index]


def get_feature_importance(model, X_test, y_test):
    estimator = model.steps[-1][1]
    if hasattr(estimator, "coef_"):
        values = np.abs(estimator.coef_).mean(axis=0)
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        scorer = make_scorer(f1_score, pos_label="Fail", zero_division=0)
        permutation = permutation_importance(
            model,
            X_test,
            y_test,
            scoring=scorer,
            n_repeats=5,
            random_state=42,
            n_jobs=1,
        )
        values = permutation.importances_mean
    return dict(zip(FEATURES, values.tolist()))


def main():
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Training dataset not found: {DATA_PATH}")

    data = pd.read_csv(DATA_PATH).drop_duplicates()
    missing_columns = set(FEATURES + [TARGET]) - set(data.columns)
    if missing_columns:
        raise ValueError(
            "Training dataset is missing required columns: "
            + ", ".join(sorted(missing_columns))
        )
    if data.empty:
        raise ValueError("Training dataset has no rows after removing duplicates.")

    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    results = []
    trained_models = {}
    evaluation = {
        "y_true": y_test.tolist(),
        "predictions": {},
        "fail_probabilities": {},
        "feature_importance": {},
    }

    for model_name, model in build_models():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        fail_probabilities = fail_probability(model, X_test)
        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Precision_Fail": precision_score(
                    y_test, predictions, pos_label="Fail", zero_division=0
                ),
                "Recall_Fail": recall_score(
                    y_test, predictions, pos_label="Fail", zero_division=0
                ),
                "F1_Fail": f1_score(
                    y_test, predictions, pos_label="Fail", zero_division=0
                ),
                "ROC_AUC_Fail": roc_auc_score(
                    y_test == "Fail", fail_probabilities
                ),
            }
        )
        trained_models[model_name] = model
        evaluation["predictions"][model_name] = predictions.tolist()
        evaluation["fail_probabilities"][model_name] = (
            fail_probabilities.tolist()
        )
        evaluation["feature_importance"][model_name] = get_feature_importance(
            model, X_test, y_test
        )

    results_df = pd.DataFrame(results).sort_values(
        by=["F1_Fail", "Recall_Fail", "Accuracy"],
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)
    best_model_name = str(results_df.iloc[0]["Model"])
    best_model = trained_models[best_model_name]

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, BEST_MODEL_PATH)
    results_df.to_csv(RESULTS_PATH, index=False)
    joblib.dump(
        {
            **evaluation,
            "models": trained_models,
            "best_model_name": best_model_name,
        },
        EVALUATION_PATH,
    )

    print(f"Trained on {len(X_train)} rows; evaluated on {len(X_test)} rows.")
    print(
        results_df.to_string(
            index=False,
            formatters={
                column: "{:.1%}".format
                for column in results_df.select_dtypes(include="number").columns
            },
        )
    )
    print(
        f"Selected model: {best_model_name} "
        "(highest Fail-class F1, then Fail recall, then accuracy)"
    )
    print(f"Saved results to: {RESULTS_PATH}")
    print(f"Saved model to: {BEST_MODEL_PATH}")
    print(f"Saved evaluation details to: {EVALUATION_PATH}")


if __name__ == "__main__":
    main()
