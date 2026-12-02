from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.tree import plot_tree as plot_decision_tree


PROJECT_ROOT = Path(__file__).resolve().parent


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    return joblib.load(PROJECT_ROOT / "models" / "best_model.pkl")


model = load_model()


# ============================================================
# LOAD DATASET
# ============================================================

@st.cache_data
def load_dataset():
    return pd.read_csv(PROJECT_ROOT / "data" / "raw" / "student_performance.csv")


df = load_dataset()


@st.cache_data
def load_model_results():
    return pd.read_csv(PROJECT_ROOT / "reports" / "model_results.csv")


model_results = load_model_results()
required_metrics = {
    "Model",
    "Accuracy",
    "Precision_Fail",
    "Recall_Fail",
    "F1_Fail",
    "ROC_AUC_Fail",
}

if not required_metrics.issubset(model_results.columns):
    st.error(
        "Model results are missing evaluation metrics. Run "
        "`python train_models.py` to regenerate the model comparison."
    )
    st.stop()

for metric in required_metrics - {"Model"}:
    model_results[metric] = pd.to_numeric(model_results[metric], errors="coerce")

if (
    model_results.empty
    or model_results["Model"].isnull().any()
    or model_results[list(required_metrics - {"Model"})].isnull().any().any()
    or not model_results[list(required_metrics - {"Model"})]
    .apply(lambda column: column.between(0, 1).all())
    .all()
):
    st.error("Model results contain missing or invalid evaluation metric values.")
    st.stop()

model_results = model_results.sort_values(
    by=["F1_Fail", "Recall_Fail", "Accuracy"],
    ascending=False,
    kind="stable"
).reset_index(drop=True)


@st.cache_resource
def load_evaluation():
    return joblib.load(PROJECT_ROOT / "models" / "model_evaluation.pkl")


evaluation = load_evaluation()
best_model_name = str(model_results.loc[0, "Model"])
best_model_f1 = float(model_results.loc[0, "F1_Fail"])
best_model_recall = float(model_results.loc[0, "Recall_Fail"])
best_model_accuracy = float(model_results.loc[0, "Accuracy"])
runner_up_f1 = (
    float(model_results.loc[1, "F1_Fail"])
    if len(model_results) > 1
    else None
)
if (
    evaluation.get("best_model_name") != best_model_name
    or best_model_name not in evaluation.get("models", {})
):
    st.error(
        "The model and evaluation files are out of sync. Run "
        "`python train_models.py` to regenerate them."
    )
    st.stop()


# ============================================================
# FEATURE INFORMATION
# ============================================================

feature_names = [
    "attendance",
    "internal_marks",
    "study_hours",
    "previous_performance",
    "assignment_score"
]


def get_estimator(pipeline):
    return pipeline.steps[-1][1]


def create_confusion_matrix_figure(model_name):
    actual = evaluation["y_true"]
    predicted = evaluation["predictions"][model_name]
    matrix = confusion_matrix(actual, predicted, labels=["Fail", "Pass"])

    figure, axis = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Fail", "Pass"],
        yticklabels=["Fail", "Pass"],
        ax=axis,
    )
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title(f"{model_name} — Confusion Matrix")
    figure.tight_layout()
    return figure


def create_roc_figure():
    actual_fail = np.asarray(evaluation["y_true"]) == "Fail"
    figure, axis = plt.subplots(figsize=(8, 5))

    for _, result in model_results.iterrows():
        name = result["Model"]
        false_positive_rate, true_positive_rate, _ = roc_curve(
            actual_fail,
            evaluation["fail_probabilities"][name],
        )
        curve_auc = auc(false_positive_rate, true_positive_rate)
        axis.plot(
            false_positive_rate,
            true_positive_rate,
            label=f"{name} (AUC = {curve_auc:.3f})",
        )

    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set_xlabel("False Positive Rate")
    axis.set_ylabel("Fail True Positive Rate (Recall)")
    axis.set_title("ROC Curves — Predicting Fail")
    axis.legend(loc="lower right", fontsize="small")
    figure.tight_layout()
    return figure


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🎓 Student Performance")

st.sidebar.write("Navigation")

page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Dashboard",
        "🔮 Predict Result",
        "📊 Dataset Analysis",
        "🤖 Model Performance",
        "🔍 Student Insights",
        "ℹ️ About Project"
    ]
)


# ============================================================
# PAGE 1 — DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.title("🎓 Student Performance Prediction System")

    st.write(
        "Machine Learning based system for predicting student "
        "academic performance using academic and study-related factors."
    )

    st.divider()

    # Metrics

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Students",
            len(df)
        )

    with col2:
        st.metric(
            "Features",
            len(feature_names)
        )

    with col3:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with col4:
        st.metric(
            "Model",
            best_model_name
        )

    st.divider()

    st.subheader("📌 Project Overview")

    st.write(
        """
        This application uses machine learning to predict whether
        a student is likely to Pass or Fail based on attendance,
        internal marks, study hours, previous performance and
        assignment score.
        """
    )

    st.subheader("🔄 How the System Works")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.info("1️⃣ Student Input")

    with col2:
        st.info("2️⃣ Data Preprocessing")

    with col3:
        st.info("3️⃣ ML Prediction")

    with col4:
        st.info("4️⃣ Recommendations")

    st.divider()

    st.subheader("🏆 Model Comparison")
    st.write(
        "The models below were evaluated on the same held-out test set. "
        "Higher accuracy means a larger share of test predictions were correct."
    )

    comparison_df = model_results.copy()
    comparison_df["Selection"] = comparison_df["Model"].map(
        lambda name: "Selected" if name == best_model_name else "Compared"
    )
    display_columns = {
        "Accuracy": "Accuracy",
        "Precision_Fail": "Fail Precision",
        "Recall_Fail": "Fail Recall",
        "F1_Fail": "Fail F1",
        "ROC_AUC_Fail": "Fail ROC AUC",
    }
    for metric in display_columns:
        comparison_df[metric] = comparison_df[metric].map(
            lambda value: f"{value:.1%}"
        )

    comparison_col, chart_col = st.columns(2)

    with comparison_col:
        st.dataframe(
            comparison_df.rename(columns=display_columns)[
                ["Model", *display_columns.values(), "Selection"]
            ],
            use_container_width=True
        )

    with chart_col:
        metric_chart = model_results.set_index("Model")[
            ["Accuracy", "Precision_Fail", "Recall_Fail", "F1_Fail"]
        ] * 100
        metric_chart.columns = [
            "Accuracy",
            "Fail Precision",
            "Fail Recall",
            "Fail F1",
        ]
        st.bar_chart(metric_chart)
        st.caption("Test-set metrics (%) — class of interest: Fail")

    if runner_up_f1 is None:
        selection_reason = (
            f"{best_model_name} is the only model currently listed in the "
            f"results, with {best_model_f1:.1%} Fail F1 and "
            f"{best_model_recall:.1%} Fail recall."
        )
    elif best_model_f1 == runner_up_f1:
        selection_reason = (
            f"{best_model_name} is tied for the highest Fail F1 "
            f"({best_model_f1:.1%}); models are ranked next by Fail recall "
            "and then overall accuracy."
        )
    else:
        selection_reason = (
            f"{best_model_name} was selected for the highest Fail F1 "
            f"({best_model_f1:.1%}) and {best_model_recall:.1%} Fail recall. "
            f"Its overall accuracy is {best_model_accuracy:.1%}."
        )

    st.success(selection_reason)
    st.caption(
        "Fail recall measures how many actual failing students are identified; "
        "Fail F1 balances that recall with precision. Metrics are from this "
        "test split and are not guarantees of future performance."
    )


# ============================================================
# PAGE 2 — PREDICT RESULT
# ============================================================

elif page == "🔮 Predict Result":

    st.title("🔮 Predict Student Result")

    st.write(
        "Enter the student's academic and study-related information."
    )

    col1, col2 = st.columns(2)

    with col1:

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        internal_marks = st.number_input(
            "Internal Marks",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        study_hours = st.number_input(
            "Study Hours per Day",
            min_value=0.0,
            max_value=24.0,
            value=3.0
        )

    with col2:

        previous_performance = st.number_input(
            "Previous Performance",
            min_value=0.0,
            max_value=100.0,
            value=65.0
        )

        assignment_score = st.number_input(
            "Assignment Score",
            min_value=0.0,
            max_value=100.0,
            value=70.0
        )

    st.divider()

    if st.button(
        "🔮 Predict Result",
        use_container_width=True
    ):

        student = pd.DataFrame({
            "attendance": [attendance],
            "internal_marks": [internal_marks],
            "study_hours": [study_hours],
            "previous_performance": [previous_performance],
            "assignment_score": [assignment_score]
        })

        prediction = model.predict(student)[0]

        probabilities = model.predict_proba(student)[0]

        st.subheader("Prediction")

        if prediction == "Pass":

            st.success("✅ PASS")

        else:

            st.error("❌ FAIL")

        # Probability

        st.subheader("Prediction Probability")

        probability_df = pd.DataFrame({
            "Result": model.classes_,
            "Probability": probabilities
        })

        probability_df["Probability"] = (
            probability_df["Probability"] * 100
        ).round(2)

        st.dataframe(
            probability_df,
            use_container_width=True
        )

        # Feature importance

        st.subheader("📊 Most Important Factors")

        st.bar_chart(
            pd.Series(
                evaluation["feature_importance"][best_model_name],
                name="Importance",
            ).sort_values(ascending=False)
        )

        # Recommendations

        st.subheader("💡 General Recommendations")

        recommendations = []

        if attendance < 75:

            recommendations.append(
                "⚠ Attendance is below the recommended level. "
                "Suggestion: Improve attendance to reduce academic risk."
            )

        if study_hours < 2:

            recommendations.append(
                "💡 Study time is relatively low. "
                "Suggestion: Consider increasing your regular study schedule."
            )

        if internal_marks < 50:

            recommendations.append(
                "⚠ Internal marks are currently low. "
                "Suggestion: Focus on upcoming internal assessments."
            )

        if previous_performance < 50:

            recommendations.append(
                "📚 Previous performance indicates areas for improvement. "
                "Suggestion: Review difficult topics and strengthen weak areas."
            )

        if assignment_score < 50:

            recommendations.append(
                "📝 Assignment score is relatively low. "
                "Suggestion: Give more attention to upcoming assignments."
            )

        if len(recommendations) == 0:

            st.success(
                "No specific improvement recommendation was triggered "
                "for the entered values."
            )

        else:

            for recommendation in recommendations:

                st.warning(recommendation)

        st.caption(
            "These are general recommendations based on the entered "
            "values. They are not guaranteed academic outcomes."
        )


# ============================================================
# PAGE 3 — DATASET ANALYSIS
# ============================================================

elif page == "📊 Dataset Analysis":

    st.title("📊 Dataset Analysis")

    st.write(
        "Explore the dataset used for training and evaluating "
        "the machine learning model."
    )

    st.subheader("Dataset Preview")

    st.dataframe(
        df.head(20),
        use_container_width=True
    )

    st.subheader("Dataset Shape")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Rows",
            df.shape[0]
        )

    with col2:
        st.metric(
            "Columns",
            df.shape[1]
        )

    st.subheader("Missing Values")

    missing_values = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing_values.index,
        "Missing Values": missing_values.values
    })

    st.dataframe(
        missing_df,
        use_container_width=True
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.subheader("Feature Distributions")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    selected_column = st.selectbox(
        "Select a feature",
        numeric_columns
    )

    st.bar_chart(
        df[selected_column].value_counts().sort_index()
    )


# ============================================================
# PAGE 4 — MODEL PERFORMANCE
# ============================================================

elif page == "🤖 Model Performance":

    st.title("🤖 Model Performance")

    st.write(
        "Compare all six models on the same held-out test set. Fail is the "
        "priority class because identifying at-risk students is important."
    )

    st.metric(
        "Selected Model",
        best_model_name,
        delta=(
            f"{best_model_f1:.1%} Fail F1 | "
            f"{best_model_recall:.1%} Fail recall"
        ),
    )

    performance_df = model_results.copy()
    performance_df["Selection"] = performance_df["Model"].map(
        lambda name: "Selected" if name == best_model_name else "Compared"
    )
    metric_names = {
        "Accuracy": "Accuracy",
        "Precision_Fail": "Fail Precision",
        "Recall_Fail": "Fail Recall",
        "F1_Fail": "Fail F1",
        "ROC_AUC_Fail": "Fail ROC AUC",
    }
    for metric in metric_names:
        performance_df[metric] = performance_df[metric].map(
            lambda value: f"{value:.1%}"
        )
    st.dataframe(
        performance_df.rename(columns=metric_names)[
            ["Model", *metric_names.values(), "Selection"]
        ],
        use_container_width=True
    )

    metric_chart = model_results.set_index("Model")[
        ["Accuracy", "Precision_Fail", "Recall_Fail", "F1_Fail"]
    ] * 100
    metric_chart.columns = [
        "Accuracy",
        "Fail Precision",
        "Fail Recall",
        "Fail F1",
    ]
    st.subheader("Model Performance Comparison")
    st.bar_chart(metric_chart)

    st.subheader("Confusion Matrices")
    st.caption(
        "Rows are actual results and columns are predicted results. "
        "The Fail row shows how many failing students were missed or identified."
    )
    confusion_tabs = st.tabs(model_results["Model"].tolist())
    for tab, model_name in zip(confusion_tabs, model_results["Model"]):
        with tab:
            figure = create_confusion_matrix_figure(model_name)
            st.pyplot(figure)
            plt.close(figure)

    st.subheader("ROC Curves")
    st.write(
        "Each curve shows the trade-off between identifying failing students "
        "and false alarms at different probability thresholds. Higher AUC is better."
    )
    roc_figure = create_roc_figure()
    st.pyplot(roc_figure)
    plt.close(roc_figure)

    if runner_up_f1 is not None:
        st.info(
            f"Model selection prioritizes Fail-class F1, then Fail recall, "
            f"then overall accuracy. {best_model_name} has the highest Fail F1 "
            f"({best_model_f1:.1%}) and Fail recall ({best_model_recall:.1%})."
        )

    st.subheader("Feature Importance")
    feature_model_name = st.selectbox(
        "Choose a model to inspect",
        model_results["Model"].tolist(),
        key="feature_importance_model",
    )
    selected_importance = pd.Series(
        evaluation["feature_importance"][feature_model_name],
        name="Importance",
    ).sort_values(ascending=False)
    st.bar_chart(selected_importance)
    if feature_model_name in {
        "Decision Tree",
        "Random Forest",
        "Gradient Boosting",
    }:
        importance_method = "native tree feature importance"
    elif feature_model_name == "Logistic Regression":
        importance_method = "mean absolute model coefficients"
    else:
        importance_method = "permutation importance measured by Fail F1"
    st.caption(
        f"Importance uses {importance_method}; it indicates model influence, "
        "not causation."
    )

    st.subheader("Decision Tree Structure")
    decision_tree = evaluation["models"]["Decision Tree"].steps[-1][1]
    tree_figure, tree_axis = plt.subplots(figsize=(18, 8))
    plot_decision_tree(
        decision_tree,
        feature_names=feature_names,
        class_names=decision_tree.classes_,
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
        ax=tree_axis,
    )
    tree_axis.set_title("Decision Tree — First Three Levels")
    tree_figure.tight_layout()
    st.pyplot(tree_figure)
    plt.close(tree_figure)


# ============================================================
# PAGE 5 — STUDENT INSIGHTS
# ============================================================

elif page == "🔍 Student Insights":

    st.title("🔍 Student Insights")

    st.write(
        "Analyze a student's academic profile and identify "
        "areas that may require attention."
    )

    col1, col2 = st.columns(2)

    with col1:

        attendance = st.slider(
            "Attendance (%)",
            0,
            100,
            75
        )

        internal_marks = st.slider(
            "Internal Marks",
            0,
            100,
            60
        )

        study_hours = st.slider(
            "Study Hours per Day",
            0.0,
            12.0,
            3.0
        )

    with col2:

        previous_performance = st.slider(
            "Previous Performance",
            0,
            100,
            65
        )

        assignment_score = st.slider(
            "Assignment Score",
            0,
            100,
            70
        )

    st.divider()

    st.subheader("Student Profile")

    profile = pd.DataFrame({
        "Factor": [
            "Attendance",
            "Internal Marks",
            "Study Hours",
            "Previous Performance",
            "Assignment Score"
        ],
        "Value": [
            attendance,
            internal_marks,
            study_hours,
            previous_performance,
            assignment_score
        ]
    })

    st.dataframe(
        profile,
        use_container_width=True
    )

    st.subheader("Areas to Monitor")

    if attendance < 75:

        st.warning(
            "Attendance may require improvement."
        )

    if internal_marks < 50:

        st.warning(
            "Internal marks may require additional attention."
        )

    if study_hours < 2:

        st.info(
            "Consider maintaining a more regular study schedule."
        )

    if previous_performance < 50:

        st.warning(
            "Previous performance indicates areas that may need review."
        )

    if assignment_score < 50:

        st.warning(
            "Assignment performance may require improvement."
        )

    if (
        attendance >= 75
        and internal_marks >= 50
        and study_hours >= 2
        and previous_performance >= 50
        and assignment_score >= 50
    ):

        st.success(
            "No major areas were flagged by the current rules."
        )

    st.caption(
        "Student insights are general indicators and should not "
        "be interpreted as guaranteed academic outcomes."
    )


# ============================================================
# PAGE 6 — ABOUT PROJECT
# ============================================================

elif page == "ℹ️ About Project":

    st.title("ℹ️ About the Project")

    st.subheader("Student Performance Prediction System")

    st.write(
        """
        This project uses machine learning to predict student
        performance based on academic and study-related factors.
        """
    )

    st.subheader("Input Features")

    st.write(
        """
        • Attendance

        • Internal Marks

        • Study Hours

        • Previous Performance

        • Assignment Score
        """
    )

    st.subheader("Machine Learning Workflow")

    st.write(
        """
        1. Dataset Collection

        2. Data Cleaning

        3. Missing Value Handling

        4. Exploratory Data Analysis

        5. Feature Selection

        6. Train-Test Split

        7. Data Preprocessing

        8. Model Training

        9. Model Evaluation

        10. Prediction

        11. Feature Importance

        12. Student Recommendations
        """
    )

    st.subheader("Technologies Used")

    st.write(
        """
        • Python

        • Pandas

        • NumPy

        • Scikit-learn

        • Matplotlib

        • Jupyter Notebook

        • Streamlit

        • Joblib
        """
    )

    st.subheader("Important Note")

    st.info(
        "This application is intended for educational and "
        "demonstration purposes. Predictions and recommendations "
        "should not be treated as guaranteed academic outcomes."
    )