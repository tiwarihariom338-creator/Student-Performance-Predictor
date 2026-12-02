# 🎓 Student Performance Prediction System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.20%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.0%2B-F7931E.svg)](https://scikit-learn.org/)
[![Pandas](https://img.shields.io/badge/Pandas-1.5%2B-150458.svg)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

An end-to-end Machine Learning web application designed to predict and analyze student academic performance (`Pass` / `Fail`) based on academic indicators, attendance, and study habits. Built with **Python**, **Scikit-Learn**, and **Streamlit**.

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Project Architecture & Directory Structure](#-project-architecture--directory-structure)
- [Dataset Overview](#-dataset-overview)
- [Machine Learning Workflow](#-machine-learning-workflow)
- [Model Performance](#-model-performance)
- [Prerequisites](#-prerequisites)
- [Installation & Setup](#-installation--setup)
- [How to Run](#-how-to-run)
  - [1. Train and Compare Models](#1-train-and-compare-models)
  - [2. Launch Streamlit Web Application](#2-launch-streamlit-web-application)
  - [3. Run Jupyter Notebook Analysis](#3-run-jupyter-notebook-analysis)
- [Streamlit App Features & Pages](#-streamlit-app-features--pages)
- [Technologies Used](#-technologies-used)
- [License](#-license)

---

## 📌 Overview

Early identification of students at academic risk allows educators and institutions to step in with timely interventions. The **Student Performance Prediction System** utilizes a trained machine learning pipeline to evaluate key academic metrics—such as class attendance, internal assessment scores, study hours, previous performance, and assignment grades—to accurately predict student outcomes and output personalized improvement advice.

---

## ✨ Key Features

- **🔮 Real-Time Outcome Prediction**: Instantly predicts whether a student will `Pass` or `Fail` with confidence probability percentages.
- **💡 Actionable Student Recommendations**: Evaluates input parameters against benchmark thresholds and delivers targeted warnings and study recommendations.
- **📊 Comprehensive Data Analysis**: Interactive exploration of dataset distribution, missing values, descriptive statistics, and feature histograms.
- **🤖 Model Performance & Transparency**: Detailed breakdown of accuracy metrics, confusion matrices, and feature importance rankings.
- **🔍 Individual Student Insights**: Interactive slider dashboard allowing educators to profile individual students and flag risk factors.
- **🎨 Modern Streamlit Dashboard**: Clean multi-page sidebar navigation with intuitive layouts and metrics cards.

---

## 📁 Project Architecture & Directory Structure

```text
student-performance-prediction/
│
├── data/
│   ├── raw/
│   │   └── student_performance.csv    # Raw dataset (5,000 student records)
│   └── processed/                      # Preprocessed data storage
│
├── models/
│   └── best_model.pkl                 # Serialized Scikit-Learn ML Pipeline model
│
├── notebooks/
│   └── 01_student_performance_analysis.ipynb  # EDA, preprocessing & model training notebook
│
├── reports/
│   └── model_results.csv              # Benchmark comparison results of trained models
│
├── src/                               # Modular Python source code directory
├── train_models.py                    # Train and compare classifiers
├── .gitignore                         # Files ignored by Git
├── app.py                             # Main Streamlit Web Application entry point
├── requirements.txt                   # Python library dependencies
└── README.md                          # Project documentation
```

---

## 📊 Dataset Overview

The model is trained on a dataset of **5,000 student records** containing key academic indicators:

| Feature Name | Type | Unit / Scale | Description |
| :--- | :--- | :--- | :--- |
| `student_id` | Categorical | ID (e.g. `S00001`) | Unique identifier for each student |
| `attendance` | Numerical | Percentage (`0.0 - 100.0%`) | Class attendance percentage |
| `internal_marks` | Numerical | Score (`0.0 - 100.0`) | Internal assessment / mid-term test score |
| `study_hours` | Numerical | Hours / Day (`0.0 - 10.0 hrs`) | Daily study time in hours |
| `previous_performance` | Numerical | Score (`0.0 - 100.0`) | Overall academic score in the previous term |
| `assignment_score` | Numerical | Score (`0.0 - 100.0`) | Average score across coursework assignments |
| `result` **(Target)** | Categorical | `Pass` / `Fail` | Final outcome (Target Variable) |

### Dataset Summary Statistics
- **Total Rows**: 5,000
- **Total Features**: 5 numeric predictor features + 1 target
- **Missing Values**: 0
- **Class Distribution**: 3,492 Pass (69.8%) | 1,508 Fail (30.2%)

---

## ⚙️ Machine Learning Workflow

1. **Data Ingestion & Cleaning**: Load `student_performance.csv`, verify data types, check for nulls, and deduplicate records.
2. **Exploratory Data Analysis (EDA)**: Statistical profiling and visualization of numeric feature distributions against student outcomes.
3. **Preprocessing Pipeline**: Impute missing numeric values with the median; scale features for algorithms that need it.
4. **Model Training & Comparison**: `train_models.py` trains Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, Support Vector Machine, and K-Nearest Neighbors using the same stratified train/test split.
5. **Model Evaluation**: Compare accuracy, Fail-class precision/recall/F1, ROC AUC, confusion matrices, and ROC curves.
6. **Model Serialization**: Save the selected pipeline to `models/best_model.pkl`, tabular scores to `reports/model_results.csv`, and predictions/visualization data to `models/model_evaluation.pkl`.

---

## 🏆 Model Performance

All six classifiers were evaluated on the same stratified 20% test split (1,000 records). Since identifying failing students is a priority, selection ranks models by Fail-class F1, then Fail recall, then overall accuracy. The winning model is saved as `models/best_model.pkl`.

| Model Algorithm | Accuracy | Fail Precision | Fail Recall | Fail F1 | Fail ROC AUC |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression** | **79.6%** | **70.4%** | **56.0%** | **62.4%** | **83.5%** |
| Random Forest | 78.2% | 67.2% | 54.3% | 60.1% | 81.7% |
| Gradient Boosting | 78.0% | 67.1% | 53.3% | 59.4% | 82.5% |
| Support Vector Machine | 79.3% | 73.4% | 49.3% | 59.0% | 80.4% |
| K-Nearest Neighbors | 75.7% | 62.0% | 50.3% | 55.6% | 77.5% |
| Decision Tree | 75.9% | 64.3% | 45.4% | 53.2% | 79.2% |

Fail recall indicates what proportion of actual failing students the model identifies. Fail F1 balances that recall with precision. These test-set metrics are not guarantees of future performance.

---

## 🛠️ Prerequisites

Before getting started, ensure you have the following installed on your system:
- **Python 3.8** or higher ([Download Python](https://www.python.org/downloads/))
- **Pip** (comes bundled with Python)

---

## 🚀 Installation & Setup

Run these commands from the project folder. If you already have the project files, you do not need Git or a repository link.

### Step 1: Create a Virtual Environment

- **On Windows (PowerShell / CMD):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\activate
  ```


### Step 2: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🖥️ How to Run

### 1. Train and Compare Models

From the project folder with the virtual environment activated, train all six classifiers and refresh the results CSV, saved best-model pipeline, and evaluation data used by the dashboard:

```powershell
python train_models.py
```

The dashboard reads `reports/model_results.csv` and `models/model_evaluation.pkl` to display model metrics, confusion matrices, ROC curves, feature importance, and the decision-tree visualization.

### 2. Launch Streamlit Web Application

Open PowerShell or the VS Code terminal in the project folder (the folder containing `app.py`). Activate the virtual environment and start the dashboard:

```powershell
.\.venv\Scripts\Activate.ps1
python -m streamlit run app.py
```

If you have not created the virtual environment or installed dependencies yet, follow the [Installation & Setup](#-installation--setup) steps first.

When Streamlit starts, open the URL it prints in your browser, usually:

```text
http://localhost:8501
```

Keep the terminal open while using the app. Press `Ctrl+C` in the terminal to stop it.

### 3. Run Jupyter Notebook Analysis

Open PowerShell or the VS Code terminal in the project folder (the folder containing `app.py`), activate the virtual environment, and open the notebook:

```powershell
.\.venv\Scripts\Activate.ps1
python -m jupyter notebook .\notebooks\01_student_performance_analysis.ipynb
```

In the browser tab that opens, select **Kernel → Restart Kernel and Run All Cells** to run the analysis and train/compare all six models. The notebook saves the comparison to `reports/model_results.csv` and the selected model to `models/best_model.pkl`.

---

## 📱 Streamlit App Features & Pages

The web application provides **6 interactive pages** accessible via the sidebar navigation:

1. **🏠 Dashboard**: High-level overview of total student records, feature count, model selected, and system workflow stages.
2. **🔮 Predict Result**: Input form where users enter attendance, internal marks, study hours, previous performance, and assignment scores to get real-time `Pass`/`Fail` predictions, probability scores, and targeted study advice.
3. **📊 Dataset Analysis**: Data preview, shape stats, missing value audit, dataset describe tables, and dynamic feature histogram visualizer.
4. **🤖 Model Performance**: Compares six models using accuracy and Fail-class precision, recall, F1, and ROC AUC; shows each confusion matrix, combined ROC curves, feature importance, and a decision-tree plot.
5. **🔍 Student Insights**: Interactive sliders allowing teachers to quickly stress-test student parameters and flag potential risk areas.
6. **ℹ️ About Project**: Details on input features, end-to-end ML pipeline steps, technology stack list, and disclaimer notices.

---

## 💻 Technologies Used

- **Language**: Python 3.8+
- **Machine Learning**: Scikit-Learn
- **Web Framework**: Streamlit
- **Data Manipulation**: Pandas, NumPy
- **Data Visualization**: Matplotlib, Seaborn
- **Model Serialization**: Joblib
- **Development Environment**: Jupyter Notebook, VS Code


---

<p center>
  Made for Academic Excellence & Data Science
</p>
