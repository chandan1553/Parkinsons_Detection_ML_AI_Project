# Parkinson's Disease Detection using Machine Learning & AI

A B.Tech CSE academic project demonstrating a machine-learning workflow on voice-derived measurements from the UCI Parkinson's dataset.

> **Important medical limitation:** This is an educational prototype, not a medical device. It cannot diagnose Parkinson's disease, estimate an individual's clinical risk, or replace professional assessment. Never use its output to make treatment or healthcare decisions.

## Features

- Streamlit web dashboard
- Dataset preview, statistics and class distribution
- Data cleaning, median imputation and feature scaling
- Comparison of Logistic Regression, SVM, Random Forest, KNN, Decision Tree and MLP neural network
- Accuracy, precision, recall, F1-score and ROC-AUC
- Interactive input form for model demonstration
- Permutation feature importance for explainability
- Offline educational AI FAQ assistant
- Optional TensorFlow/Keras neural-network experiment
- Saved model using Joblib

## Project structure

```text
Parkinsons_Detection_ML_AI/
├── app.py
├── deep_learning.py
├── requirements.txt
├── requirements-deep-learning.txt
├── README.md
├── data/
│   └── README.txt
├── models/
├── reports/
└── src/
    ├── __init__.py
    ├── data_utils.py
    ├── model_utils.py
    └── ai_assistant.py
```

## 1. Requirements

- Python 3.10 or newer
- VS Code or PyCharm
- Internet connection for installing packages and downloading the dataset

## 2. Download dataset

1. Open the UCI dataset page: https://archive.ics.uci.edu/dataset/174/parkinsons
2. Download the dataset and extract `parkinsons.data`.
3. Place it inside the project's `data` folder.
4. The final path must be `data/parkinsons.data`.

The dataset includes voice measurements and a target column named `status`. In the original dataset, `status=1` denotes the Parkinson's group and `status=0` denotes the control group. Refer to UCI's dataset documentation for details.

## 3. Install and run (Windows PowerShell)

Open PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks activation, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## 4. Run optional deep-learning experiment

```powershell
pip install -r requirements-deep-learning.txt
python deep_learning.py
```

The Keras model is saved to `models/parkinsons_neural_network.keras`.

## 5. How the system works

1. Load the UCI voice dataset.
2. Separate input features from the `status` target.
3. Impute missing numeric values and scale features inside a pipeline.
4. Split data into stratified training and test subsets.
5. Train and compare candidate models.
6. Display evaluation metrics.
7. Accept a feature row for a demonstration prediction.
8. Estimate permutation feature importance.

## 6. Important methodology note

For a formal research report, use a fixed train/test split or stratified cross-validation for model selection, and evaluate the final selected model only once on an untouched test set. Do not select a model using training accuracy. This starter app is intended for learning and should be improved before any research claim. Because the dataset is small, results may vary substantially with the split.

## 7. Suggested improvements for your final-year/major-project presentation

- Add a confusion matrix and ROC curve.
- Add stratified 5-fold cross-validation.
- Add SHAP explanations after checking compatibility with the selected model.
- Add secure login and role-based access only if required by the project brief.
- Add an audio-upload pipeline only after implementing validated signal processing and documenting the limits of the dataset.
- Add a PDF report containing model version, input source and limitations.
- Add unit tests and a GitHub Actions workflow.

## 8. Viva questions to prepare

1. What is Parkinson's disease?
2. Why can voice measurements be studied in Parkinson's research?
3. What is supervised learning?
4. Why do we split data into training and testing sets?
5. What is feature scaling and why is it important for SVM?
6. What is the difference between precision and recall?
7. What is overfitting?
8. What is a neural network?
9. What is explainable AI?
10. Why is this project not a medical diagnostic system?

## Dataset citation

Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson's disease. *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022. Dataset hosted by the UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/174/parkinsons
