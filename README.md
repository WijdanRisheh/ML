# APS Failure Detection System

## Project Overview

This project uses machine learning to detect Air Pressure System (APS) failures in Scania trucks. The system helps maintenance teams identify APS-related failures, prioritize inspections, and reduce the cost of missed failures.

## Dataset

The dataset is obtained from the UCI Machine Learning Repository.

- Training samples: 60,000
- Testing samples: 16,000
- Input features: 170
- Classification type: Binary Classification
- Positive class: APS Failure
- Negative class: Non-APS Failure

Dataset source:
https://archive.ics.uci.edu/dataset/421/aps+failure+at+scania+trucks

## Machine Learning Models

The following models were implemented and evaluated:

- Baseline Classifier
- K-Nearest Neighbors (KNN)
- Gaussian Naive Bayes
- Decision Tree
- Random Forest
- Logistic Regression

KNN was also implemented from scratch using NumPy and compared with the Scikit-learn implementation.

## Data Preprocessing

- Missing value handling using median imputation.
- Constant feature removal.
- Feature scaling using StandardScaler.
- Feature selection using SelectKBest.
- Stratified 5-fold cross-validation.

Preprocessing was fitted within the training folds to prevent data leakage.

## Experiments

- Raw vs. scaled features.
- All features vs. selected features.
- Hyperparameter tuning.
- Underfitting and overfitting analysis.
- Classification threshold optimization.
- Cost-sensitive evaluation.
- Robustness testing using missing values, noise, and distribution shifts.

## Final Model

Random Forest was selected as the final model with a classification threshold of 0.05.

### Final Test Results

| Metric | Result |
|---|---:|
| Accuracy | 97.13% |
| Precision | 44.79% |
| Recall | 97.33% |
| F1-Score | 61.34% |
| ROC-AUC | Approximately 0.99 |
| Total Cost | 9,500 |
| Cost Reduction | 94.93% |

## Cost Analysis

The total classification cost is calculated as:

Total Cost = 10 × FP + 500 × FN

The selected threshold reduces missed APS failures and minimizes the evaluated classification cost.

## Streamlit Application

The application provides three main pages:

- Overview: Project information and final model results.
- Prediction: CSV upload, classification, visualization, filtering, and result downloading.
- Model Performance: Evaluation metrics, confusion matrix, and cost analysis.

## Installation and Usage

Python version: 3.12.2

Install the required libraries:

`python -m pip install -r requirements.txt`

Run the application:

`python -m streamlit run app.py`

Open the application in your browser:

http://localhost:8501

Upload a CSV file containing the 170 required input features and click Predict APS Failure.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- Joblib
- Google Colab
- Visual Studio Code

## Limitations

- The dataset is highly imbalanced.
- Sensor feature names are anonymized.
- The model is sensitive to sensor noise.
- Model scores are not calibrated probabilities.
- Non-APS Failure does not mean that the truck is healthy.

The application supports maintenance decisions and does not replace professional inspection.