# Credit Scoring Model

## Project Description
A Machine Learning project that predicts whether a credit card customer is likely to default on their next payment.

## Dataset
- Source: UCI Machine Learning Repository
- Dataset: Default of Credit Card Clients
- Total Records: 30,000
- Features: 23

Dataset Link: https://archive.ics.uci.edu/dataset/350/default%2Bcredit%2Bcard%2Bclients

## Technologies Used
- Python
- Pandas
- Scikit-learn
- Joblib

## Algorithm
Logistic Regression

## Model Performance
- Accuracy: 67.97%
- Default Customer Precision: 37%
- Default Customer Recall: 62%
- Default Customer F1-score: 0.46

## Project Workflow
1. Dataset Collection
2. Data Preprocessing
3. Train-Test Split
4. Model Training
5. Model Evaluation
6. Model Saving

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Run:

```bash
python main.py
```

## Model File
The trained model is saved in the `models` folder as `credit_scoring_model.pkl`.
