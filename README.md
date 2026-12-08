# MAT 311 Customer Churn Prediction

Predicting whether a customer will churn (final project in MAT 311 - Intro to Data Science). This project cleans the data, builds features, and compares three models (baseline vs knn vs decision tree classifier). The best models predictions are submitted to a Kaggle competition.

**Author:** Evan Litwiller

**Kaggle Score:** 0.94660

## Datasets

The data comes from the Kaggle competition https://www.kaggle.com/competitions/customer-churn-prediction5. It has one row per customer with the target variable Churn. The features include Age, Gender, Tenure, Usage Frequency, Support Calls, Payment Delay, Subscription Type, Contract Length, Total Spend, and Last Interaction.

## Project Structure

```
.
├── main.py                       # Entry point: runs the whole pipeline
├── requirements.txt              # Python dependencies
├── data/
│   ├── raw/                      # train.csv and test.csv
│   ├── processed/                # Pipeline output (submission.csv)
│   └── sample_submission/        # Example submission
├── notebooks/
│   └── Final_project.ipynb
└── src/
    ├── data/
    │   ├── load_data.py
    │   ├── preprocess.py
    │   └── split_data.py
    ├── features/
    │   └── build_features.py
    ├── models/
    │   ├── baseline_model.py
    │   ├── knn_model.py
    │   ├── decision_tree_model.py
    │   └── evaluate_model.py
    ├── utils/
    │   └── helper_functions.py
    └── visualization/
        ├── eda.py
        └── performance.py
```

## Setup

Requires Python version 3.11

```
pip install -r requirements.txt
```

## How to run

Run

```
python main.py
```

from repository root.
