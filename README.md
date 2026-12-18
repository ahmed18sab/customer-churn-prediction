# Customer Churn Prediction & Retention Intelligence

Graduation project, Digital Egypt Pioneers Initiative (DEPI), AI & Data Science track, Microsoft Machine Learning Engineer profile.

A model that predicts which subscription customers are likely to leave. It gives each customer a risk level (Low, Medium or High) so a retention team knows who to contact first, and shows the main drivers: support calls, payment delay, age, spend and contract type.

![Project infographic](Churn_Infographic.png)

## What is inside
- `src/`: data cleaning, EDA, feature engineering, the five models, evaluation and MLflow tracking
- `reports/`: EDA report, model comparison report and all figures
- `models/`: the final model (Gradient Boosting)
- `azure/`: scripts to deploy the model as an Azure Machine Learning endpoint
- `docs/`: architecture diagram
- `Code_Tour_EN.md` and `Code_Tour_AR.md`: file-by-file walkthrough

## Results
- Five models compared: Logistic Regression, Decision Tree, KNN, SVM and Gradient Boosting
- Held-out F1 of 0.9999 for Gradient Boosting on a synthetic, rule-based dataset
- On a separate test file the ROC-AUC was only 0.68, which showed distribution shift between the files

## Notes
- The dataset (505,000 synthetic customer records) is not included. It is public on Kaggle.
- The Azure endpoint was deleted after the demo to stop billing. Enter your own subscription ID in `azure/deploy_azureml.py` to deploy again.

Built by Ahmed Sabri.
