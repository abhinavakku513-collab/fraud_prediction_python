# Credit Card Fraud Detection

Detecting fraudulent card transactions with scikit-learn. A Random Forest is compared against a Logistic Regression baseline to see how much the more complex model actually adds.

## What is in the notebook
- Data checks and a stratified 80/20 train/test split
- Preprocessing inside pipelines, so test data never influences training
- 5-fold cross-validation on the training set
- Precision, recall, F1, ROC-AUC and PR-AUC on the test set
- Confusion matrices and Random Forest feature importance

## Run it
Download `creditcard_2023.csv` from [Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/credit-card-fraud-detection-dataset-2023) into a `data/` folder, then:

```bash
pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb
```

## Limitations
The dataset is balanced 50/50, while real fraud is rare, so these models would likely be less precise in practice. The features are anonymised, and the split is random rather than by time.
