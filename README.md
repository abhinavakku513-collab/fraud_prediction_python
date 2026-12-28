# Credit Card Fraud Detection

Detecting fraudulent card transactions with scikit-learn. A Random Forest is compared against a Logistic Regression baseline to see how much the more complex model actually adds.

## Results
Scores on a held-out test set of 113,726 transactions:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.9650 | 0.9772 | 0.9522 | 0.9645 | 0.9935 | 0.9944 |
| Random Forest | 0.9855 | 0.9983 | 0.9728 | 0.9853 | 0.9995 | 0.9995 |

The Random Forest missed 1,549 frauds against 2,718 for the baseline, and wrongly flagged 96 genuine transactions against 1,265.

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
