# Customer Churn Prediction – Day 50 Finalization

## Project status
This Day 50 package is built from the uploaded `customer_churn_predictions.csv`.
That file contains **1,600 prediction records** and the columns:
`Customer_ID`, `Predicted_Churn_Probability`, `Predicted_Class`, `Risk_Category`.

**Important:** This is a prediction-output file, not the original labeled training
dataset. The fitted model (`final_model.joblib`), original 8,000-record labeled
dataset, earlier Day 36–49 notebooks, and held-out ground-truth labels were not
included in this upload. Therefore this package does not claim verified model
accuracy or reproduce training results.

## Actual output summary
- Predicted Churn: 81 (5.06%)
- Predicted No Churn: 1,519 (94.94%)
- High risk: 36 (2.25%)
- Medium risk: 220 (13.75%)
- Low risk: 1,344 (84.00%)
- Missing values: 0
- Duplicate customer IDs: 0
- Probability range: 0.00–0.83

## Folder structure
- `data/predictions/`: uploaded prediction export
- `notebooks/`: Day 50 output-validation notebook
- `src/`: data checks, preprocessing status, model-loading entry point
- `models/`: place verified `final_model.joblib` here when available
- `reports/`: final PDF report and model-comparison template
- `presentation/`: 7-slide final presentation
- `outputs/`: prediction summary CSV

## Run
From the `Complete_Project` folder:

```bash
pip install -r requirements.txt
python src/validate_predictions.py
```

To run the notebook, open `notebooks/14_Day50_Prediction_Validation.ipynb`
in Jupyter Notebook or Google Colab. In Colab, upload the project folder or
update the relative data path.

## Model inference
`src/predict_churn.py` is deliberately guarded. It loads only a verified
preprocessing-plus-estimator pipeline saved as `models/final_model.joblib`.
It raises a clear error when that artifact is absent; it does not invent a model.

## Metrics and model comparison
Accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix, and a fair
comparison of Logistic Regression, Decision Tree, and Random Forest require
ground-truth labels and predictions on the same held-out test set. Fill
`reports/Model_Comparison.csv` only from the actual evaluation notebook outputs.

## Privacy
Do not upload private customer information, credentials, or confidential company data.
