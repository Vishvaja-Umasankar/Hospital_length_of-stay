# Hospital Length of Stay Prediction

**End-to-end data science and machine learning project: predict how long a patient will stay in hospital, flag likely overstays on the day of admission, and translate the model into dollars and beds.**

`Python` · `pandas` · `scikit-learn` · `CatBoost` · `LightGBM` · `XGBoost` · `SHAP` · `imbalanced-learn`

## Data Science + Machine Learning in One Project

This project covers the full lifecycle, from raw data to a business decision:

| Data Science | Machine Learning |
|---|---|
| Data validation, cleaning and domain-range checks | Regression model (CatBoost) for length of stay in days |
| Leakage detection and feature preparation | Classification model (LightGBM) for 6+ day overstays |
| Exploratory analysis, outlier and target analysis | Model comparison, hyperparameter tuning and class-imbalance experiments |
| Statistical and business interpretation of findings | Threshold selection, evaluation, bias/variance and robustness checks |
| Cost, bed-capacity and ROI analysis | SHAP explainability and what-if analysis |

## Highlights

- **Two models, one workflow.** A CatBoost regression model predicts length of stay in days (test R² ≈ 0.97, MAE ≈ 0.28 days). A LightGBM classifier flags patients likely to stay 6 or more days (test recall ≈ 0.99, ROC-AUC ≈ 0.996).
- **Business impact, not just metrics.** Planning discharge only for flagged patients is estimated to be worth about **$11.8M a year** across 100,000 admissions, which is 94% of what a perfect model would earn. Planning for every patient would *lose* $5.9M. Assumptions are stated and cited in the notebook.
- **Explainable.** SHAP shows what drives each prediction. Readmission history is the dominant driver, and the notebook explains why an individual patient was flagged.
- **Rigorous methodology.** Leakage checks, a 70/15/15 train/validation/test split with a seed, tuning on train only, model selection on validation, threshold chosen on validation, and a test set scored once.

## Business Problem

Hospitals have limited beds. Patients with long stays use a disproportionate share of them: here, overstays are 25% of patients but 46% of all bed-days. If a hospital can identify likely overstays at admission, it can start discharge planning early.

The project answers three questions a hospital manager would ask:

1. How long will this patient stay?
2. Which patients will stay 6 days or more?
3. What is the model worth, and why does it flag a particular patient?

## Dataset

[Hospital Length of Stay Dataset – Microsoft (Kaggle)](https://www.kaggle.com/datasets/aayushchou/hospital-length-of-stay-dataset-microsoft): 100,000 admissions, 28 columns covering readmission count, gender, 11 condition flags, lab values, vital signs, facility and length of stay. Redistribution follows the source's licensing terms.

## Approach

### 1. Data quality and EDA (`Data_Science_Project.ipynb`)
- Checked types, nulls, duplicates, impossible values and domain ranges. Removed one row with a negative glucose value.
- Flagged `respiration`: 65% of values are exactly 6.5, which looks like a default fill value.
- Excluded `eid` and `discharged`. Discharge date minus admission date gives the target exactly, so using it would be leakage.
- Outlier analysis with a documented keep/cap decision per feature.
- Target analysis: right-skewed stay lengths; the 6-day cut-off gives a 26% positive class.

### 2. Regression: predict length of stay
Five models were tuned with randomized search and cross-validation on the training set and compared on validation: Linear Regression, Decision Tree, XGBoost, LightGBM and **CatBoost (selected)**.

| Set | MAE (days) | MAPE | RMSE | R² |
|---|---|---|---|---|
| Validation | 0.2816 | 9.71% | 0.3838 | 0.9737 |
| Test | 0.2847 | 9.78% | 0.3879 | 0.9733 |

### 3. Classification: flag overstays (6+ days)
- Eight baseline classifiers, then an **imbalance experiment** (class weights, random oversampling, SMOTE-NC). Resampling did not help.
- Four models tuned for PR-AUC: Logistic Regression, Decision Tree, Hist Gradient Boosting and **LightGBM (selected)**.
- Decision threshold (0.21) chosen on validation with an F2 rule, because missing an overstay costs more than a false alarm.

| Set | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Test | 0.894 | 0.992 | 0.941 | 0.996 | 0.990 |

Also included: learning curves (bias/variance), error analysis, 5-fold stability, feature ablation, label-threshold sensitivity, and recall checks across facilities and gender.

### 4. Business value and explainability (`Final_Models_Business_Analytics.ipynb`)
- **Dollar value of the confusion matrix:** each caught overstay, false alarm and missed overstay is priced using stated assumptions ($1,000 per bed-day, 0.73 days saved by early discharge planning, $250 per plan).
- **Cut-off by value:** the F2 cut-off is within about $21,000 a year of the value-optimal cut-off.
- **Beds:** Little's Law translates the days saved into roughly 52 beds freed per day (about 1,091 beds occupied on average).
- **SHAP:** global drivers, area-level importance (readmissions, facility, psychiatric, labs), dependence plots, a "what if we prevent a readmission?" test and a per-patient explanation of a flag.

## Key Findings

- Readmission history (`rcount`) is the strongest driver of both models. Without it, classification PR-AUC falls from 0.991 to 0.571.
- Planning for every patient loses money because about three in four patients go home within 5 days anyway; the model is what makes the plan pay.
- Most misclassifications are borderline patients who stayed 4 or 5 days.

## Limitations

- The data appears synthetic, and the near-perfect scores are probably optimistic compared with real hospital data.
- The dollar figures rest on assumptions from published sources, not this hospital's costs.
- The 6-day cut-off is a project choice and scores change with it.
- Predictions should support bed planning, not individual care decisions.

## Repository Structure

```text
Hospital_length_of-stay/
├── README.md
├── requirements.txt
├── LengthOfStay.csv                       # source data
├── Data_Science_Project.ipynb             # EDA, cleaning, regression and classification models
└── Final_Models_Business_Analytics.ipynb  # final models, cost/bed impact, SHAP explanations
```

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook
```

Open `Data_Science_Project.ipynb` first, then `Final_Models_Business_Analytics.ipynb`. If `LengthOfStay.csv` is not found, the notebooks download it from Google Drive.

## Disclaimer

Educational and portfolio project. Not for real-world patient-care decisions without validation, governance and expert oversight.

## Author

**Vishvaja Umasankar** · [GitHub](https://github.com/Vishvaja-Umasankar/vishvaja-umasankar)
