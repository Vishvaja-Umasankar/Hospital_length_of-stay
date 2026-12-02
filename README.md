# Hospital Length of Stay Prediction

## Project Overview

This project explores how data engineering and machine learning can be used to predict hospital Length of Stay (LOS). Accurate length-of-stay predictions can help hospitals plan bed availability, allocate resources, and support discharge planning.

The project uses a hospital dataset containing patient admission information, medical condition indicators, laboratory measurements, and length-of-stay records. It focuses on building a reproducible data preparation workflow and developing machine learning models for regression and classification.

## Business Problem

Hospitals need to manage limited beds and healthcare resources while providing appropriate patient care. Patients with longer hospital stays can increase resource demand and affect bed availability.

The objective is to use historical patient data to:

- Predict the expected hospital length of stay in days.
- Identify patients whose stays may exceed a defined threshold.
- Explore patterns in patient characteristics and hospital stay duration.
- Develop a structured, reusable data processing workflow.

## Dataset

**Dataset:** Hospital Length of Stay Dataset – Microsoft

**Source:** [Kaggle – Hospital Length of Stay Dataset](https://www.kaggle.com/datasets/aayushchou/hospital-length-of-stay-dataset-microsoft)

**Dataset size:** 100,000 records and 28 columns.

The dataset includes:

- Admission and discharge dates
- Readmission counts
- Patient gender
- Medical condition indicators
- Laboratory measurements
- Vital-sign measurements
- Hospital facility identifiers
- Length of stay in days

The dataset will be used for analysis and model development. Any dataset redistribution will follow the original source's licensing terms.

## Project Objectives

1. Inspect the dataset structure, data types, and data quality.
2. Identify missing values, duplicate records, invalid values, and potential data leakage.
3. Clean and transform the data using reproducible Python workflows.
4. Perform exploratory data analysis to understand length-of-stay patterns.
5. Build a regression model to predict length of stay.
6. Build a classification model to identify potentially extended hospital stays.
7. Evaluate model performance using appropriate metrics.
8. Document the workflow, results, limitations, and future improvements.

## Data Engineering Workflow

The project follows a structured workflow:

1. **Data ingestion:** Load the source dataset into Python using pandas.
2. **Data validation:** Inspect column types, missing values, duplicate records, and invalid values.
3. **Data cleaning:** Correct data types and handle invalid measurements.
4. **Data transformation:** Prepare features and derive the classification target.
5. **Feature preparation:** Exclude identifiers and variables that could cause target leakage.
6. **Model development:** Prepare data for regression and classification models.
7. **Evaluation:** Compare model performance and document findings.

The workflow will be organized into reusable scripts and notebooks as the project develops.

## Machine Learning Approach

### 1. Regression

The regression task predicts the number of days a patient stays in hospital.

- **Target variable:** `lengthofstay`
- **Objective:** Predict the expected length of stay in days.
- **Evaluation metrics:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R².

### 2. Classification

The classification task identifies whether a hospital stay is extended.

- **Target variable:** `long_stay`
- **Threshold:** A stay of 6 days or more (`lengthofstay >= 6`) is classified as an extended stay (`1`); otherwise, it is classified as not extended (`0`).
- **Evaluation metrics:** Precision, recall, F1-score, confusion matrix, and accuracy.

The classification threshold is an initial project definition and will be assessed for suitability.

## Data Quality and Leakage Prevention

The initial data exploration identified several considerations:

- The dataset contains no missing values according to the initial null-value check.
- Duplicate records were not detected in the initial checks.
- One negative glucose value was identified and marked as missing for further handling.
- The `respiration` column contains a large concentration of values at 6.5, which requires cautious interpretation.
- The `eid` identifier will not be used as a predictive feature.
- The `discharged` date will be excluded from model inputs because it directly reveals length of stay when combined with the admission date.
- The admission date will be assessed carefully before deciding whether it provides useful predictive information.

These checks help reduce data-quality problems and prevent information leakage into model training.

## Technology Stack

- Python
- pandas
- NumPy
- Matplotlib
- Seaborn
- scikit-learn
- Jupyter Notebook / Google Colab
- Git and GitHub

## Repository Structure

```text
Hospital_length_of-stay/
├── README.md
├── requirements.txt
├── LengthOfStay.csv                      # source data (Kaggle / Microsoft)
├── Data_Science_Project.ipynb            # Milestones 3-4: EDA, cleaning, regression + classification models
└── Final_Models_Business_Analytics.ipynb # final models, cost/bed impact, SHAP explanations
```

To run: `pip install -r requirements.txt`, then open the notebooks. If `LengthOfStay.csv` is not found, the notebooks download it from Google Drive.

## Evaluation and Results

Splits are 70% train / 15% validation / 15% test. Tuning used the training set, model selection used validation, and the test set was scored once. Figures below come from the notebook outputs of a single, unseeded run, so they can shift slightly when re-run.

**Regression (CatBoost, selected on validation RMSE)** – compared with Linear Regression, Decision Tree, XGBoost and LightGBM.

| Set | MAE | MAPE (%) | RMSE | R² |
|---|---|---|---|---|
| Validation | 0.2816 | 9.71 | 0.3838 | 0.9737 |
| Test | 0.2847 | 9.78 | 0.3879 | 0.9733 |

**Classification (LightGBM, long stay = 6+ days, about 26% of patients)** – compared with Logistic Regression, Decision Tree and Hist Gradient Boosting after a baseline round of eight models and an imbalance experiment. Threshold 0.21 was chosen on validation.

| Set | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Test | 0.894 | 0.992 | 0.941 | 0.996 | 0.990 |

**Key findings**
- `rcount` (readmissions in the last 180 days) is by far the strongest driver; without it classification PR-AUC falls from 0.991 to 0.571.
- Resampling (oversampling, SMOTE-NC) did not help.
- `Final_Models_Business_Analytics.ipynb` converts the models into estimated cost and bed impact using stated assumptions, and explains predictions with SHAP.

**Limitations**
- The data appears synthetic, and the near-perfect scores are likely optimistic compared with real hospital data.
- `respiration` has 65% of values at exactly 6.5, which looks like a default fill value.
- The 6-day cut-off is a project choice; scores change with it.
- Train/validation/test splits in the main notebook are not seeded.

## Future Improvements

- Build a reusable and automated data validation pipeline.
- Add automated tests for data quality and transformation rules.
- Compare multiple regression and classification algorithms.
- Investigate class imbalance in the extended-stay target.
- Track experiments and model performance.
- Explore a scheduled pipeline for processing new data.
- Consider model deployment and monitoring as future extensions.

## Disclaimer

This project is for educational and portfolio purposes. Predictions are not intended to replace clinical judgment or support real-world patient-care decisions without appropriate validation, governance, and expert oversight.

## Author

**Vishvaja Umasankar**

GitHub: https://github.com/Vishvaja-Umasankar/vishvaja-umasankar
