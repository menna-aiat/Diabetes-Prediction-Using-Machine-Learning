# Diabetes Prediction Project

## Overview

This project uses Machine Learning to predict whether a record is
classified as having diabetes (`1`) or not (`0`) based on health-related
features.

> **Disclaimer:** This is an educational machine-learning project. Its
> predictions are not a medical diagnosis and should not be used to make
> healthcare decisions.

## Dataset

The project reads the dataset from:

``` text
diabetes_prediction_dataset.csv
```

The target column is `diabetes`.

### Features

-   `gender`
-   `age`
-   `hypertension`
-   `heart_disease`
-   `smoking_history`
-   `bmi`
-   `HbA1c_level`
-   `blood_glucose_level`

## Project Workflow

1.  Load the dataset using Pandas.
2.  Separate the input features (`X`) from the target (`y`).
3.  Split the data into training and testing sets using
    `train_test_split` with stratification.
4.  Preprocess the features:
    -   `StandardScaler` for models that benefit from scaling.
    -   `OneHotEncoder(handle_unknown="ignore")` for categorical
        features.
    -   `ColumnTransformer` to apply the appropriate transformation to
        each column.
5.  Compare several classification models using cross-validation:
    -   K-Nearest Neighbors (KNN)
    -   Support Vector Classifier (SVC)
    -   Random Forest
    -   Decision Tree
    -   Logistic Regression
6.  Evaluate model performance using Accuracy and Recall.
7.  Tune a Decision Tree model with `RandomizedSearchCV`, using Recall
    as the scoring metric.
8.  Evaluate the tuned model with a confusion matrix and classification
    report.
9.  Save the trained preprocessing-and-model pipeline with Joblib.
10. Use the saved pipeline to make predictions on new data.

## Model Selection and Tuning

The initial model comparison uses cross-validation with Recall as the
scoring metric. The Decision Tree is then tuned using
`RandomizedSearchCV`.

The search explores these parameters: - `max_depth` -
`min_samples_split` - `min_samples_leaf` - `criterion`

The selected pipeline is saved as:

``` text
finished model.pkl
```

Recall is emphasized because the project aims to identify as many
positive cases as possible. However, Recall should not be considered
alone; Precision, F1-score, Accuracy, and the confusion matrix should
also be reviewed.

## Requirements

Install the required Python libraries:

``` bash
pip install pandas numpy matplotlib scikit-learn joblib
```

## How to Run

1.  Open the notebook or Python environment used for the project.
2.  Place `diabetes_prediction_dataset.csv` in the working directory.
3.  Run the data loading, preprocessing, model comparison, tuning, and
    evaluation cells.
4.  The trained pipeline will be saved as `finished model.pkl`.

## Load the Saved Model

After the model has been trained and saved, it can be loaded with:

``` python
import joblib

finished_model = joblib.load("finished model.pkl")
```

Prepare new data as a Pandas DataFrame with the same feature names used
during training, then call:

``` python
prediction = finished_model.predict(new_data)
```

The output is a class label: - `1`: the model predicts the positive
class. - `0`: the model predicts the negative class.

## Evaluation Results

Add the final results from your latest run here:

  Metric                    Result
  ------------------------- ------------
  Best parameters           Add result
  Cross-validation Recall   Add result
  Test Accuracy             Add result
  Test Recall               Add result
  Precision                 Add result
  F1-score                  Add result

## Tools and Libraries

-   Python
-   Pandas
-   NumPy
-   Matplotlib
-   Scikit-learn
-   Joblib
