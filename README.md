# 🏠 House Prices - Advanced Regression Techniques

![Python](https://img.shields.io/badge/Python-3.14-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-3.0.5-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-2.5.1-013243?logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-Regression-red)
![LightGBM](https://img.shields.io/badge/LightGBM-Regression-green)
![CatBoost](https://img.shields.io/badge/CatBoost-Regression-yellow)
![FastAPI](https://img.shields.io/badge/FastAPI-API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Container-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

A house price prediction project using the Kaggle **House Prices - Advanced Regression Techniques** dataset.

The project includes data analysis, cleaning, feature engineering, training and comparing regression models, and generating predictions. It also includes a FastAPI application that allows users to enter house details and get price predictions through a web interface.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Workflow](#workflow)
- [Feature Engineering](#feature-engineering)
- [Model Training and Selection](#model-training-and-selection)
- [Hyperparameter Optimization](#hyperparameter-optimization)
- [Web API](#web-api)
- [Installation](#installation)
- [How to Run](#how-to-run)
- [Running with Docker](#running-with-docker)
- [Results](#results)
- [Tech Stack](#tech-stack)
- [License](#license)

---

## Overview

The dataset contains information about residential houses in Ames, Iowa, with 79 explanatory variables describing different property characteristics.

The target is `SalePrice`, which represents the final sale price of each house.

The project is divided into six notebooks, covering data exploration, preprocessing, feature engineering, model training, evaluation, and prediction generation.

A FastAPI application is also included to use the trained model for predictions through a simple web form.

## Project Structure

```text
Housing-Prices-Sklearn/
│
├── api/
│   └── main.py
│
├── front_end/
│   └── index.html
│
├── datasets/
│   ├── raw/
│   │   ├── data.csv
│   │   ├── sample_submission.csv
│   │   ├── test.csv
│   │   └── train.csv
│   │
│   └── processed/
│       ├── cleaned_test_data.csv
│       ├── cleaned_train_data.csv
│       ├── final_test.csv
│       ├── final_train.csv
│       ├── model_evaluation_results.csv
│       └── submission.csv
│
├── models/
│   ├── Cat_Boost_Regressor_model.pkl
│   ├── Gradient_Boosting_Regressor_model.pkl
│   ├── LGBM_Regressor_model.pkl
│   ├── Linear_Regression_model.pkl
│   ├── Random_Forest_Regressor_model.pkl
│   ├── XGB_Regressor_model.pkl
│   ├── feature_configration.json
│   └── ridge_model.pkl
│
├── notebooks/
│   ├── 01_EDA_cleaning_train.ipynb
│   ├── 01.2_claning_Test.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_train_model.ipynb
│   ├── 04_Evaluate_models.ipynb
│   ├── 05_predictions.ipynb
│   └── catboost_info/
│
├── .dockerignore
├── Dockerfile
└── requirements.txt
```

## Workflow

The project is organized into six notebooks:

**1. `01_EDA_cleaning_train.ipynb`**

- Exploring the training dataset.
- Analyzing missing values.
- Handling missing data.
- Detecting and removing outliers.
- Applying `log1p` transformation to `SalePrice`.

**2. `01.2_claning_Test.ipynb`**

Applying the cleaning steps to the test dataset using the corresponding preprocessing approach.

**3. `02_feature_engineering.ipynb`**

- Creating new features from existing columns.
- Encoding categorical variables.
- Selecting features using `SelectPercentile`.

**4. `03_train_model.ipynb`**

Training and comparing nine regression models using 5-Fold Cross-Validation, then applying hyperparameter optimization to seven selected models.

**5. `04_Evaluate_models.ipynb`**

Evaluating the trained models and comparing their performance.

**6. `05_predictions.ipynb`**

Using the selected model to generate predictions and save the final `submission.csv` file.

## Feature Engineering

Several features were created to provide additional information about each property.

| Feature | Description |
|---|---|
| `HouseAge` | Age of the house at the time of sale |
| `TotalSF` | Total area of the basement, first floor, and second floor |
| `TotalBathrooms` | Total full and half bathrooms, including basement bathrooms |
| `TotalPorchSF` | Combined porch and deck area |
| `NonBedroomRooms` | Above-ground rooms excluding bedrooms |
| `HasGarage` | Indicates whether the house has a garage |
| `HasBasement` | Indicates whether the house has a basement |
| `HasFirePlace` | Indicates whether the house has a fireplace |
| `HasPool` | Indicates whether the house has a pool |
| `YearsSinceRemodel` | Years since the last remodel |
| `GarageAreaPerCar` | Garage area divided by the number of cars |
| `GarageAge` | Age of the garage at the time of sale |
| `QualityArea` | Overall quality multiplied by living area |
| `TotalSF_per_Room` | Total square footage divided by the number of rooms |

Categorical features were encoded, and feature selection was applied to reduce the number of input features.

## Model Training and Selection

Nine regression models were initially trained and compared:

1. Linear Regression
2. Lasso Regression
3. Ridge Regression
4. Decision Tree Regressor
5. Random Forest Regressor
6. Gradient Boosting Regressor
7. XGBoost Regressor
8. LightGBM Regressor
9. CatBoost Regressor

The models were evaluated using 5-Fold Cross-Validation with two metrics:

- **R² Score:** Measures how well the model explains the variance in the target.
- **RMSE:** Measures the prediction error. Lower values indicate better performance.

After the initial comparison, seven models were selected for further tuning.

## Hyperparameter Optimization

`RandomizedSearchCV` was used to search for better hyperparameter combinations for the seven selected models.

The search used:

- 5-Fold Cross-Validation.
- RMSE as the scoring metric.
- Randomized hyperparameter combinations.

The selected models were:

- CatBoost Regressor
- Ridge Regression
- Gradient Boosting Regressor
- LightGBM Regressor
- Linear Regression
- XGBoost Regressor
- Random Forest Regressor

**Final Model: CatBoost Regressor**

CatBoost was selected as the final model based on the reported cross-validation RMSE results. It is also used in the FastAPI application.

**Note:** The target variable was transformed using `log1p(SalePrice)`. Therefore, the RMSE values reported during training and hyperparameter optimization are on the log-transformed scale, not the original house price scale.

## Web API

The project includes a FastAPI application in `api/main.py` and a simple HTML interface in `front_end/index.html`.

The trained CatBoost model expects 232 features after preprocessing and encoding. Instead of asking users to enter all these values, the web interface collects 15 house-related inputs.

The remaining features are filled automatically using default values calculated from `final_train.csv`:

- Numeric features use their median values.
- One-hot encoded categorical features use their most frequent category values.

The default values and expected feature columns are stored in:

`models/feature_configration.json`

Since the model predicts `log1p(SalePrice)`, `np.expm1()` is applied to convert the prediction back to the original price scale.

To start the API locally:

```bash
uvicorn api.main:app --reload
```

Open the following address in your browser:

```text
http://127.0.0.1:8000
```

## Installation

Clone the repository:

```bash
git clone https://github.com/Hassan-mahmoud33/Housing-Prices-Sklearn.git

cd Housing-Prices-Sklearn
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

**Main dependencies:**

```text
pandas==3.0.5
numpy==2.5.1
matplotlib==3.11.1
seaborn
scikit-learn
xgboost
lightgbm
catboost
joblib
fastapi
uvicorn
```

## How to Run

Run the notebooks in the following order:

```text
01_EDA_cleaning_train.ipynb
        ↓
01.2_claning_Test.ipynb
        ↓
02_feature_engineering.ipynb
        ↓
03_train_model.ipynb
        ↓
04_Evaluate_models.ipynb
        ↓
05_predictions.ipynb
```

The processed datasets are saved in `datasets/processed/`.

The final predictions are saved in:

```text
datasets/processed/submission.csv
```

The notebooks also check whether the environment is running on Kaggle or locally and select the appropriate data path.

## Running with Docker

The API can also be run using Docker.

Build the image:

```bash
docker build -t housing-price-api .
```

Run the container:

```bash
docker run -p 8000:8000 housing-price-api
```

Open:

```text
http://localhost:8000
```

to access the web interface.

## Results

- **Initial Models:** 9 regression models.
- **Optimized Models:** 7 regression models.
- **Validation:** 5-Fold Cross-Validation.
- **Optimization:** RandomizedSearchCV.
- **Final Model:** CatBoost Regressor.
- **Evaluation Metrics:** R² Score and RMSE.

Model evaluation results are saved in:

`datasets/processed/model_evaluation_results.csv`

## Tech Stack

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn, XGBoost, LightGBM, CatBoost
- **Feature Selection:** SelectPercentile
- **Hyperparameter Tuning:** RandomizedSearchCV
- **Model Saving:** Joblib
- **API:** FastAPI, Uvicorn
- **Deployment:** Docker

## License

This project is licensed under the MIT License.
