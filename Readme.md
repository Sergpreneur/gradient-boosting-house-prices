# 🏠 Ames House Prices – Machine Learning Project

This project solves the Kaggle **House Prices: Advanced Regression Techniques** competition using feature engineering, regularized linear models, gradient boosting, and model ensembling.

Achieved: **Top 125 on Kaggle leaderboard**

---

## 📌 Problem

Predict the final sale price of residential homes in Ames, Iowa using 79 explanatory variables describing various property features.

Evaluation metric:  
**Root Mean Squared Error (RMSE) on log(SalePrice)**

---

## 🧠 Approach

### 1️⃣ Data Preprocessing
- Log transformation of target variable (`log1p(SalePrice)`)
- Proper handling of missing values:
  - `NA` interpreted as `"None"` for categorical features where missing means absence
  - Zero-filling for numeric features like garage and basement areas
- One-hot encoding for categorical variables
- Median imputation for numeric features

---

### 2️⃣ Feature Engineering
Created additional high-impact features:

- `TotalSF` – total square footage
- `Age` – house age at time of sale
- `TotalBath` – weighted bathroom count
- Squared area features for non-linear effects
- Interaction features (e.g., `OverallQual × GrLivArea`)

---

### 3️⃣ Models Used

| Model        | Type                     |
|-------------|--------------------------|
| Ridge       | Linear Regression (L2)   |
| ElasticNet  | Regularized Linear Model |
| LightGBM    | Gradient Boosting Trees  |
| XGBoost     | Gradient Boosting Trees  |

Best single model: **XGBoost**

---

### 4️⃣ Ensembling

Weighted averaging of top models:

- 70% XGBoost
- 25% LightGBM
- 5% ElasticNet

Ensembling reduced generalization error and improved leaderboard score.

---

## 📊 Key Insights

Top predictors of house price:

- Overall material and finish quality
- Above-ground living area
- Garage capacity and area
- Basement square footage
- Year built

Gradient boosting significantly outperformed linear models due to nonlinear interactions in tabular data.

---

## 🛠 Tech Stack

- Python
- pandas
- numpy
- scikit-learn
- LightGBM
- XGBoost
- matplotlib

---

## 📂 Repository Structure
├── data/
│ ├── train.csv
│ ├── test.csv
│
├── notebooks/
│ └── house_prices.ipynb
│
├── submission.csv
└── README.md


---

## 🎯 What I Learned

- Importance of proper missing value interpretation
- Why gradient boosting dominates tabular ML
- Feature engineering > hyperparameter tuning
- Value of cross-validation for robust evaluation
- How model ensembling improves performance

---

## 🚀 Future Improvements

- Add CatBoost for categorical optimization
- Implement stacking (meta-model)
- Perform SHAP analysis for model interpretability
- Hyperparameter optimization with Optuna

---

## 📎 Kaggle Competition

House Prices: Advanced Regression Techniques  
https://www.kaggle.com/competitions/home-data-for-ml-course

---
