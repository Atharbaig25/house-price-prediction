# House Price Prediction — ML Model Comparison

Comparing 3 machine learning models to predict California 
house prices with 83% accuracy (R² = 0.83).

## Results

| Model | RMSE | R² Score |
|---|---|---|
| Linear Regression | 0.7456 | 0.5758 |
| Random Forest | 0.5053 | 0.8051 |
| **XGBoost** | **0.4718** | **0.8301** |

🏆 XGBoost won — 37% better RMSE than Linear Regression

## Key Finding
Neighborhood income is the most important feature (48.96%) —
nearly 5x more important than house size.

## Model Analysis
![Analysis](outputs/model_analysis.png)

## Tech Stack
- Python
- Scikit-learn (Linear Regression, Random Forest)
- XGBoost
- Pandas, NumPy
- Matplotlib, Seaborn

## Dataset
California Housing Dataset — 20,640 houses, 8 features

## How To Run
pip install pandas scikit-learn xgboost matplotlib seaborn
python notebooks/step2_train.py
python notebooks/step3_visualize.py

## Author
Athar Baig — CS Student, NUML University Hyderabad