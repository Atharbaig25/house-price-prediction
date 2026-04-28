import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import pickle

# ── Load dataset ───────────────────────────────────────
df = pd.read_csv('data/housing.csv')
print("✓ Data loaded:", df.shape)

# ── Split features and target ──────────────────────────
# X = everything we use to predict (features)
# y = what we are predicting (house price)
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']

print("\nFeatures used to predict:")
for col in X.columns:
    print(f"  • {col}")
print(f"\nTarget: MedHouseVal (house price)")

# ── Split into train and test sets ─────────────────────
# 80% training, 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\n✓ Training samples: {X_train.shape[0]}")
print(f"✓ Testing samples:  {X_test.shape[0]}")

# ── Train 3 models and compare ─────────────────────────
models = {
    'Linear Regression': LinearRegression(),
    'Random Forest':     RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost':           XGBRegressor(n_estimators=100, random_state=42, verbosity=0)
}

results = {}

print("\n" + "="*50)
print("TRAINING AND EVALUATING 3 MODELS:")
print("="*50)

for name, model in models.items():
    print(f"\n⏳ Training {name}...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions on test set
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)
    
    results[name] = {'RMSE': rmse, 'R2': r2, 'model': model}
    
    print(f"✓ {name} done!")
    print(f"  RMSE: {rmse:.4f} (lower is better)")
    print(f"  R²:   {r2:.4f} (higher is better, max=1.0)")

# ── Print comparison table ─────────────────────────────
print("\n" + "="*50)
print("MODEL COMPARISON TABLE:")
print("="*50)
print(f"{'Model':<25} {'RMSE':>10} {'R² Score':>10}")
print("-"*50)
for name, res in results.items():
    print(f"{name:<25} {res['RMSE']:>10.4f} {res['R2']:>10.4f}")

# ── Find best model ────────────────────────────────────
best_name = min(results, key=lambda x: results[x]['RMSE'])
best_model = results[best_name]['model']
print(f"\n🏆 Best model: {best_name}")
print(f"   RMSE: {results[best_name]['RMSE']:.4f}")
print(f"   R²:   {results[best_name]['R2']:.4f}")

# ── Save best model ────────────────────────────────────
with open('outputs/best_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)

with open('outputs/feature_names.pkl', 'wb') as f:
    pickle.dump(list(X.columns), f)

print(f"\n✓ Best model saved to outputs/best_model.pkl")

# ── Feature importance ─────────────────────────────────
print("\n" + "="*50)
print("FEATURE IMPORTANCE (XGBoost):")
print("="*50)
xgb_model = results['XGBoost']['model']
importance = pd.DataFrame({
    'Feature':    X.columns,
    'Importance': xgb_model.feature_importances_
}).sort_values('Importance', ascending=False)

for _, row in importance.iterrows():
    bar = '█' * int(row['Importance'] * 100)
    print(f"{row['Feature']:<15} {bar} {row['Importance']:.4f}")

# ── Test with custom prediction ────────────────────────
print("\n" + "="*50)
print("PREDICT A CUSTOM HOUSE:")
print("="*50)

sample_house = pd.DataFrame([{
    'MedInc':    5.0,
    'HouseAge':  20.0,
    'AveRooms':  6.0,
    'AveBedrms': 1.0,
    'Population':1000.0,
    'AveOccup':  3.0,
    'Latitude':  37.0,
    'Longitude': -120.0
}])

prediction = best_model.predict(sample_house)[0]
print(f"House details: 6 rooms, 20 years old, good neighborhood")
print(f"Predicted price: ${prediction * 100000:,.0f}")

print("\n✓ All done!")