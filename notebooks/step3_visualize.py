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

# ── Setup ──────────────────────────────────────────────
df = pd.read_csv('data/housing.csv')
X = df.drop('MedHouseVal', axis=1)
y = df['MedHouseVal']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train models again for visualization
lr  = LinearRegression().fit(X_train, y_train)
rf  = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
xgb = XGBRegressor(n_estimators=100, random_state=42, verbosity=0).fit(X_train, y_train)

y_pred_lr  = lr.predict(X_test)
y_pred_rf  = rf.predict(X_test)
y_pred_xgb = xgb.predict(X_test)

# ── Create figure with 4 charts ────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('House Price Prediction — Model Analysis', 
             fontsize=16, fontweight='bold', y=1.02)

# ── Chart 1: Model Comparison Bar Chart ───────────────
ax1 = axes[0, 0]
models_names = ['Linear\nRegression', 'Random\nForest', 'XGBoost']
r2_scores    = [
    r2_score(y_test, y_pred_lr),
    r2_score(y_test, y_pred_rf),
    r2_score(y_test, y_pred_xgb)
]
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bars = ax1.bar(models_names, r2_scores, color=colors, 
               edgecolor='white', linewidth=1.5)
ax1.set_title('Model Comparison — R² Score', 
              fontweight='bold', pad=10)
ax1.set_ylabel('R² Score (higher = better)')
ax1.set_ylim(0, 1)
ax1.axhline(y=0.8, color='gray', linestyle='--', 
            alpha=0.5, label='0.8 threshold')

for bar, score in zip(bars, r2_scores):
    ax1.text(bar.get_x() + bar.get_width()/2, 
             bar.get_height() + 0.01,
             f'{score:.3f}', ha='center', 
             fontweight='bold', fontsize=11)
ax1.legend()

# ── Chart 2: Actual vs Predicted ──────────────────────
ax2 = axes[0, 1]
ax2.scatter(y_test, y_pred_xgb, alpha=0.3, 
            color='#45B7D1', s=10)
ax2.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', linewidth=2, label='Perfect prediction')
ax2.set_title('XGBoost — Actual vs Predicted Prices', 
              fontweight='bold', pad=10)
ax2.set_xlabel('Actual Price')
ax2.set_ylabel('Predicted Price')
ax2.legend()

# ── Chart 3: Feature Importance ───────────────────────
ax3 = axes[1, 0]
importance = pd.DataFrame({
    'Feature':    X.columns,
    'Importance': xgb.feature_importances_
}).sort_values('Importance', ascending=True)

colors_imp = ['#FF6B6B' if i == len(importance)-1 
              else '#45B7D1' for i in range(len(importance))]
bars3 = ax3.barh(importance['Feature'], 
                  importance['Importance'],
                  color=colors_imp)
ax3.set_title('Feature Importance — XGBoost', 
              fontweight='bold', pad=10)
ax3.set_xlabel('Importance Score')

for bar, val in zip(bars3, importance['Importance']):
    ax3.text(bar.get_width() + 0.005, 
             bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=9)

# ── Chart 4: Price Distribution ───────────────────────
ax4 = axes[1, 1]
ax4.hist(df['MedHouseVal'] * 100000, bins=50, 
         color='#4ECDC4', edgecolor='white', 
         linewidth=0.5, alpha=0.8)
ax4.axvline(x=df['MedHouseVal'].mean() * 100000,
            color='#FF6B6B', linewidth=2,
            label=f'Mean: ${df["MedHouseVal"].mean()*100000:,.0f}')
ax4.axvline(x=df['MedHouseVal'].median() * 100000,
            color='#45B7D1', linewidth=2, linestyle='--',
            label=f'Median: ${df["MedHouseVal"].median()*100000:,.0f}')
ax4.set_title('House Price Distribution', 
              fontweight='bold', pad=10)
ax4.set_xlabel('Price (USD)')
ax4.set_ylabel('Number of Houses')
ax4.legend()
ax4.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, p: f'${x:,.0f}'))
plt.xticks(rotation=45)

plt.tight_layout()
plt.savefig('outputs/model_analysis.png', 
            dpi=150, bbox_inches='tight',
            facecolor='white')
print("✓ Chart saved to outputs/model_analysis.png")
plt.show()
print("✓ Visualization complete!")