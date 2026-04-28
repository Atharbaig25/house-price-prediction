import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ── Load dataset ───────────────────────────────────────
df = pd.read_csv('data/housing.csv')

# ── Basic exploration ──────────────────────────────────
print("="*50)
print("DATASET SHAPE:")
print(f"{df.shape[0]} rows x {df.shape[1]} columns")

print("\n" + "="*50)
print("COLUMN NAMES AND TYPES:")
print(df.dtypes)

print("\n" + "="*50)
print("FIRST 5 ROWS:")
print(df.head())

print("\n" + "="*50)
print("BASIC STATISTICS:")
print(df.describe())

print("\n" + "="*50)
print("MISSING VALUES:")
print(df.isnull().sum())

print("\n" + "="*50)
print("TARGET VARIABLE — MedHouseVal:")
print(f"Minimum price:  ${df['MedHouseVal'].min()*100000:,.0f}")
print(f"Maximum price:  ${df['MedHouseVal'].max()*100000:,.0f}")
print(f"Average price:  ${df['MedHouseVal'].mean()*100000:,.0f}")
print(f"Median price:   ${df['MedHouseVal'].median()*100000:,.0f}")

print("\n✓ Exploration complete!")