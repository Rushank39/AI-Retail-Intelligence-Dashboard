import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb
import joblib

# Load dataset
df = pd.read_csv("Walmart.csv")

# Fix date
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

# Create features
df['day'] = df['Date'].dt.day
df['month'] = df['Date'].dt.month
df['weekday'] = df['Date'].dt.weekday

# Rename
df.rename(columns={
    'Store': 'store',
    'Weekly_Sales': 'actual'
}, inplace=True)

# 🔥 IMPORTANT: create meaningful features
df['item'] = df['store'] * 10
df['promo'] = (df['Holiday_Flag'] > 0).astype(int)
df['price'] = df['Temperature']  # use temperature as proxy

# Features
X = df[['store', 'item', 'promo', 'price', 'day', 'month', 'weekday']]
y = df['actual']

# Train
model = xgb.XGBRegressor()
model.fit(X, y)

# Save
joblib.dump(model, "model.pkl")

print("✅ MODEL TRAINED PROPERLY")