"""
house_build.py — trains and saves model on Render server
"""
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
print("Training house price model...")

housing = fetch_california_housing()
df = pd.DataFrame(housing.data, columns=housing.feature_names)
df['Price'] = housing.target
df = df[df['Price'] < 5.0]
df['RoomsPerPerson'] = df['AveRooms'] / df['AveOccup']
df['BedroomRatio']   = df['AveBedrms'] / df['AveRooms']

feature_cols = [
    'MedInc','HouseAge','AveRooms','AveBedrms',
    'Population','AveOccup','Latitude','Longitude',
    'RoomsPerPerson','BedroomRatio'
]
X = df[feature_cols]
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train_scaled, y_train)
r2 = r2_score(y_test, model.predict(X_test_scaled))
print(f"Model trained! R² = {r2:.4f}")

with open(os.path.join(BASE_DIR, 'house_model.pkl'),  'wb') as f: pickle.dump(model,  f)
with open(os.path.join(BASE_DIR, 'house_scaler.pkl'), 'wb') as f: pickle.dump(scaler, f)
print("Saved: house_model.pkl, house_scaler.pkl")
