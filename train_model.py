import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.metrics import r2_score

# Load Dataset
df = pd.read_csv("data/Housing.csv")

# Convert categorical columns if any
df = pd.get_dummies(df, drop_first=True)

# Features and Target
X = df.drop("price", axis=1)
y = df["price"]

# Split Data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Base Models
base_models = [
    ('lr', LinearRegression()),
    ('dt', DecisionTreeRegressor()),
    ('rf', RandomForestRegressor())
]

# Meta Model
meta_model = LinearRegression()

# Stacking Regressor
model = StackingRegressor(
    estimators=base_models,
    final_estimator=meta_model
)

# Train
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)

print("R2 Score:", r2_score(y_test, pred))

# Save Model
with open("models/stacking_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model Saved Successfully")