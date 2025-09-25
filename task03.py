import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. Load dataset
df = pd.read_csv("Housing.csv")

print("First 5 rows of dataset:")
print(df.head())
print("\nDataset shape:", df.shape)

# 2. Preprocessing
# Target column
target_col = "price"

X = df.drop(target_col, axis=1)
y = df[target_col]

# Encode categorical variables
X = pd.get_dummies(X, drop_first=True)

print("\nColumns after encoding:", X.columns.tolist())

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTrain shape: {X_train.shape}, Test shape: {X_test.shape}")

# 4. Simple Linear Regression (pick top correlated feature)
corr = pd.concat([X, y], axis=1).corr()[target_col].drop(target_col)
top_feature = corr.abs().sort_values(ascending=False).index[0]

X_train_simple = X_train[[top_feature]]
X_test_simple = X_test[[top_feature]]

simple_model = LinearRegression()
simple_model.fit(X_train_simple, y_train)
y_pred_simple = simple_model.predict(X_test_simple)

print("\n--- Simple Linear Regression ---")
print(f"Top feature: {top_feature}")
print(f"Intercept: {simple_model.intercept_:.3f}")
print(f"Coefficient for {top_feature}: {simple_model.coef_[0]:.3f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred_simple):.3f}")
print(f"MSE: {mean_squared_error(y_test, y_pred_simple):.3f}")
print(f"R²: {r2_score(y_test, y_pred_simple):.3f}")

# Plot regression line
plt.figure(figsize=(8, 6))
plt.scatter(X_test_simple, y_test, label="Actual")
x_line = np.linspace(X_test_simple.min(), X_test_simple.max(), 100).reshape(-1, 1)
y_line = simple_model.predict(x_line)
plt.plot(x_line, y_line, color="red", label="Regression Line")
plt.xlabel(top_feature)
plt.ylabel(target_col)
plt.title(f"Simple Linear Regression: {top_feature} vs {target_col}")
plt.legend()
plt.show()

# 5. Multiple Linear Regression
multi_model = LinearRegression()
multi_model.fit(X_train, y_train)
y_pred_multi = multi_model.predict(X_test)

print("\n--- Multiple Linear Regression ---")
print(f"MAE: {mean_absolute_error(y_test, y_pred_multi):.3f}")
print(f"MSE: {mean_squared_error(y_test, y_pred_multi):.3f}")
print(f"R²: {r2_score(y_test, y_pred_multi):.3f}")

# Feature coefficients
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "Coefficient": multi_model.coef_
}).sort_values(by="Coefficient", ascending=False)

print("\nTop 10 Positive Impact Features:")
print(coef_df.head(10))
print("\nTop 10 Negative Impact Features:")
print(coef_df.tail(10))
