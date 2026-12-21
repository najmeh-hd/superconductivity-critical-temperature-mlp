
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score


# 1. Load dataset
data = pd.read_csv("train.csv")


# 2. Explore and clean dataset
print("\n--- Dataset Information ---")

print("Original dataset shape:", data.shape)
print("Missing values:", data.isnull().sum().sum())
print("Duplicate rows:", data.duplicated().sum())

original_rows = len(data)

data = data.drop_duplicates().reset_index(drop=True)

print("Removed duplicate rows:", original_rows - len(data))
print("Dataset shape after cleaning:", data.shape)

print("\nDataset information:")
data.info()

print("\nStatistical description:")
print(data.describe())


# 3. Separate features and target
X = data.drop("critical_temp", axis=1)
y = data["critical_temp"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# 4. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# 5. Standardize features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 6. Compare different MLP configurations
configurations = [
    {"name": "32 neurons", "layers": (32,), "lr": 0.001},
    {"name": "64 neurons", "layers": (64,), "lr": 0.001},
    {"name": "128 neurons", "layers": (128,), "lr": 0.001},
    {"name": "Two hidden layers", "layers": (64, 32), "lr": 0.001},
    {"name": "Learning rate 0.01", "layers": (128,), "lr": 0.01},
    {"name": "Learning rate 0.0005", "layers": (128,), "lr": 0.0005}
]

comparison_results = []

print("\n--- Model Comparison ---")

for config in configurations:

    model = MLPRegressor(
        hidden_layer_sizes=config["layers"],
        activation="relu",
        solver="adam",
        learning_rate_init=config["lr"],
        max_iter=1000,
        random_state=42
    )

    model.fit(X_train_scaled, y_train)

    predictions = model.predict(X_test_scaled)

    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    comparison_results.append({
        "Configuration": config["name"],
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "Iterations": model.n_iter_
    })

    print(
        config["name"],
        "| MSE:", round(mse, 3),
        "| RMSE:", round(rmse, 3),
        "| R2:", round(r2, 4),
        "| Iterations:", model.n_iter_
    )


# Display comparison table
results_df = pd.DataFrame(comparison_results)

print("\nComparison Table:")
print(results_df.to_string(index=False))


# 7. Train the best MLP model
print("\n--- Final Model ---")

final_model = MLPRegressor(
    hidden_layer_sizes=(64, 32),
    activation="relu",
    solver="adam",
    learning_rate_init=0.001,
    max_iter=3000,
    random_state=42
)

final_model.fit(X_train_scaled, y_train)

print("Actual iterations:", final_model.n_iter_)


# 8. Make predictions
y_pred = final_model.predict(X_test_scaled)

print("\nFirst 5 predictions:", y_pred[:5])
print("First 5 actual values:", y_test.iloc[:5].values)


# 9. Evaluate final model
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

print("\n--- Final Evaluation ---")
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)


# 10. Actual vs Predicted Plot
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.5)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--"
)

plt.xlabel("Actual Critical Temperature (K)")
plt.ylabel("Predicted Critical Temperature (K)")
plt.title("Actual vs Predicted Critical Temperature")

plt.grid(True)
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=300)
plt.show()


# 11. Residual Plot
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))

plt.scatter(y_pred, residuals, alpha=0.5)
plt.axhline(y=0, color="red", linestyle="--")

plt.xlabel("Predicted Critical Temperature (K)")
plt.ylabel("Residuals (K)")
plt.title("Residual Plot")

plt.grid(True)
plt.tight_layout()
plt.savefig("residual_plot.png", dpi=300)
plt.show()


# 12. Save model comparison results
results_df.to_csv("model_comparison.csv", index=False)

print("\nAll tasks completed successfully.")
