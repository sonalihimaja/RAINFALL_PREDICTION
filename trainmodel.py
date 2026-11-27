
import pandas as pd
import numpy as np
import pickle

print("Loading dataset...")

data = pd.read_csv("dataset/weatherAUS.csv")

# Select only the features needed
data = data[
    ["Location", "MinTemp", "MaxTemp",
     "Humidity3pm", "RainToday", "RainTomorrow"]
].copy()

# Convert humidity into simple categories
data["HumidityLevel"] = pd.cut(
    data["Humidity3pm"],
    bins=[-np.inf, 40, 70, np.inf],
    labels=["Low", "Normal", "High"]
).astype("object")

data = data.drop(columns=["Humidity3pm"])
data = data.dropna(subset=["RainTomorrow"])

# Separate features and target
X = data.drop("RainTomorrow", axis=1)
y = data["RainTomorrow"].map({"No": 0, "Yes": 1}).to_numpy(
    dtype=np.float32
)

# Stratified 80:20 split
rng = np.random.default_rng(42)
train_indices = []
test_indices = []

for cls in [0, 1]:
    indices = np.where(y == cls)[0]
    rng.shuffle(indices)
    split = int(len(indices) * 0.8)

    train_indices.extend(indices[:split])
    test_indices.extend(indices[split:])

train_indices = np.array(train_indices)
test_indices = np.array(test_indices)

rng.shuffle(train_indices)
rng.shuffle(test_indices)

X_train = X.iloc[train_indices].copy()
X_test = X.iloc[test_indices].copy()
y_train = y[train_indices]
y_test = y[test_indices]

# Identify columns
numerical_columns = ["MinTemp", "MaxTemp"]
categorical_columns = ["Location", "HumidityLevel", "RainToday"]

# Fill numerical missing values
medians = {}

for col in numerical_columns:
    value = X_train[col].median()
    medians[col] = float(value)

    X_train[col] = X_train[col].fillna(value)
    X_test[col] = X_test[col].fillna(value)

# Fill categorical missing values
modes = {}

for col in categorical_columns:
    mode = X_train[col].mode()
    value = mode.iloc[0] if not mode.empty else "Unknown"
    modes[col] = str(value)

    X_train[col] = X_train[col].fillna(value).astype(str)
    X_test[col] = X_test[col].fillna(value).astype(str)

# One-hot encoding
X_train_encoded = pd.get_dummies(
    X_train, columns=categorical_columns, dtype=np.float32
)

X_test_encoded = pd.get_dummies(
    X_test, columns=categorical_columns, dtype=np.float32
)

X_test_encoded = X_test_encoded.reindex(
    columns=X_train_encoded.columns, fill_value=0
)

encoded_columns = X_train_encoded.columns.tolist()

# Convert to NumPy
train_array = X_train_encoded.to_numpy(dtype=np.float32)
test_array = X_test_encoded.to_numpy(dtype=np.float32)

# Standardization
means = train_array.mean(axis=0)
stds = train_array.std(axis=0)
stds[stds < 0.000001] = 1

train_array = (train_array - means) / stds
test_array = (test_array - means) / stds

# Train Logistic Regression
print("\nTraining model...")

weights = np.zeros(train_array.shape[1], dtype=np.float32)
bias = 0.0

class_counts = np.bincount(y_train.astype(int), minlength=2)
class_weights = len(y_train) / (2 * np.maximum(class_counts, 1))

sample_weights = class_weights[y_train.astype(int)].astype(np.float32)
sample_weights /= sample_weights.mean()

epochs = 12
batch_size = 4096
learning_rate = 0.05

for epoch in range(epochs):
    permutation = rng.permutation(len(y_train))

    for start in range(0, len(permutation), batch_size):
        indices = permutation[start:start + batch_size]

        batch_x = train_array[indices]
        batch_y = y_train[indices]
        batch_weights = sample_weights[indices]

        logits = np.clip(batch_x @ weights + bias, -30, 30)
        predictions = 1 / (1 + np.exp(-logits))

        errors = (predictions - batch_y) * batch_weights

        dw = (batch_x.T @ errors) / len(indices) + 0.001 * weights
        db = np.mean(errors)

        weights -= learning_rate * dw
        bias -= learning_rate * db

    print(f"Epoch {epoch + 1}/{epochs} completed")

# Evaluate
logits = np.clip(test_array @ weights + bias, -30, 30)
probabilities = 1 / (1 + np.exp(-logits))
predictions = (probabilities >= 0.5).astype(int)

accuracy = np.mean(predictions == y_test) * 100
print(f"\nModel accuracy: {accuracy:.2f}%")

# Save model
model = {
    "weights": weights,
    "bias": bias,
    "feature_columns": X.columns.tolist(),
    "encoded_columns": encoded_columns,
    "numerical_columns": numerical_columns,
    "categorical_columns": categorical_columns,
    "medians": medians,
    "modes": modes,
    "means": means,
    "stds": stds
}

with open("rainfall_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nNew dark-theme project model saved successfully!")
