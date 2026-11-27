
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# =====================================
# 1. LOAD DATASET
# =====================================

data = pd.read_csv("dataset/weatherAUS.csv")

print("Original Dataset Shape:", data.shape)

# =====================================
# 2. REMOVE COLUMNS WITH EXCESSIVE
#    MISSING VALUES
# =====================================

missing_percentage = (data.isnull().sum() / len(data)) * 100

columns_to_drop = missing_percentage[missing_percentage > 35].index

data = data.drop(columns=columns_to_drop)

# Remove rows where target is missing

data = data.dropna(subset=["RainTomorrow"])

print("Cleaned Dataset Shape:", data.shape)

# =====================================
# 3. SEPARATE FEATURES AND TARGET
# =====================================

X = data.drop("RainTomorrow", axis=1)

y = data["RainTomorrow"].map({
    "No": 0,
    "Yes": 1
})

# =====================================
# 4. SPLIT DATASET
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

# =====================================
# 5. IDENTIFY COLUMN TYPES
# =====================================

numerical_columns = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_columns = [
    column for column in X_train.columns
    if column not in numerical_columns and column != "Date"
]

# =====================================
# 6. NUMERICAL PREPROCESSING
# =====================================

numerical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# =====================================
# 7. CATEGORICAL PREPROCESSING
# =====================================

categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# =====================================
# 8. DATE PREPROCESSING
# =====================================

def extract_month(date_values):
    dates = pd.to_datetime(date_values.iloc[:, 0])
    return dates.dt.month.to_numpy().reshape(-1, 1)

date_pipeline = Pipeline(steps=[
    ("extract_month", FunctionTransformer(extract_month)),
])

# =====================================
# 9. COMBINE ALL PREPROCESSING
# =====================================

preprocessor = ColumnTransformer(transformers=[
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns),
    ("date", date_pipeline, ["Date"])
])

# =====================================
# 10. FIT TRAINING DATA
# =====================================

X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data using the same fitted preprocessor

X_test_processed = preprocessor.transform(X_test)

# =====================================
# 11. DISPLAY FINAL RESULTS
# =====================================

print("\nFinal Training Shape:", X_train_processed.shape)
print("Final Testing Shape:", X_test_processed.shape)

print("\nTarget Training Shape:", y_train.shape)
print("Target Testing Shape:", y_test.shape)

print("\nPreprocessing Completed Successfully!")
