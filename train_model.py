
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# STEP 1: Load dataset
df = pd.read_csv("ml_student_scores_v1.csv")

print("Dataset loaded successfully!")
print(df.head())

# STEP 2: Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: Create Pass/Fail target
df = df.dropna(subset=["final_score"])
df["pass_fail"] = (df["final_score"] >= 40).astype(int)

# STEP 4: Select features
features = [
    "study_hours_per_week",
    "attendance_pct",
    "practice_tests_taken"
]

X = df[features]
y = df["pass_fail"]

# STEP 5: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# STEP 6: Create pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", LogisticRegression(max_iter=1000))
])

# STEP 7: Train model
model.fit(X_train, y_train)

print("\nModel trained successfully!")

# STEP 8: Make predictions
predictions = model.predict(X_test)

# STEP 9: Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))

# STEP 10: Save model
joblib.dump(model, "student_pass_model.pkl")

print("\nModel saved successfully!")
