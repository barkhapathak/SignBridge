
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv("signbridge_dataset.csv")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nSamples per letter:")
print(df["label"].value_counts())

# 2. Separate features and labels
X = df.drop("label", axis=1)
y = df["label"]

# 3. Split training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 4. Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    class_weight="balanced"
)

# 5. Train model
print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

# 6. Test model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 7. Save trained model
joblib.dump(model, "signbridge_model.pkl")

print("\nModel saved successfully as signbridge_model.pkl")
