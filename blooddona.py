import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
df = pd.read_csv("transfusion.csv")

# Check column names (VERY IMPORTANT)
print(df.columns)

# Features and target
X = df.drop("whether he/she donated blood in March 2007", axis=1)
y = df["whether he/she donated blood in March 2007"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Blood Donation Forecast Model")
print("-----------------------------")
print(f"Accuracy: {accuracy:.2f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Sample prediction
sample = [[3, 12, 3000, 36]]
prediction = model.predict(sample)

print("\nSample Prediction:")
if prediction[0] == 1:
    print("This person is likely to donate blood again.")
else:
    print("This person is not likely to donate blood again")