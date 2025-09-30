import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# Replace with real dataset if you have one
data = pd.DataFrame({
    "electricity": [100, 200, 300, 400, 500],
    "car": [50, 100, 150, 200, 250],
    "flights": [100, 200, 300, 400, 500],
    "waste": [20, 40, 60, 80, 100],
    "emissions": [85, 170, 255, 340, 425]  # target variable
})

# Features (inputs) and target (output)
X = data[["electricity", "car", "flights", "waste"]]
y = data["emissions"]

# -------------------------------
# 2. Split data into train & test
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3. Train Model
# -------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------------
# 4. Evaluate Model
# -------------------------------
score = model.score(X_test, y_test)
print(f"Model Accuracy: {score:.2f}")

# -------------------------------
# 5. Save Model
# -------------------------------
joblib.dump(model, "emission_model.pkl")
print("✅ Model saved as emission_model.pkl")
