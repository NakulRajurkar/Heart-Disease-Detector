import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

# Load dataset
data = pd.read_csv("heart.csv")

# Split features and target
X = data.drop("target", axis=1)
y = data["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model training
model = MLPClassifier(hidden_layer_sizes=(10,), max_iter=2000)
model.fit(X_train, y_train)

print("\n❤️ HEART DISEASE PREDICTOR (TERMINAL VERSION)")
print("--------------------------------------------")

# USER INPUT
age = int(input("Age: "))
chol = int(input("Cholesterol: "))
bp = int(input("Blood Pressure: "))
heart_rate = int(input("Max Heart Rate: "))

# fixed values
sex = 1
cp = 1
fbs = 0
restecg = 1
exang = 0
oldpeak = 1.0
slope = 1
ca = 0
thal = 2

# input format
feature_names = X.columns

user_data = pd.DataFrame([[age, sex, cp, bp, chol, fbs, restecg,
                           heart_rate, exang, oldpeak, slope, ca, thal]],
                         columns=feature_names)

# scale input
user_data = scaler.transform(user_data)

# prediction
result = model.predict(user_data)[0]

print("\n======================")

if result == 1:
    print("❤️ RESULT: PERSON HAS HEART DISEASE")
else:
    print("✅ RESULT: PERSON IS HEALTHY")

print("======================")

# 🔥 PREDICTIONS ON TEST DATA
y_pred = model.predict(X_test)

# 🔥 ACCURACY (NOW y_test EXISTS)
accuracy = accuracy_score(y_test, y_pred)

print("\n======================")
print("📊 MODEL PERFORMANCE")
print("======================")
print("Accuracy:", round(accuracy * 100, 2), "%")