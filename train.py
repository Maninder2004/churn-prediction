import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import pickle

df = pd.read_csv("churn.csv")

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
df = df[['tenure', 'MonthlyCharges', 'Churn']]

X = df[['tenure', 'MonthlyCharges']]
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y)

model = RandomForestClassifier(class_weight="balanced")
model.fit(X_train, y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print("Accuracy:", accuracy)

# ✅ Save dictionary (model + accuracy)
data_to_save = {
    "model": model,
    "accuracy": accuracy
}

pickle.dump(data_to_save, open("model.pkl", "wb"))

print("✅ New model.pkl created")