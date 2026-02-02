
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score

# Load data
data = pd.read_csv("data.csv")

# EDA
print("Dataset Shape:", data.shape)
print(data.head())

sns.countplot(x="TravelInsurance", data=data)
plt.title("Target Variable Distribution")
plt.show()

# Features and target
X = data.drop("TravelInsurance", axis=1)
y = data["TravelInsurance"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Logistic Regression
lr = LogisticRegression()
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)

print("\nLogistic Regression Performance")
print(classification_report(y_test, lr_preds))
print("ROC-AUC:", roc_auc_score(y_test, lr.predict_proba(X_test_scaled)[:,1]))

# Random Forest
rf = RandomForestClassifier(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

print("\nRandom Forest Performance")
print(classification_report(y_test, rf_preds))
print("ROC-AUC:", roc_auc_score(y_test, rf.predict_proba(X_test)[:,1]))

# Feature Importance
importances = pd.Series(rf.feature_importances_, index=X.columns)
importances.sort_values().plot(kind="barh", title="Feature Importance")
plt.show()

# Sample Prediction
sample = pd.DataFrame({
    "Age": [35],
    "AnnualIncome": [80000],
    "FamilyMembers": [3],
    "ChronicDiseases": [0],
    "FrequentFlyer": [1],
    "EverTravelledAbroad": [1]
})

prediction = rf.predict(sample)[0]
print("\nSample Prediction (1=Will Buy, 0=Will Not Buy):", prediction)
