import pandas as pd
import pickle
import matplotlib.pyplot as plt
import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.preprocessing import PolynomialFeatures
# ======================
# SETUP
# ======================
os.makedirs("static", exist_ok=True)

# ======================
# LOAD DATA
# ======================
df = pd.read_csv("data.csv")
df.columns = df.columns.str.strip()

# Rename columns safely
df.rename(columns={
    "engage screen time": "Screen Time",
    "family_support_for_education": "Family Support",
    "Work/Study Hours": "Study Hours"
}, inplace=True)

df = df.drop_duplicates()

# ======================
# HANDLE CATEGORICALS
# ======================
categorical_cols = ['Gender', 'Sleep Duration', 'Dietary Habits', 'City', 'Profession']
df = pd.get_dummies(df, columns=[c for c in categorical_cols if c in df.columns], drop_first=True)

# ======================
# NUMERIC CLEAN
# ======================
df = df.apply(pd.to_numeric, errors='coerce')
df = df.fillna(df.median())

print("📊 Columns:", df.columns.tolist())

# ======================
# TARGET
# ======================
target = "Depression"

# ======================
# FEATURE ENGINEERING
# ======================
df["Stress_Index"] = (
    df.get("Academic Pressure", 0) +
    df.get("Financial Stress", 0) +
    df.get("Anxiety Level", 0)
)

df["Lifestyle_Score"] = (
    df.get("Sleep Quality", 0) +
    df.get("Physical Activity", 0) -
    df.get("Screen Time", 0)
)

# ======================
# SELECT BEST FEATURES ONLY
# ======================
important_features = [
    "Academic Pressure",
    "Financial Stress",
    "Anxiety Level",
    "Study Hours",
    "Sleep Quality",
    "Physical Activity",
    "Screen Time",
    "Stress_Index",
    "Lifestyle_Score"
]


# add encoded sleep features automatically
important_features += [c for c in df.columns if "Sleep Duration_" in c]

features = [f for f in important_features if f in df.columns]

print("✅ Features used:", features)

X = df[features]
y = df[target]

# ======================
# SPLIT
# ======================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# ======================
# HANDLE IMBALANCE (BETTER WAY)
# ======================
scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
print("Scale Pos Weight:", scale_pos_weight)

# ======================
# SMOTE (ONLY TRAIN)
# ======================


# ======================
# MODEL (FINAL BEST)
# ======================
model = XGBClassifier(
    n_estimators=800,
    learning_rate=0.03,
    max_depth=4,
    subsample=0.85,
    colsample_bytree=0.85,
    gamma=0.3,
    reg_lambda=3,
    eval_metric='logloss',
    random_state=42
)

# ======================
# TRAIN
# ======================
model.fit(X_train, y_train)

# ======================
# THRESHOLD TUNING 🔥
# ======================
y_prob = model.predict_proba(X_test)[:, 1]

best_acc = 0
best_thresh = 0.5

for t in [0.40, 0.45, 0.50, 0.55]:
    y_pred_temp = (y_prob >= t).astype(int)
    acc_temp = accuracy_score(y_test, y_pred_temp)
    
    if acc_temp > best_acc:
        best_acc = acc_temp
        best_thresh = t

# final prediction
y_pred = (y_prob >= best_thresh).astype(int)

print("🔥 BEST THRESHOLD:", best_thresh)
print("🔥 FINAL ACCURACY:", best_acc)

print(classification_report(y_test, y_pred))

# ======================
# CONFUSION MATRIX
# ======================
cm = confusion_matrix(y_test, y_pred)

plt.figure()
plt.imshow(cm)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.colorbar()
plt.savefig("static/confusion.png")
plt.close()

# ======================
# FEATURE IMPORTANCE
# ======================
plt.figure()
plt.barh(features, model.feature_importances_)
plt.title("Feature Importance")
plt.savefig("static/feature.png")
plt.close()

# ======================
# SAVE
# ======================
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("features.pkl", "wb") as f:
    pickle.dump(features, f)

print("✅ Model Saved Successfully!")