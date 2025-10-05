import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix

# ===============================
# 1. Load Dataset
# ===============================
df = pd.read_csv("data/diabetes.csv")
print("✅ Dataset Loaded Successfully")
print(df.head())

# ===============================
# 2. EDA - Exploratory Data Analysis
# ===============================

# Distribution of Outcome
sns.countplot(x="Outcome", data=df, palette="Set2")
plt.title("Distribution of Diabetes Outcome (0=No, 1=Yes)")
plt.savefig("eda_outcome_distribution.png")
plt.close()

# Glucose vs Insulin Scatterplot
sns.scatterplot(x="Glucose", y="Insulin", hue="Outcome", data=df, palette="coolwarm")
plt.title("Glucose vs Insulin")
plt.savefig("eda_glucose_vs_insulin.png")
plt.close()

# Heatmap of Correlations
plt.figure(figsize=(10, 8))
sns.heatmap(df.corr(), annot=True, cmap="Blues", fmt=".2f")
plt.title("Feature Correlation Heatmap")
plt.savefig("eda_correlation_heatmap.png")
plt.close()

print("📊 EDA charts saved: eda_outcome_distribution.png, eda_glucose_vs_insulin.png, eda_correlation_heatmap.png")

# ===============================
# 3. Train-Test Split
# ===============================
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===============================
# 4. Pipeline (Scaler + Model)
# ===============================
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000))
])

# ===============================
# 5. Train Model
# ===============================
pipeline.fit(X_train, y_train)

# ===============================
# 6. Evaluate Model
# ===============================
y_pred = pipeline.predict(X_test)
print("📈 Classification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix Plot
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens",
            xticklabels=["Not Diabetic", "Diabetic"],
            yticklabels=["Not Diabetic", "Diabetic"])
plt.title("Confusion Matrix")
plt.savefig("eda_confusion_matrix.png")
plt.close()

print("📊 Confusion matrix saved as eda_confusion_matrix.png")

# ===============================
# 7. Save Model as Pickle
# ===============================
with open("diabetes-pipeline.pkl", "wb") as f:
    pickle.dump(pipeline, f)

print("✅ Model trained and saved as diabetes-pipeline.pkl")

