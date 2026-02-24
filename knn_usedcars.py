
#  Import Libraries


import os
import pandas as pd
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


#  Download Dataset


print("Downloading dataset...")
path = kagglehub.dataset_download("lepchenkov/usedcarscatalog")
print("Dataset downloaded at:", path)

files = os.listdir(path)
print("Files inside dataset:", files)

# Load CSV file
csv_file = [f for f in files if f.endswith(".csv")][0]
df = pd.read_csv(os.path.join(path, csv_file))

print("\nFirst 5 rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

#  Preprocessing


# Remove missing values
df = df.dropna()

# Convert boolean target to integer if needed
if df["engine_has_gas"].dtype == "bool":
    df["engine_has_gas"] = df["engine_has_gas"].astype(int)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include='object').columns:
    df[col] = le.fit_transform(df[col])

print("\nData after preprocessing:")
print(df.head())

# Define Features (X) and Target (y)


X = df.drop("engine_has_gas", axis=1)
y = df["engine_has_gas"]

print("\nTarget distribution:")
print(y.value_counts())


#  Scaling

scaler = StandardScaler()
X = scaler.fit_transform(X)

#  Train/Test Split (70% / 30%)
#

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


#  KNN Model

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)


#  Predictions

y_pred = model.predict(X_test)


#  Evaluation

print("\n===== MODEL EVALUATION =====")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))


#  Confusion Matrix

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix - engine_has_gas")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()


print("\nFinished successfully ✅")
