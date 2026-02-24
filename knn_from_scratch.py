import os
import numpy as np
import pandas as pd
import kagglehub
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


#  Download Dataset

path = kagglehub.dataset_download("lepchenkov/usedcarscatalog")
file = [f for f in os.listdir(path) if f.endswith(".csv")][0]
df = pd.read_csv(os.path.join(path, file))

print("Dataset loaded successfully")

#  Reduce Size (for speed)

df = df.sample(1500, random_state=42)
df = df.dropna()

#  Preprocessing

df["engine_has_gas"] = df["engine_has_gas"].astype(int)

le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col].astype(str))

X = df.drop("engine_has_gas", axis=1)
y = df["engine_has_gas"].values

# Convert to numeric
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(0)

#  Automatic Normalization

scaler = StandardScaler()
X = scaler.fit_transform(X)

print("Automatic normalization done ✅")

#  Train/Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

#  Distance Functions

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b) ** 2))


def manhattan_distance(a, b):
    return np.sum(np.abs(a - b))


#  KNN From Scratch (with distance choice)

def knn_predict(X_train, y_train, X_test, k=3, distance_type="euclidean"):
    predictions = []

    for test_point in X_test:
        distances = []

        for i in range(len(X_train)):

            if distance_type == "euclidean":
                dist = euclidean_distance(test_point, X_train[i])
            elif distance_type == "manhattan":
                dist = manhattan_distance(test_point, X_train[i])
            else:
                raise ValueError("Invalid distance type")

            distances.append((dist, y_train[i]))

        distances.sort(key=lambda x: x[0])
        neighbors = distances[:k]

        labels = [label for _, label in neighbors]
        prediction = max(set(labels), key=labels.count)

        predictions.append(prediction)

    return np.array(predictions)


#  Ask User for Distance Type

print("\nChoose distance type:")
print("1 - Euclidean")
print("2 - Manhattan")

choice = input("Enter 1 or 2: ")

if choice == "1":
    distance_type = "euclidean"
elif choice == "2":
    distance_type = "manhattan"
else:
    print("Invalid choice. Defaulting to Euclidean.")
    distance_type = "euclidean"

print(f"\nTraining using {distance_type} distance...\n")

y_pred = knn_predict(X_train, y_train, X_test, k=3, distance_type=distance_type)

#  Automatic Evaluation

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("===== AUTOMATIC RESULTS =====")
print("Accuracy :", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall   :", round(recall, 4))
print("F1-score :", round(f1, 4))

#  Confusion Matrix (Automatic)

cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title(f"Confusion Matrix - {distance_type.capitalize()} Distance")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nFinished successfully ✅")