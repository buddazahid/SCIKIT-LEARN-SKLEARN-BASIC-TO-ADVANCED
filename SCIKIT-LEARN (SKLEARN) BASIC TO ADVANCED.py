# ========================================================
#         SCIKIT-LEARN (SKLEARN) BASIC TO ADVANCED
# ========================================================

# Scikit-learn is a Machine Learning library
# used for:
# - Classification
# - Regression
# - Clustering
# - Model Evaluation
# - Data Preprocessing

# Install:
# pip install scikit-learn pandas matplotlib

# ========================================================
#                   IMPORT LIBRARIES
# ========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ========================================================
#               CREATE SAMPLE DATASET
# ========================================================

data = {

    "Hours": [1,2,3,4,5,6,7,8,9,10],

    "Marks": [10,20,30,40,50,60,70,80,90,100]
}

df = pd.DataFrame(data)

print(df)

# ========================================================
#               INPUT AND OUTPUT
# ========================================================

X = df[["Hours"]]

y = df["Marks"]

# ========================================================
#               TRAIN TEST SPLIT
# ========================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,
    test_size=0.2,
    random_state=42
)

# ========================================================
#               LINEAR REGRESSION
# ========================================================

# Used for prediction

model = LinearRegression()

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("\nLinear Regression Prediction:")
print(prediction)

# ========================================================
#               MODEL EVALUATION
# ========================================================

mse = mean_squared_error(y_test, prediction)

print("\nMean Squared Error:")
print(mse)

# ========================================================
#               VISUALIZATION
# ========================================================

plt.scatter(X, y)

plt.plot(X_test, prediction)

plt.title("Linear Regression")

plt.xlabel("Hours")

plt.ylabel("Marks")

plt.show()

# ========================================================
#               LOGISTIC REGRESSION
# ========================================================

# Classification Example

X2 = np.array([[1],[2],[3],[4],[5],[6]])

y2 = np.array([0,0,0,1,1,1])

log_model = LogisticRegression()

log_model.fit(X2, y2)

pred = log_model.predict([[5]])

print("\nLogistic Regression Prediction:")
print(pred)

# ========================================================
#               DECISION TREE
# ========================================================

tree = DecisionTreeClassifier()

tree.fit(X2, y2)

tree_pred = tree.predict([[2]])

print("\nDecision Tree Prediction:")
print(tree_pred)

# ========================================================
#               K-NEAREST NEIGHBORS
# ========================================================

knn = KNeighborsClassifier(n_neighbors=3)

knn.fit(X2, y2)

knn_pred = knn.predict([[6]])

print("\nKNN Prediction:")
print(knn_pred)

# ========================================================
#               ACCURACY SCORE
# ========================================================

y_true = [0,1,1,0]

y_pred = [0,1,0,0]

accuracy = accuracy_score(y_true, y_pred)

print("\nAccuracy Score:")
print(accuracy)

# ========================================================
#               CONFUSION MATRIX
# ========================================================

cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:")
print(cm)

# ========================================================
#           CLASSIFICATION REPORT
# ========================================================

report = classification_report(y_true, y_pred)

print("\nClassification Report:")
print(report)

# ========================================================
#               STANDARD SCALER
# ========================================================

# Feature Scaling

scaler = StandardScaler()

scaled_data = scaler.fit_transform(X)

print("\nScaled Data:")
print(scaled_data)

# ========================================================
#                   K-MEANS CLUSTERING
# ========================================================

cluster_data = np.array([

    [1,2],
    [2,3],
    [3,4],
    [10,10],
    [11,11],
    [12,12]
])

kmeans = KMeans(n_clusters=2)

kmeans.fit(cluster_data)

print("\nCluster Labels:")
print(kmeans.labels_)

# ========================================================
#               SAVE MODEL (OPTIONAL)
# ========================================================

import joblib

joblib.dump(model, "linear_model.pkl")

print("\nModel Saved Successfully")

# ========================================================
#               LOAD SAVED MODEL
# ========================================================

loaded_model = joblib.load("linear_model.pkl")

result = loaded_model.predict([[12]])

print("\nLoaded Model Prediction:")
print(result)

# ========================================================
#                   PROGRAM END
# ========================================================

# Important Scikit-learn Concepts:
#
# 1. train_test_split()
# 2. fit()
# 3. predict()
# 4. accuracy_score()
# 5. preprocessing
# 6. regression
# 7. classification
# 8. clustering
#
# Popular Algorithms:
# - Linear Regression
# - Logistic Regression
# - Decision Tree
# - Random Forest
# - KNN
# - SVM
# - KMeans

# ========================================================