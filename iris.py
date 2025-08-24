import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, confusion_matrix

# naming the columns 
columns = ["sepal_length", "sepal_width", "petal_length", "petal_width", "class"]
data = pd.read_csv("iris.data", header=None, names=columns)

print(data.head())

# Split features for x and y
X = data.iloc[:, :-1]   
y = data.iloc[:, -1]    

# split the train and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------- Decision Tree ----------------
modeld = DecisionTreeClassifier(random_state=42)
modeld.fit(X_train, y_train)

y_pred = modeld.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="macro")
confmat = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision Score: {precision:.4f}")
print("Confusion Matrix:\n", confmat)

# Manual test
sepal_length = float(input("Enter Sepal Length: "))
sepal_width = float(input("Enter Sepal Width: "))
petal_length = float(input("Enter Petal Length: "))
petal_width = float(input("Enter Petal Width: "))

sample = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])

print("Predicted Class :", modeld.predict(sample)[0])



# ---------------- Logistic Regression ----------------
from sklearn.linear_model import LogisticRegression

modellg = LogisticRegression(max_iter=200, solver="lbfgs", multi_class="auto")
modellg.fit(X_train, y_train)

y_prediction = modellg.predict(X_test)

accuracy = accuracy_score(y_test, y_prediction)
precision = precision_score(y_test, y_prediction, average="macro")
confmat = confusion_matrix(y_test, y_prediction)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision Score: {precision:.4f}")
print("Confusion Matrix:\n", confmat)

# Manual test
sepal_length = float(input("Enter Sepal Length: "))
sepal_width = float(input("Enter Sepal Width: "))
petal_length = float(input("Enter Petal Length: "))
petal_width = float(input("Enter Petal Width: "))

sample = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])

print("Predicted Class :", modellg.predict(sample)[0])

# ---------------- KNN ----------------
from sklearn.neighbors import KNeighborsClassifier

modelk = KNeighborsClassifier(n_neighbors=5)
modelk.fit(X_train, y_train)

y_predict = modelk.predict(X_test)

accuracy = accuracy_score(y_test, y_predict)
precision = precision_score(y_test, y_predict, average="macro")
confmat = confusion_matrix(y_test, y_predict)

print(f"Accuracy: {accuracy:.4f}")
print(f"Precision Score: {precision:.4f}")
print("Confusion Matrix:\n", confmat)

# Manual test
sepal_length = float(input("Enter Sepal Length: "))
sepal_width = float(input("Enter Sepal Width: "))
petal_length = float(input("Enter Petal Length: "))
petal_width = float(input("Enter Petal Width: "))

sample = pd.DataFrame(
    [[sepal_length, sepal_width, petal_length, petal_width]],
    columns=["sepal_length", "sepal_width", "petal_length", "petal_width"])

print("Predicted Class :", modelk.predict(sample)[0])