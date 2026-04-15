import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load Dataset
data = pd.read_csv("iris.csv")
print("First 5 Rows of Dataset:")
print(data.head())

# Step 3: Split Features and Target
X = data.iloc[:, :-1]   # all columns except last
y = data.iloc[:, -1]    # last column (species)

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 5: Apply KNN Algorithm
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X_train, y_train)

# Step 6: Prediction
y_pred = knn.predict(X_test)

# Step 7: Print Correct and Wrong Predictions
print("\nPrediction Results:\n")
for i in range(len(y_test)):
    if y_test.iloc[i] == y_pred[i]:
        result = "Correct"
    else:
        result = "Wrong"
    print(f"Actual: {y_test.iloc[i]} | Predicted: {y_pred[i]} | Result: {result}")

# Step 8: Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)
