import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("Salary_data.csv")
print(data.head())

X = data['YearsExperience'].values
y = data['Salary'].values

X_mat = np.c_[np.ones(len(X)), X]

def lwr(x_query, X, y, tau):
    m = len(X)
    W = np.eye(m)

    for i in range(m):
        diff = x_query - X[i,1]   # use feature column
        W[i,i] = np.exp(-(diff ** 2) / (2 * tau ** 2))

    theta = np.linalg.pinv(X.T @ W @ X) @ (X.T @ W @ y)
    return np.array([1, x_query]) @ theta

tau = 0.5

x_test = np.linspace(min(X), max(X), 100)
y_pred = []

for x in x_test:
    y_pred.append(lwr(x, X_mat, y, tau))

plt.scatter(X, y, color='red', label='Actual Data')
plt.plot(x_test, y_pred, color='blue', label='LWR Curve')
plt.title("Locally Weighted Regression (Salary Dataset)")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.legend()
plt.show()
