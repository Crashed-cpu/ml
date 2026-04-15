import numpy as np

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

X = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])
y = np.array([
    [0],
    [0],
    [0],
    [1]
])

weights = np.random.rand(2,1)
bias = np.random.rand(1)
lr = 0.1

for epoch in range(10000):
    z = np.dot(X, weights) + bias
    y_pred = sigmoid(z)
    error = y - y_pred
    gradient = y_pred * (1 - y_pred)
    weights += lr * np.dot(X.T, error * gradient)
    bias += lr * np.sum(error * gradient)

print("AND Gate Output:")
for i in X:
    output = sigmoid(np.dot(i, weights) + bias)
    print(i, "->", round(output[0]))
    