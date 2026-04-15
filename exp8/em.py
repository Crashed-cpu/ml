import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score

data = pd.read_csv("Mall_Customers.csv")
print(data.head())

X = data[['Age', 'Annual Income (k$)','Spending Score (1-100)']]
print(X.isnull().sum())

X = X.fillna(X.mean())

kmeans = KMeans(n_clusters=3, random_state=123)
kmeans_labels = kmeans.fit_predict(X)

gmm = GaussianMixture(n_components=3, random_state=123)
gmm_labels = gmm.fit_predict(X)

kmeans_score = silhouette_score(X, kmeans_labels)
gmm_score = silhouette_score(X, gmm_labels)

print("K-Means Score:", kmeans_score)
print("GMM Score:", gmm_score)




# plt.scatter(X.iloc[:,0], X.iloc[:,1], c=kmeans_labels)
# plt.title("K-Means Clustering")
# plt.xlabel("Age")
# plt.ylabel("Income")
# #plt.show()

# plt.scatter(X.iloc[:,0], X.iloc[:,1], c=gmm_labels)
# plt.title("EM Clustering")
# plt.xlabel("Age")
# plt.ylabel("Income")
# #plt.show()


fig, (ax1, ax2) = plt.subplots(2,1, figsize=( 5, 12))

ax1.scatter(X.iloc[:,0], X.iloc[:,1], c=kmeans_labels, cmap='viridis')
ax1.set_title("K-Means Clustering")
ax1.set_xlabel("Age")
ax1.set_ylabel("Income")

ax2.scatter(X.iloc[:,0], X.iloc[:,1], c=gmm_labels, cmap='viridis')
ax2.set_title("EM Clustering")
ax2.set_xlabel("Age")
ax2.set_ylabel("Income")
plt.tight_layout()
plt.show()
