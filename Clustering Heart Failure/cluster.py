# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 00:44:08 2026

@author: dhasa
"""

import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.preprocessing import MinMaxScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split 
from sklearn.metrics import pairwise_distances, accuracy_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

data = pd.read_csv('heart_failure.csv')
#print(data.head(5))

# Process Data and standarize numerical values 
feature_names = data.columns 
cat_feature_indices = [1, 3, 5, 9, 10, 10, 12]
num_feature_indices = [0, 2, 4, 6, 7, 8, 11]

data_num = data.iloc[:, num_feature_indices]
scaler = MinMaxScaler()
data_num_stand_mat = scaler.fit_transform(data_num)
data_num = pd.DataFrame(data_num_stand_mat, columns=data_num.columns)
data_bin = data.iloc[:, cat_feature_indices] # Keep binary fetures as they are 
data_processed = pd.concat([data_num, data_bin], axis=1) # Append data

# Hierarchical Clustering 
print("Creating distance matrix ...")
dataDist = pairwise_distances(data_processed, metric="euclidean") # Create distance matrix
dataHierarchyClust = linkage(dataDist, method="ward") # perform hirearchical clustering

# Plot the dendrogram 
plt.figure(figsize=(10, 7))
dendrogram(dataHierarchyClust)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Data Points")
plt.ylabel("Distance")
plt.show()

# Cut the dendrogram into 4 clusters 
hierGroups = fcluster(dataHierarchyClust, t=4, criterion="maxclust")
print(pd.Series(hierGroups).value_counts())
print(data.groupby(hierGroups)['age'].mean())
print(data.groupby(hierGroups)['high_blood_pressure'].mean())

# K-means Clustering 
cluster_range = range(2, 10)
wcss = []
for k in cluster_range: 
    kmeans = KMeans(n_clusters=k, random_state=88)
    kmeans.fit(data_processed)
    wcss.append(kmeans.inertia_)
# Plot Elbow Method for finding Optimal k 
plt.figure(figsize=(8, 5))
plt.plot(cluster_range, wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS (Within-Cluster Sum of Squares)")
plt.title("ELbow Method for Optimal k")
plt.show()

np.random.seed(88)
# Run the k-means algorithm for k=4 clusters 
dataKMeans = KMeans(n_clusters=4, random_state=88).fit(data_processed)
kmeansGroups = dataKMeans.labels_
# print(pd.Series(kmeansGroups).value_counts()) # number of points in each cluster 
# Break data into clusters 
KmeansClusters = [data[kmeansGroups == i] for i in range(4)]
print(data.groupby(kmeansGroups)['age'].mean())
print(data.groupby(kmeansGroups)['high_blood_pressure'].mean())

# Interpretable Clustering 
# Train a decision tree (CART)
tree = DecisionTreeClassifier(max_depth=3, random_state=42)
tree.fit(data, kmeansGroups)
# Visualize the Decision Tree
plt.figure(figsize=(15, 10))
plot_tree(tree, filled=True, feature_names=data.columns.tolist(), class_names=[str(i) for i in range(5)])
plt.show()

# Check accuracy of the tree
predicted_clusters = tree.predict(data)
accuracy = accuracy_score(kmeansGroups, predicted_clusters)
print(f"The accuracy of CART model: {accuracy}")

# CLUSTERING 'NEW' DATA
### Split the data into training and testing sets
data_train, data_test = train_test_split(data_processed, test_size=0.3, random_state=88)
### Run the k-means algorithm on the training set
dataKMeans_train = KMeans(n_clusters=4, random_state=88).fit(data_train.iloc[:, 1:])
## Assign clusters 
newClusterAssignment = dataKMeans_train.predict(data_test.iloc[:, 1:])
print(pd.Series(newClusterAssignment).value_counts())


