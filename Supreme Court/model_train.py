# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 00:44:08 2026

@author: dhasa
"""

import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
from tree_visualization import plot_treeLabel
import warnings 

# Encode labels for categorical variables  
stevens = pd.read_csv('stevens.csv')
warnings.filterwarnings('ignore')
np.random.seed(0)


cols = ['Circuit', 'Issue', 'Petitioner', 'Respondent', 'LowerCourt', 'Unconst', 'Reverse']
mappings = {}
le= LabelEncoder()

for col in cols: 
    stevens[col] = le.fit_transform(stevens[col])
    mappings[col] = dict(zip(le.classes_, le.transform(le.classes_)))

# Data Processing / Model Training 
def plot_cm_as_image(cm): 
    """Plots the confusion matrix"""
    conf_matrix=pd.DataFrame(data=cm, columns=['Predicted:0', 'Predicted:1'], index=['Actual:0', 'Actual:1'])
    plt.figure(figsize=(8,5))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='YlGnBu')

# Split the data 
X = stevens[['Circuit', 'Issue', 'Petitioner', 'Respondent', 'LowerCourt', 'Unconst']]
y = stevens['Reverse']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=3000)

print(f'Training Dataset: {len(X_train)} rows.')
print(f'Testing Dataset: {len(X_test)} rows.')

# CART - Classification and Regression Tree 
# Build the CART Model 
stevens_tree = DecisionTreeClassifier(min_samples_leaf=25)
stevens_tree.fit(X_train, y_train)
#Predict on the test set and construct the confusion matrix 
predict_cart = stevens_tree.predict(X_test)
cm = confusion_matrix(y_test, predict_cart)
plot_cm_as_image(cm)

# Calculate accuracy and recall 
accuracy = (cm[0,0] + cm[1,1]) / sum(sum(cm))
recall = cm[1,1] / (cm[1,0] + cm[1,1])
print(f"Accuracy: {accuracy}\nRecall: {recall}")

plt.figure(figsize=(26,12), dpi=150)
plot_treeLabel(
    stevens_tree,
    mappings=mappings,
    filled=True, 
    rounded=True,
    feature_names=X.columns, 
    class_names=["affirm", "reverse"],
    fontsize=8
    )
plt.title("min_samples_leaf=25")
plt.savefig('stevens_tree.pdf')
plt.show()
