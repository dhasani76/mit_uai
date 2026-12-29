# -*- coding: utf-8 -*-
"""
Created on Fri Dec 25 16:40:34 2026

@author: dhasa
"""

import pandas as pd 
import numpy as np 
import random 
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn import metrics 
import missingno as ms
import warnings

warnings.filterwarnings('ignore')
listings = pd.read_csv('listings.csv')

# Split with y -> amenity_Elevator_in_Building
features = listings.columns.drop(['id', 'scrape_id', 'host_id', 'latitude', 'longitude', 'availability_30', 'availability_60', 
                                 'availability_90', 'availability_365', 'host_total_listings_count', 'calculated_host_listings_count',
                                 'amenity_Elevator_in_Building'])
X_train, X_test, y_train, y_test = train_test_split(listings[features], listings['amenity_Elevator_in_Building'], 
                                                    train_size=0.7, random_state=42, stratify=listings['amenity_Elevator_in_Building'])
# Define the grid to search over
param_grid = {'C': np.arange(0.001, 1, 0.05), 'penalty': ['l2', 'l1'], 'solver': ['liblinear']}
# Define parameters for the model
gs = GridSearchCV(LogisticRegression(random_state=42, max_iter=1000), 
                  return_train_score=True,
                  param_grid=param_grid,
                  scoring='roc_auc',
                  cv=5, verbose=0)
# Fit the model
random.seed(42)
gs.fit(X_train, y_train)
m_lr = gs.best_estimator_
print("Best Parameters: ", gs.best_params_)

# Predict  
train_pred = m_lr.predict_proba(X_train)[:, 1]
test_pred = m_lr.predict_proba(X_test)[:, 1]
print("Train AUC: %.3f" % metrics.roc_auc_score(y_train, train_pred))
print("Test AUC: %.3f" % metrics.roc_auc_score(y_test, test_pred))

train_fpr, train_tpr, _ = metrics.roc_curve(y_train, train_pred)
test_fpr, test_tpr, _ = metrics.roc_curve(y_test, test_pred)

# Plot the ROC curve
plt.plot(train_fpr,train_tpr, linestyle='--', label='Train')
plt.plot(test_fpr, test_tpr, marker='.', label='Test')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# Threshold based accuracy 
t = 0.5 
print("Train Accuracy: %.3f" % metrics.accuracy_score(y_train, train_pred > t))
print("Test Accuracy: %.3f" % metrics.accuracy_score(y_test, test_pred > t))

# Confusion Matrix 
tn, fp, fn, tp = metrics.confusion_matrix(y_test, test_pred > t).ravel()
cm = metrics.confusion_matrix(y_test, test_pred > t)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar="False")
plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.show()

# Evaluation 
def classification_evaluation(model, X_train, y_train, X_test, y_test, t = 0.5): 
    train_pred = model.predict_proba(X_train)[:, 1]
    test_pred = model.predict_proba(X_test)[:, 1]
    
    print("Train AUC: %.3f" % metrics.roc_auc_score(y_train, train_pred))
    print("Test AUC: %.3f" % metrics.roc_auc_score(y_test, test_pred))
    print("\nTrain Accuracy: %.3f" % metrics.accuracy_score(y_train, train_pred > t))
    print("Test Accuracy: %.3f" % metrics.accuracy_score(y_test, test_pred > t))
    
    train_fpr, train_tpr, _ = metrics.roc_curve(y_train, train_pred)
    test_fpr, test_tpr, _ = metrics.roc_curve(y_test, test_pred)
    
    plt.plot(train_fpr, train_tpr, linestyle='--', label='Train')
    plt.plot(test_fpr, test_tpr, marker='.', label='Test')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.show()
    
classification_evaluation(m_lr, X_train, y_train, X_test, y_test)