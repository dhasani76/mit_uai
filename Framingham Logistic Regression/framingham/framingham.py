# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 20:16:31 2026

@author: dhasa
"""

import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.metrics import confusion_matrix, roc_curve, auc, roc_auc_score
from sklearn.model_selection import train_test_split
import statsmodels.api as sm 

# Load data and get basic info 
framingham = pd.read_csv('framingham.csv')
print(framingham.head())
#framingham['TenYearCHD'].hist()

# Use histograms to check distribution 
# fig = plt.figure(figsize=(15, 20))
# ax = fig.gca()
# framingham.hist(ax=ax)
# confusion_matrix(framingham['TenYearCHD'], framingham['prevalentHyp'])

# Data Processing 
train, test = train_test_split(framingham, test_size=0.35, random_state=88)
framinghamLog = sm.formula.glm('TenYearCHD ~ male + age + education + currentSmoker + cigsPerDay + BPMeds + prevalentStroke + prevalentHyp + diabetes + totChol + sysBP + diaBP + BMI + heartRate + glucose', 
                               family=sm.families.Binomial(),
                               data=train).fit()
print(framinghamLog.summary())

# Test 
predictTestProbs = framinghamLog.predict(test)
predictTest = [0 if i < 0.5 else 1 for i in predictTestProbs]
confusion_matrix(test['TenYearCHD'].tolist(), predictTest)

# Compute and Plot ROC curve/area 
fpr, tpr, thresholds = roc_curve(test["TenYearCHD"].tolist(), predictTestProbs)
roc_auc = auc(fpr, tpr)
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Receiver operating characteristics")
cutoffs = np.arange(0, 1.1, 0.1)
for c in cutoffs: 
    plt.annotate('%.1f' % c, (fpr[thresholds > c][-1], tpr[thresholds > c][-1]), textcoords='offset points', xytext=(-8, 8), ha='center', fontsize=10)
plt.show()
print('AUC:', roc_auc_score(test['TenYearCHD'].tolist(), predictTestProbs))