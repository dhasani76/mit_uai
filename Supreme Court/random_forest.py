# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 03:40:47 2026

@author: dhasa
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.preprocessing import LabelEncoder
from model_train import plot_cm_as_image
import matplotlib.pyplot as plt 
import pandas as pd 


stevens = pd.read_csv('stevens.csv')

cols = ['Circuit', 'Issue', 'Petitioner', 'Respondent', 'LowerCourt', 'Unconst', 'Reverse']
mappings = {}
le= LabelEncoder()

for col in cols: 
    stevens[col] = le.fit_transform(stevens[col])
    mappings[col] = dict(zip(le.classes_, le.transform(le.classes_)))

# Split the data 
X = stevens[['Circuit', 'Issue', 'Petitioner', 'Respondent', 'LowerCourt', 'Unconst']]
y = stevens['Reverse']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=3000)

# Build the random forest model 
stevens_forest = RandomForestClassifier(n_estimators=500, min_samples_leaf=30)
stevens_forest.fit(X_train, y_train)

# Evaluate performance 
predict_forest = stevens_forest.predict(X_test)
confusion = confusion_matrix(y_test, predict_forest)
plot_cm_as_image(confusion)

# Calculate accuracy and recall 
accuracy = (confusion[0, 0] + confusion[1, 1]) / sum(sum(confusion))
recall = confusion[1, 1] / (confusion[1, 0] + confusion[1, 1])
print(f"Accuracy: {accuracy}\nRecall: {recall}")

# Compute and plot ROC curve and AUC
pred_forest_prob = stevens_forest.predict_proba(X_train)[:, 1]
fpr_forest, tpr_forest, _ = roc_curve(y_train, pred_forest_prob)
roc_auc_forest = auc(fpr_forest, tpr_forest)

plt.figure()
plt.plot(fpr_forest, tpr_forest, label="Random Forest (AUC = %0.2F)" % roc_auc_forest)
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.0])
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest ROC Curve")
plt.legend(loc="lower right")
plt.show()

