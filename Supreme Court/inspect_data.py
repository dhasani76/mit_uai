# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 00:13:08 2026

@author: dhasa
"""

import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
import seaborn as sns 
import warnings 

warnings.filterwarnings('ignore')
np.random.seed(0)

# Load and inspect data
stevens = pd.read_csv('stevens.csv')
print(stevens.head(10))
print(stevens.info())

# Define column names for histograms 
column_names = stevens.columns[2:8]
# Number of rows and cols for subplots 
num_rows = 2
num_cols = 3

# Create subplots -> Iterate through column names and create subplots 
fig, axes = plt.subplots(num_rows, num_cols, figsize=(12, 12))
for i, column_names in enumerate(column_names): 
    # Compute the row and column indices for the subplot 
    row = i // num_cols
    col = i % num_cols
    
    # Select the subplot and plot the histogram 
    ax = axes[row, col]
    ax.hist(stevens[column_names], bins=10, facecolor = '#2b77b4')
    ax.set_title(column_names + "Distribution", color='DarkRed')
    ax.tick_params(axis='x', rotation=90)
# Adjust spacing between subplots and display the figure
plt.tight_layout()
plt.show()

print("The percentage of the vote 'reverse' is: ", round(sum(stevens["Reverse"])/len(stevens)*100, 2), "%")

# Combine histograms and KDE plots for comparison
features = [feature for feature in stevens.keys()[1:]]
fig, axes = plt.subplots(4, 2, figsize=(20, 30))
axes = axes.flatten()
for i, f in enumerate(features): 
    g = sns.histplot(data=stevens, kde=True, x=stevens[f], hue='Reverse', ax=axes[i])
    g.set_xticklabels(g.get_xticklabels(), rotation=90)
    axes[i].set_title(f, color='DarkRed')

plt.tight_layout()
plt.show()