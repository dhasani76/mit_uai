# -*- coding: utf-8 -*-
"""
Created on Wed Aug  5 12:04:31 2026
Project: Simple Decision Tree Implementation
@author: dhasa
"""

import math 
from collections import Counter
from history import david_history, john_history, feature_names
import random 
import matplotlib.pyplot as plt 
import matplotlib.patches as patches 
import pandas as pd 
from sklearn.ensemble import RandomForestClassifier
import sys 
import numpy as np


# Set Ploting Preferences
# Line Width 
plt.rcParams['lines.linewidth'] = 4
# titles font size 
plt.rcParams['axes.titlesize'] = 12
# font size for labels on axes
plt.rcParams['axes.labelsize'] = 12
# size of numbers on x-axis 
plt.rcParams['xtick.labelsize'] = 12
# size of numbers on y-axis 
plt.rcParams['ytick.labelsize'] = 12
# size of ticks on x-axis 
plt.rcParams['xtick.major.size'] = 7
# size of ticks on y-axis 
plt.rcParams['ytick.major.size'] = 7
# numpoints for legend 
plt.rcParams['legend.numpoints'] = 1
# marker size 
plt.rcParams['lines.markersize'] = 6

### Helper Functions #### 

def entropy(data):
    '''Measures impurity and how much a feture reduces it'''
    labels = [label for _, label in data]
    total = len(labels)
    counts = Counter(labels)
    return sum((count/total) * math.log2(count/total) for count in counts.values())

def info_gain(data, feature_index): 
    '''How much information is provided by a given feature'''
    base_entropy = entropy(data)
    subsets = {}
    for row in data: 
        key = row[0][feature_index]
        subsets.setdefault(key, []).append(row)
        
    subset_entropy = sum((len(subset) / len(data)) * entropy(subset) for subset in subsets.values())
    print(f'Entropy for {feature_names[feature_index]} = {subset_entropy:.3f}')
    return base_entropy - subset_entropy

def best_split(data): 
    '''Selects the feature with highest information gain'''
    features = len(data[0][0])
    gains = [(i, info_gain(data, i)) for i in range(features)]
    return max(gains, key=lambda x: x[1])

def majority_class(data): 
    '''Fallback prediction if no clear split exists'''
    labels = [label for _, label in data]
    return Counter(labels).most_common(1)[0][0]

def build_tree(data, depth=0): 
    '''Recursively builds the tree using splits until labels are pure'''
    labels = [label for _, label in data]
    if len(set(labels)) == 1: 
        return labels[0]
    if not data [0][0]:
        return majority_class(data)
    best_feature, gain = best_split(data)
    if gain == 0: 
        return majority_class(data)
    tree = {'feature': best_feature, 'branches': {}}
    subsets = {}
    for row in data: 
        key = row[0][best_feature]
        subsets.setdefault(key, []).append(row)
    for feature_val, subset in subsets.items(): 
        tree['branches'][feature_val] = build_tree(subset, depth + 1)
    return tree

def classify(tree, sample): 
    '''Uses a trained tree to predict a new sample'''
    while isinstance(tree, dict): 
        feature = tree['feature']
        value = sample[feature]
        if value not in tree['branches']: 
            return None
        tree = tree['branches'][value]
    return tree

def pretty_print_tree(tree, feature_names=None, indent=''): 
    if isinstance(tree, str): 
        print(indent + f"Predict: {tree}")
        return 
    
    feature = tree['feature']
    branches = tree['branches']
    feature_name = f"Feature[{feature}]"
    if feature_names: 
        feature_name = feature_names[feature]
        
    for branch_val, subtree in branches.items(): 
        print(f"{indent}if {feature_name} == {branch_val}:")
        pretty_print_tree(subtree, feature_names, indent + '   ')
        

# Build 1st Decision Tree (David)
tree_david = build_tree(data=david_history)
print("The 1st decision tree - Learned from David")
pretty_print_tree(tree=tree_david, feature_names=feature_names, indent='   ')

# Build 2nd Decision Tree (John)
tree_john = build_tree(data=john_history)
print("\nThe 2nd decision tree - Learned from John")
pretty_print_tree(tree=tree_john, feature_names=feature_names, indent='   ')


# Making Predictions
sample = ['Rainy', 'Cool', 'High', 'False']
print("\n\nSample Prediction for sample ['Rainy', 'Cool', 'High', 'False']")
print("Pediction for sample using David's tree:", classify(tree_david, sample))
print("Prediction for sample using John's tree:", classify(tree_john, sample))