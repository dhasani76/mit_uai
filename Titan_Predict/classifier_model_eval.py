# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 02:28:54 2026

@author: dhasa
"""

import random 
import matplotlib.pyplot as plt 
import matplotlib.patches as patches 
from sklearn.ensemble import RandomForestClassifier
import numpy as np 

def accuracy(tp, fp, tn, fn): 
    return (tp + tn)/(tp+tn+fp+fn)

def precision(tp, fp, tn, fn): 
    try:
        return tp/(tp + fp)
    except: 
        return 0
    
def recall(tp, fp, tn, fn): 
    try: 
        return tp/(tp+fn)
    except: 
        return 0
    
def f1_score(tp, fp, tn, fn): 
    return ((2*precision(tp, fp, tn, fn)*recall(tp, fp, tn, fn))/
            (precision(tp, fp, tn, fn) + recall(tp, fp, tn, fn)))

def conf_matrix(tp, fp, tn, fn, title, caption=None): 
    values = [[tp, fn], 
              [fp, tn]]
    labels = [['TP', 'FN'],
              ['FP', 'TN']]
    colors = [['lightgreen', 'lightsalmon'],
              ['lightsalmon', 'lightgreen']]
    
    fig, ax = plt.subplots()
    for i in range(2): 
        for j in range(2): 
            rect = patches.Rectangle((j, i), 1, 1, facecolor=colors[i][j], edgecolor='black')
            ax.add_patch(rect)
            ax.text(j + 0.5, i + 0.5, f'{labels[i][j]}\n{values[i][j]}', 
                    ha='center', va='center', fontsize=12)
    ax.set_xticks([0.5, 1.5])
    ax.set_yticks([0.5, 1.5])
    ax.set_xticklabels(['Positive', 'Negative'])
    ax.set_yticklabels(['Positive', 'Negative'])
    if caption == None: 
        ax.set_xlabel('Predicted label')
    else: 
        ax.set_xlabel(caption)
    ax.set_ylabel('True label')
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.invert_yaxis()
    ax.set_aspect('equal')
    plt.grid(False)
    plt.tight_layout()
    
def split_data(X, Y, train_frac): 
    indices = list(range(len(X)))
    random.shuffle(indices)
    train_indices = indices[0:round(len(X)*train_frac)]
    test_indices = indices[len(train_indices):]
    train_X = [X[i] for i in train_indices]
    train_Y = [Y[i] for i in train_indices]
    test_X = [X[i] for i in test_indices]
    test_Y = [Y[i] for i in test_indices]
    return train_X, train_Y, test_X, test_Y

def train_model(X, Y, num_trees, max_depth): 
    model = RandomForestClassifier(
        n_estimators=num_trees, 
        max_depth=max_depth,
        max_features='sqrt',
        bootstrap=True)
    model.fit(X, Y)
    return model 

def test_model(forest, X, Y, verbose=0): 
    tp, fp, tn, fn = 0, 0, 0, 0
    for i in range(len(X)): 
        y_hat = forest.predict(np.array(X[i]).reshape(1, -1))
        if verbose > 0: 
            print(f'x = {X[i]}, y_hat = {y_hat}, y = {Y[i]}')
        if y_hat == 1 and Y[i] == 1: 
            tp += 1 
        elif y_hat == 1 and Y[i] == 0: 
            fp += 1 
        elif y_hat == 0 and Y[i] == 0: 
            tn += 1 
        else: 
            fn += 1 
    return tp, fp, tn, fn 
            
