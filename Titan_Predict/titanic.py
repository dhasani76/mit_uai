# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 03:15:02 2026

@author: dhasa
"""

import pandas as pd 
import numpy as np 
import random 
from classifier_model_eval import accuracy, recall, precision, f1_score, split_data, test_model, conf_matrix, train_model

def get_titanic_data(): 
    '''
    Loads data from csv, drops non-informative data, handles missing values. 
    Splits into X (features) and Y (labels)
    Returns: A clean dataset for training machine learning models
    '''
    # Read file and drop non-info columns 
    df = pd.read_csv('titanic.csv')
    df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])
    
    # Fill missing Values 
    df['Age'].fillna(df['Age'].median(), inplace=True)
    df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
    
    # Encode categorical variables 
    df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
    df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})
    
    # Split into features and labels
    X = df.drop('Survived', axis=1)
    Y = df['Survived']
    return X, Y 

def chose_params(performance_dict, obj_fcn, verbose=1): 
    '''
    Choses the best hyperparameters (num of treees, depth) 
    Uses accuracy to compare models
    Prints the chosen parameters when verbose=1
    '''
    def simplicity(k): 
        return performance_dict[k][1] # average number of nodes in the forest
    
    best_performance = -float('inf')
    simplest = float('inf')
    
    for k in performance_dict.keys(): 
        if (performance_dict[k][0] > best_performance) or\
            (performance_dict[k][0] == best_performance and simplicity(k) < simplest): 
                best_performance = performance_dict[k][0]
                best_n = k[0]
                best_d = k[1]
                simplest = simplicity(k)
                if verbose > 0: 
                    print(f'Found params with mean {obj_fcn.__name__} on validation sets '
                          f'= {best_performance:.5f}: n = {best_n}, d = {best_d}, '
                          f'mean number of nodes = {round(simplest)}')
    return best_n, best_d, simplest

def compare_params(train_X_list, train_Y_list, val_X_list, val_Y_list, 
                   test_X_list, test_Y_list, tree_depths, num_trees, 
                   obj_fcn, verbose = 0): 
    '''
    Trains a random forest, tests it on validation data for objective function. 
    Automates parameter tuning for random forest. 
    '''
    x_vals = [(n, d) for n in num_trees for d in tree_depths]
    val_evals = {}
    for params in x_vals: 
        eval_vals, eval_nodes = [], []
        for i in range(len(train_X_list)): 
            train_X, train_Y, val_X, val_Y =\
                train_X_list[i], train_Y_list[i], val_X_list[i], val_Y_list[i]
            model = train_model(train_X, train_Y, params[0], params[1])
            tp, fp, tn, fn = test_model(model, val_X, val_Y)
            eval_vals.append(obj_fcn(tp, fp, tn, fn))
            total_nodes = sum(model.tree_.node_count for model in model.estimators_)
            eval_nodes.append(total_nodes)
        val_evals[params] = (sum(eval_vals)/len(eval_vals), 
                             sum(eval_nodes)/len(eval_nodes))
    best_n, best_d, num_nodes = chose_params(val_evals, obj_fcn, verbose)
    if verbose > 0: 
        print(f'Best model found: trees = {best_n}, depth = {best_d}, '
              f'nodes = {round(num_nodes)}')
    return train_model(train_X + val_X, train_Y + val_Y, best_n, best_d)

def build_and_test(X, Y, objective, title, test_X, test_Y, verbose = 0): 
    '''
    Automates the full modeling workflow: 
        - Splits data into training, validation, and test
        - Searches for best num_tress and depths
        - Utilizes compare_params to select the best params 
        - Evaluates the final model on test set, and 
        - Displays results using confusion matrix
    '''
    tree_depths = [2, 4, 8, 16, 32, 64]
    num_trees = [1, 5, 9, 15, 25, 35, 45, 95]
    num_trials = 2 
    train_X_list, train_Y_list, val_X_list, val_Y_list = [], [], [], []
    test_X_list, test_Y_list = [], []
    
    for _ in range(num_trials): 
        train_X, train_Y, val_X, val_Y = split_data(X, Y, .8)
        train_X_list.append(train_X)
        train_Y_list.append(train_Y)
        val_X_list.append(val_X)
        val_Y_list.append(val_Y)
        test_X_list.append(test_X)
        test_Y_list.append(test_Y)
    
    model = compare_params(train_X_list, train_Y_list, val_X_list, val_Y_list, 
                           test_X_list, test_Y_list, tree_depths, num_trees, obj_fcn=objective)
    max_depth_tree = max(tree.tree_.max_depth for tree in model.estimators_)
    tp, fp, tn, fn = test_model(model, test_X, test_Y)
    title = (f'{title} in test set\n'
             f'Model chosen to optimize {objective.__name__}\n'
             f'Random forest of {len(model.estimators_)} trees '
             f'with max depth {max_depth_tree}')
    conf_matrix(tp, fp, tn, fn, title)
    
def test_titanic(): 
    random.seed(0)
    np.random.seed(0)
    X, Y = get_titanic_data()
    X = X.values.tolist()
    Y = Y.values.tolist()
    print("Positive fraction = {sum(Y)/len(Y):.2f}\n")
    train_X, train_Y, test_X, test_Y = split_data(X, Y, 0.8)
    for obj_fcn in (accuracy, recall, precision, f1_score): 
        print(f"Optimizing for {obj_fcn.__name__}")
        build_and_test(train_X, train_Y, obj_fcn, 'Predict survivors', test_X, test_Y)
        print('')
        
test_titanic()
