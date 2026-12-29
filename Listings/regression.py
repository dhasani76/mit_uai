# -*- coding: utf-8 -*-
"""
Created on Fri Dec 25 15:21:00 2026

@author: dhasa
"""

import pandas as pd 
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn import metrics 
import warnings

warnings.filterwarnings('ignore')
listings = pd.read_csv('listings.csv')

# Build Linear Regression Model (OLS entire dataset)
X = listings[['accommodates']]
y = listings['price']
model = LinearRegression()
model.fit(X, y)
y_pred = model.predict(X)

print(model.coef_)
print(model.intercept_)

# Sctterplot of the data with regression line
plt.plot(X, y, 'o')
plt.plot(X, y_pred)
plt.title('OLS Model Fit')
plt.xlabel("Accomodates")
plt.ylabel("Price")


# Evaluation (MSE)
def r_squared(y_true, y_pred, y_mean): 
    ss_res = ((y_true - y_pred)**2).sum()
    ss_tot = ((y_true - y_mean)**2).sum()
    return (1 - (ss_res/ss_tot))

mse = metrics.mean_squared_error(y, y_pred)
rmse = mse**(1/2)
r2 = r_squared(y, y_pred, np.mean(y))
print("MSE = %.2f" % mse)
print("RMSE = %.2f" % rmse)
print("R^2 = %.2f" % r2)

# Split the data
features = listings.columns.drop(['id', 'scrape_id', 'host_id', 'latitude', 'longitude', 'availability_30', 'availability_60', 
                                 'availability_90', 'availability_365', 'host_total_listings_count', 'calculated_host_listings_count', 'price'])
X_train, X_test, y_train, y_test = train_test_split(listings[features], listings['price'], train_size=0.75, random_state=1)

#print("Training Size = %d" % X_train.shape[0])
#print("Testing Size = %d" % X_test.shape[0])
#print(X_train.describe())

# Preprocess training data
### Normalization 
norm_scaler = MinMaxScaler()
norm_scaler.fit(X_train)
X_train_normalized2 = norm_scaler.transform(X_train)
X_test_normalized2 = norm_scaler.transform(X_test)

### Standardization 
std_scaler = StandardScaler()
std_scaler.fit(X_train)
X_train_standardized2 = std_scaler.transform(X_train)
X_test_standardized2 = std_scaler.transform(X_test)

# Evaluate models' performances 
def evaluate(model, X_train, y_train, X_test, y_test): 
    
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    rmse_train = metrics.mean_squared_error(y_train, y_train_pred)**(1/2)
    rmse_test = metrics.mean_squared_error(y_test, y_test_pred)**(1/2)
    rsq_train = r_squared(y_train, y_train_pred, np.mean(y_train))
    rsq_test = r_squared(y_test, y_test_pred, np.mean(y_train))
    
    print("Train RMSE = %.2f" % rmse_train)
    print("Test RMSE = %.2f" % rmse_test)
    print("Train R^2 = %.2f" % rsq_train)
    print("Test R^2 = %.2f" % rsq_test)
    return None 

def train_eval(model, X, y, split_seed = 1): 
    ''' Splits into training/testing data, fits a model, 
        Returns the R squared value on each partition
    '''
    X_train, X_test, y_train, y_test = train_test_split(X, y, train_size=0.75, random_state=split_seed)
    norm_scaler = MinMaxScaler()
    norm_scaler.fit(X_train)
    X_train_normalized2 = norm_scaler.transform(X_train)
    X_test_normalized2 = norm_scaler.transform(X_test)
    
    model = model.fit(X_train_normalized2, y_train)
    evaluate(model, X_train_normalized2, y_train, X_test_normalized2, y_test)
    return model 

print("Price ~ Accomodates")
model = train_eval(LinearRegression(), listings[['accommodates']], listings['price'])

print("\nPrice ~ Accommodates + Reviews/Month")
model = train_eval(LinearRegression(), listings[['accommodates', 'reviews_per_month']], listings['price'])

print("\nPrice ~ Accomodates + Reviews/Month + Rating")
model = train_eval(LinearRegression(), listings[['accommodates', 'reviews_per_month', 'review_scores_rating']], listings['price'])

print("\nPrice ~ All Variables")
model = train_eval(LinearRegression(), listings[features], listings['price'])


    