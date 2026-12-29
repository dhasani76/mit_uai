# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 21:14:39 2026

@author: dhasa
"""

import pandas as pd 
import matplotlib.pyplot as plt 
import statsmodels.api as sm 
import numpy as np 



wine = pd.read_csv('wine.csv')

#print(wine.info())
#print(wine.describe())
#print(wine['WinterRain'].sort_values(ascending=False)[:5])

# Scatter plot: WinterRain vs Price 
# plt.scatter(wine['WinterRain'], wine['Price'])
# plt.xlabel("WinterRain")
# plt.ylabel("Price")
# plt.title("WinterRain vs Price")
# plt.show()

# Scatter plot: AGST vs Price 
# plt.scatter(wine['AGST'], wine['Price'])
# plt.xlabel("AGST")
# plt.ylabel("Price")
# plt.title("AGST vs Price")
# plt.show()

# Identify outliers 
mean_agst = wine['AGST'].mean()
mean_price = wine['Price'].mean()
Outliers = wine[(wine['AGST'] >= mean_agst) & (wine['Price'] <= mean_price)]
#print(Outliers.head())
Outliers.to_csv("Outliers.csv", index=False)

# Histogram of the HarvestRain
# plt.hist(wine['HarvestRain'], bins=10, edgecolor='k')
# plt.xlabel('HarvestRain')
# plt.ylabel('Frequency')
# plt.title('Histogram of HarvestRain')
# plt.show()

# Boxplot of Price
# plt.boxplot(wine['Price'])
# plt.ylabel('Price')
# plt.title('Boxplot of Wine Price')
# plt.show()

# Linear Regression 
# Define variables 
x = wine[['AGST', 'WinterRain', 'HarvestRain', 'Age']]
y = wine['Price']
x = sm.add_constant(x)

# Fit the model 
LinearRegModel = sm.OLS(y, x).fit()

# Summary and multicollinearity check 
print(LinearRegModel.summary()) 
print(wine.corr())

# Test Predicting new Data
wineTest = pd.read_csv('wineTest.csv')
predictTest = LinearRegModel.predict(sm.add_constant(wineTest[['AGST', 'WinterRain', 'HarvestRain', 'Age']]))

# Compute R-squared on the test set
SSE = np.sum((predictTest - wineTest['Price'])**2)
SST = np.sum((wine['Price'].mean() - wineTest['Price'])**2)
r2 = 1 - SSE/SST 
print('R-Squared=', r2)