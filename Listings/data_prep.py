# -*- coding: utf-8 -*-
"""
Created on Wed Dec 23 00:44:08 2026

@author: dhasa
"""


import pandas as pd 
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.impute import SimpleImputer
import missingno as ms
import warnings

warnings.filterwarnings('ignore')
listings_raw = pd.read_csv('listings_with_amenities.csv')
#print(listings_raw.columns)
#print(listings_raw['price'])
# Convert price to float 
listings_raw['price'] = pd.to_numeric(listings_raw['price'].str.replace("$", "").str.replace(",",""))
#print(listings_raw.loc[:, 'price'])

# Observe the price distribution
sns.distplot(listings_raw['price'], kde=True, color='b')
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.title("Distribution of Prices")

# Clean outliers 
listings_clean = listings_raw.query('accommodates <=10 & price <= 1000')
listings_clean = listings_clean.query('maximum_nights <= 2000')

# Filter by property type and neighborhood 
property_types = ['Apartment', 'House', 'Bed & Breakfast', 'Condominium', 'Loft', 'Townhouse']
neighbourhoods = ['Leather District', 'Longwood Medical Area']
listings_clean = listings_clean.query("property_type in @property_types and neighbourhood_cleansed not in @neighbourhoods")
#print(listings_clean['property_type'].value_counts())

# Missing values - drop features with more than 25% missing values
cols_to_keep = listings_clean.columns[listings_clean.isnull().mean() <= 0.25]
listings_clean = listings_clean.loc[:, cols_to_keep]

# Encode categorical data
listings_clean = pd.get_dummies(listings_clean, columns= ['property_type'])

# Only keep columns whose datatype is numerical 
listings_clean = listings_clean.select_dtypes(include=np.number)
#print(listings_clean.describe())

# Visualize data 
fig, ax = plt.subplots(2, 2, figsize=(15, 10))

sns.distplot(listings_clean['price'], ax=ax[0,0])
ax[0, 0].set_title("Price Distribution")

sns.distplot(listings_clean['accommodates'], ax=ax[0,1])
ax[0, 1].set_title("Accomodates Distribution")

sns.distplot(listings_clean['number_of_reviews'], ax=ax[1, 0])
ax[1,0].set_title("Number of Reviews Distribution")

sns.distplot(listings_clean["review_scores_rating"].dropna(), ax=ax[1, 1])
ax[1, 1].set_title("Review Scores Rating Dist")

# Pairplot relationships between variables 
cols = ['number_of_reviews', 'maximum_nights', 'minimum_nights', 'accommodates', 'bathrooms', 'beds', 'price']
sns.pairplot(data=listings_clean[cols], diag_kind='kde')

# Handle missing values 
replace_values = ['', ' ', '#VALUE!','NA', 'N/A', 'nan', 'NaN']
listings_clean = listings_clean.replace(replace_values, np.nan)
mv_matrix = ms.matrix(listings_clean, figsize=(40, 10), color=(0.1, 0.4, 0.1), labels=True) # Visualize missing values
imp_mean = SimpleImputer(missing_values=np.nan, strategy='mean')
imp_mean.fit(listings_clean)
listings = pd.DataFrame(imp_mean.transform(listings_clean), columns=listings_clean.columns)
listings.to_csv('listings.csv', index=False)


