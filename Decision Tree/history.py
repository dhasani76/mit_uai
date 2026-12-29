# -*- coding: utf-8 -*-
"""
Created on Thu Dec 17 00:48:47 2026

@author: dhasa
"""

feature_names = ['outlook', 'temperature', 'himidity', 'windy']

# Data
# Format: [([features], label)]
# Format: [outlook, temperature, humidity, windy]

david_history = [
    (['Sunny', 'Hot', 'High', 'False'], 'No'),
    (['Sunny', 'Hot', 'High', 'True'], 'No'), 
    (['Overcast', 'Hot', 'High', 'False'], 'Yes'), 
    (['Rainy', 'Mild', 'High', 'False'], 'Yes'), 
    (['Rainy', 'Cool', 'Normal', 'False'], 'Yes'),
    (['Rainy', 'Cool', 'Normal', 'True'], 'No'),
    (['Overcast', 'Cool', 'Normal', 'True'], 'Yes'), 
    (['Sunny', 'Mild','High', 'False'], 'No'),
    (['Sunny', 'Cool', 'Normal', 'False'], 'Yes'),
    (['Rainy', 'Mild', 'Normal', 'False'], 'Yes'), 
    (['Sunny', 'Mild', 'Normal', 'True'], 'Yes'),
    (['Overcast', 'Mild', 'High', 'True'], 'Yes'),
    (['Overcast', 'Hot', 'Normal', 'False'], 'Yes'),
    (['Rainy', 'Mild', 'High', 'True'], 'No'),
    ]

john_history = [
    (['Sunny', 'Hot', 'High', 'False'], 'No'),
    (['Sunny', 'Hot', 'High', 'True'], 'No'), 
    (['Overcast', 'Hot', 'High', 'False'], 'Yes'), 
    (['Rainy', 'Mild', 'High', 'False'], 'Yes'), 
    (['Rainy', 'Cool', 'Normal', 'False'], 'No'),
    (['Rainy', 'Cool', 'Normal', 'True'], 'No'),
    (['Overcast', 'Cool', 'Normal', 'True'], 'No'), 
    (['Sunny', 'Mild','High', 'False'], 'No'),
    (['Sunny', 'Cool', 'Normal', 'False'], 'No'),
    (['Rainy', 'Mild', 'Normal', 'False'], 'Yes'), 
    (['Sunny', 'Mild', 'Normal', 'True'], 'Yes'),
    (['Overcast', 'Mild', 'High', 'True'], 'Yes'),
    (['Overcast', 'Hot', 'Normal', 'False'], 'Yes'),
    (['Rainy', 'Mild', 'High', 'True'], 'No'),
    ]