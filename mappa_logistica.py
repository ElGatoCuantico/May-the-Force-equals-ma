#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Nov  6 14:40:09 2025

@author: alberto
"""

import matplotlib.pyplot as plt
import numpy as np



R = np.linspace(2.5, 4, 100_000)


X = []

Y = []

for r in R:
    
    X.append(r)
    
    x = np.random.random()
    
    for n in range(100):
        
        x = r*x*(1-x)
        
        
    for n in range(100):
        
        x = r*x*(1-x)
        
    Y.append(x)


plt.plot(X, Y, ls='', marker=',')
plt.show()
