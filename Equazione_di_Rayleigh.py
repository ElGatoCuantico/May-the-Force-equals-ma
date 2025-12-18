#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  9 11:55:03 2025

@author: alberto
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from numba import njit

@njit 

def dS_dt(S, t, mu):
    
    x, y = S
    
    
    return [y, mu*(1 - y**2)*y - x]



x_0 = 0.1
y_0 = 0.2

S_0 = (x_0, y_0)

mu_val = np.arange(0., 2.5, 0.1)

t = np.linspace(0, 50, 2000)


soluzioni = []

for mu in mu_val:
    res = odeint(dS_dt, S_0, t, args=(mu,))
    soluzioni.append(res)

# Converto in array numpy 
# (numero_mu, numero_tempi, 2)
sol = np.array(soluzioni)



plt.figure(figsize=(12, 10))

# Ritratto di fase (y vs x)

for i, mu in enumerate(mu_val):
    x_t = sol[i, :, 0]
    y_t = sol[i, :, 1]
    plt.plot(x_t, y_t, label=f'$\mu={mu}$')

plt.title("Ritratto di Fase (Ciclo Limite)")
plt.xlabel("Posizione $x$")
plt.ylabel("Velocità $y$")
plt.grid(True)
#plt.legend()




plt.show()



