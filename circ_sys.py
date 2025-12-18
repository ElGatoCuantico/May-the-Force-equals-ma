#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Dec  6 17:56:14 2025

@author: alberto
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint



def dS_dt(S, t):
    
    x, y = S
    
    return [-y*(x**2 + y**2), x*(x**2 + y**2)]


x_0, y_0 = 0., 1.
S_0 = (x_0, y_0)

t = np.linspace(0, 50, 100_000)


sol = odeint(dS_dt, S_0, t)

sol_T = sol.T
x = sol_T[0]
y = sol_T[1]



dx_dt = -y*(x**2 + y**2)
dy_dt =  x*(x**2 + y**2)


# plot diagramma di fase (x, dx/dt)
plt.figure(1)
plt.plot(x, dx_dt, color='r')
plt.xlabel("$x(t)$")
plt.ylabel("$\dot{x}(t)$")
plt.title("Diagramma di fase $x$ vs $\dot{x}$")
plt.grid(True)

# plot diagramma di fase (y, dy/dt)
plt.figure(2)
plt.plot(y, dy_dt, color='g')
plt.xlabel("$y(t)$")
plt.ylabel("$\dot{y}(t)$")
plt.title("Diagramma di fase $y$ vs $\dot{y}$")
plt.grid(True)
