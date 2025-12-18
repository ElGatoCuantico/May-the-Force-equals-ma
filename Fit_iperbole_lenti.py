# -*- coding: utf-8 -*-
"""
Created on Wed May 21 22:01:29 2025

@author: albyf
"""

#fit q = p*f/(p - f)


import numpy as np
import matplotlib.pyplot as plt
#import pandas as pd
from scipy.optimize import curve_fit

#------Dati sperimentali------

p_meas = np.array([19.8, 22.3, 24.8, 
                   27.3, 29.8, 32.3, 
                   34.8, 37.3, 39.8, 
                   42.3])

q_meas = np.array([20.7, 18.6, 17.15, 16.2, 
                   15.6, 15.0, 14.6, 14.3, 
                   14.0, 13.65])

sigma_q_meas = np.array([0.519615242, 0.346410162, 0.259807621, 0.230940108, 
                         0.173205081, 0.173205081, 0.288675135, 0.230940108,
                         0.173205081, 0.144337567])




#------Definizione modello------

def model_q(p, f):
    return (p*f)/(p-f)

popt, pcov = curve_fit(model_q, p_meas, q_meas, sigma = sigma_q_meas, p0 = [10.0])


f_opt = popt


p_model = np.linspace(min(p_meas), max(p_meas), 10000)

q_model = model_q(p_model, f_opt)


#------Blocco di plot------


plt.errorbar(p_meas, q_meas, sigma_q_meas, ls='', color='k', capsize=3)

plt.scatter(p_meas, q_meas, s=4, zorder=1000)

plt.xlabel("p [cm]"); plt.ylabel("q [cm]")

plt.plot(p_model, q_model, color='r')

plt.title("Fit iperbole"); plt.grid(True, which='both', ls='--')


plt.show()

print("f: ")

print(popt)

print("Matrice di covarianza: ")

print(pcov)

print("Varianze: ")

print(np.diag(pcov))

print("Incertezze su f: ")

print(np.sqrt(np.diag(pcov)))




















