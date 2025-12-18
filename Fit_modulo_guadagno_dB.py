# -*- coding: utf-8 -*-
"""
Created on Sun May 18 00:16:58 2025

@author: albyf
"""

import numpy as np
import matplotlib.pyplot as plt
#import pandas as pd
from scipy.optimize import curve_fit



# ----- 2. Parametri nominali e incertezze (classica) -----
omega0_nom = 1.85E+04     # ω0 nominale [rad/s]
sigma_omega0 = 864.1458829         # Δω0 [rad/s]
Q_nom      = 7.98E-01        # Q nominale
sigma_Q     = 0.125475808        # ΔQ

# ----- 3. Dati sperimentali -----
omega_values = np.array([370.4708, 740.9417, 1112.0682, 1481.8833,
                         1854.5411, 3704.7083, 5550.5171, 7400.6894,
                         9253.5866, 11101.0341, 12955.0213, 14818.8333,
                         16657.4372, 18501.7235, 37003.4470, 55505.1706,
                         74006.8941, 92535.8661])
G_meas     = np.array([0.0252, 0.0504, 0.0742, 0.0983,
                         0.1230, 0.2440, 0.3680, 0.4830,
                         0.5980, 0.6920, 0.7740, 0.8220,
                         0.8730, 0.8900, 0.5850, 0.3110,
                         0.1550, 0.1170])
sigma_G    = np.array([0.00083, 0.00167, 0.00236, 0.00327,
                         0.00398, 0.00810, 0.01171, 0.01608,
                         0.01945, 0.02217, 0.02453, 0.02589,
                         0.02737, 0.02997, 0.01902, 0.01006,
                         0.00490, 0.00379])
GdB_meas  = np.array([-32.00, -25.90, -22.60, -20.10,
                         -18.20, -12.30,  -8.69,  -6.32,
                          -4.46,  -3.19,  -2.23,  -1.70,
                          -1.18,  -1.01,  -4.66, -10.10,
                         -16.20, -18.70])
sigma_GdB = np.array([0.29, 0.29, 0.28, 0.29,
                         0.28, 0.29, 0.28, 0.29,
                         0.28, 0.28, 0.28, 0.27,
                         0.27, 0.29, 0.28, 0.28,
                         0.27, 0.28])


def model_G_dB(omega, K, omega_0, Q):
    return (K - 10 * np.log10(1 + (Q**2) * (omega/omega_0 - omega_0/omega)**2))


popt, pcov = curve_fit(model_G_dB, omega_values, GdB_meas, sigma = sigma_GdB, p0 = [0.0, omega0_nom, Q_nom], maxfev = 1000)

K_opt, omega_0_opt, Q_opt = popt

omega_model = np.linspace(min(omega_values), max(omega_values), 10000) #restituisce un array NumPy di 10000 valori equidistanti, che vanno dal minimo al massimo di omega_values
G_dB_model = model_G_dB(omega_model, K_opt, omega_0_opt, Q_opt )



plt.errorbar(omega_values, GdB_meas, sigma_GdB, ls='', color='k', capsize=3)
plt.scatter(omega_values, GdB_meas, s=4, zorder=1000) 
plt.xscale('log'); plt.xlabel('ω [rad/s]'); plt.ylabel('G(ω) [dB]')
plt.plot(omega_model, G_dB_model, color='r')

plt.title('Guadagno in dB'); plt.grid(True, which='both', ls='--')
plt.show()

print("K, omega_0, Q: ")
print(popt)
print("Matrice di covarianza: ")
print(pcov)

incertezze = np.sqrt(np.diag(pcov))

print("Incertezze:")
print(incertezze)

plt.imshow(np.log(np.abs(pcov)))
plt.colorbar()
plt.show()

