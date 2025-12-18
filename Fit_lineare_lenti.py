# -*- coding: utf-8 -*-
"""
Created on Mon May 19 21:34:18 2025

@author: albyf
"""

import numpy as np
import matplotlib.pyplot as plt
#import pandas as pd
from scipy.optimize import curve_fit

# 1/q = 1/f - 1/p

#------Dati sperimentali------

reciproco_oggetto_meas = np.array([0.050505051, 0.044843049, 0.040322581, 0.036630037,
                                    0.033557047, 0.030959752, 0.028735632, 0.026809651,
                                    0.025125628, 0.023640662])    #Assumo trascurabili le incertezze

reciproco_immagine_meas = np.array([0.048309179, 0.053763441, 0.058309038, 0.061728395, 
                                    0.064102564, 0.066666667, 0.068493151, 0.06993007, 
                                    0.071428571, 0.073260073])

sigma_reciproco_immagine_meas = np.array([0.001212666, 0.001001301, 0.000883331, 0.000879973,
                                          0.000711724, 0.0007698, 0.001354265, 0.001129347, 
                                          0.000883699, 0.000774665])


#------Definizione modello------


def model_reciproco_immagine(reciproco_oggetto, A, B):
    return (A + B * reciproco_oggetto)


popt, pcov = curve_fit(model_reciproco_immagine, reciproco_oggetto_meas, reciproco_immagine_meas,
                      sigma = sigma_reciproco_immagine_meas, p0 = [0.090, -1.0], maxfev = 1000)

A_opt, B_opt = popt

reciproco_oggetto_model = np.linspace(min(reciproco_oggetto_meas), max(reciproco_oggetto_meas), 1000)

reciproco_immagine_model = model_reciproco_immagine(reciproco_oggetto_model, A_opt, B_opt)

#------Blocco di plot------

plt.errorbar(reciproco_oggetto_meas, reciproco_immagine_meas, sigma_reciproco_immagine_meas, ls='', color='k', capsize=3)

plt.scatter(reciproco_oggetto_meas, reciproco_immagine_meas, s=4, zorder=1000)

plt.xlabel("1/p [1/cm]"); plt.ylabel("1/q [1/cm]")

plt.plot(reciproco_oggetto_model, reciproco_immagine_model, color='b' )


plt.title("Fit lineare"); plt.grid(True, which='both', ls='--')

plt.show()

print("A, B: ")

print(popt)

print("Matrice di covarianza: ")

print(pcov)

print("Varianze: ")

print(np.diag(pcov))

print("Incertezze su A e B: ")

print(np.sqrt(np.diag(pcov)))

#plt.imshow(np.log(np.abs(pcov)))
#plt.colorbar()
#plt.show()


