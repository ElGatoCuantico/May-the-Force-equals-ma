# -*- coding: utf-8 -*-
"""
Created on Wed May 14 17:37:03 2025

@author: albyf
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ===================================
# 1) Input dati (da sostituire coi tuoi)
# ===================================
omega           = np.array([370.4708318, 740.9416636, 1112.068196, 1481.883327, 
                            1854.541118, 3704.708318, 5550.517056, 7400.689408,
                            9253.586609, 11101.03411, 12955.02125, 14818.83327, 
                            16657.43719, 18501.72352, 37003.44704, 55505.17056, 
                            74006.89408, 92535.86609])   # [rad/s]


""", 111010.3411, 129603.6573, 
0.148048664, 0.166574372, 185235.4159, 0.37003447, 
740068.9408, 1110103.411, 1479092.586, 1852354.159"""


domega          = np.array([0.525855118, 1.051720326, 45.51932135, 0.892774776,
                            1.371330406, 5.259005199, 5.98341585, 5.462024747, 
                            8.40568132, 11.96909643, 16.17595199, 21.04207433, 
                            11.17040583, 13.66261097, 27.3503856, 59.93607134, 
                            54.80142585, 84.34007121])   # incertezze su ω 

""", 120.0986156, 69.83825935, 
8.54767E-06, 9.61728E-06, 138.0709566, 2.13642E-05, 
566.1320961, 1241.751291, 969.9057641, 1494.213276"""


omega0_nom      = 1.85E+04               # ω₀ nominale [rad/s]
domega0_nom     =  864.1458829               # incertezza su ω₀
Q_nom           = 7.98E-01               # Q nominale
dQ_nom          = 0.125475808         # incertezza su Q
K2_nom          = 0.0               # K₂ teorico = 0 dB

# ===================================
# 2) Definizione modelli
# ===================================
def G_mod(ω, ω0, Q):
    return 1/np.sqrt(1 + Q**2*(ω/ω0 - ω0/ω)**2)

def G_db(ω, ω0, Q, K2):
    return K2 - 10*np.log10(1 + Q**2*(ω/ω0 - ω0/ω)**2)

def phi_mod(ω, ω0, Q):
    return -np.arctan(Q*(ω/ω0 - ω0/ω))

# ===================================
# 3) Valori nominali + propagazione errori
# ===================================
G_true   = G_mod(omega, omega0_nom, Q_nom)
Gdb_true = G_db(omega, omega0_nom, Q_nom, K2_nom)
phi_true = phi_mod(omega, omega0_nom, Q_nom)

# calcolo dG_true
# derivate parziali
ln10 = np.log(10)
dG_dω     = -0.5*(1 + Q_nom**2*(omega/omega0_nom - omega0_nom/omega)**2)**(-3/2) * \
              2*Q_nom**2*(omega/omega0_nom - omega0_nom/omega)*(1/omega0_nom + omega0_nom/omega**2)
dG_dω0    = -0.5*(1 + Q_nom**2*(omega/omega0_nom - omega0_nom/omega)**2)**(-3/2) * \
              2*Q_nom**2*(omega/omega0_nom - omega0_nom/omega)*(-omega/omega0_nom**2 - 1/omega)
dG_dQ     = -0.5*(1 + Q_nom**2*(omega/omega0_nom - omega0_nom/omega)**2)**(-3/2) * \
              2*Q_nom*(omega/omega0_nom - omega0_nom/omega)**2
dG_true = np.sqrt((dG_dω*domega)**2 + (dG_dω0*domega0_nom)**2 + (dG_dQ*dQ_nom)**2)

# calcolo dGdb_true
dGdb_dω   = -10/ln10 * (Q_nom**2*(omega/omega0_nom - omega0_nom/omega)*(1/omega0_nom + omega0_nom/omega**2)) / \
             (1 + Q_nom**2*(omega/omega0_nom - omega0_nom/omega)**2)
dGdb_dω0  = -10/ln10 * (Q_nom**2*(omega/omega0_nom - omega0_nom/omega)*(-omega/omega0_nom**2 - 1/omega)) / \
             (1 + Q_nom**2*(omega/omega0_nom - omega0_nom/omega)**2)
dGdb_dQ   = -10/ln10 * (2*Q_nom*(omega/omega0_nom - omega0_nom/omega)**2) / \
             (1 + Q_nom**2*(omega/omega0_nom - omega0_nom/omega)**2)
# K2_nom has no uncertainty
dGdb_true = np.sqrt((dGdb_dω*domega)**2 + (dGdb_dω0*domega0_nom)**2 + (dGdb_dQ*dQ_nom)**2)

# calcolo dphi_true
dphi_dω   = -Q_nom/(1 + (Q_nom*(omega/omega0_nom - omega0_nom/omega))**2) * \
              (1/omega0_nom + omega0_nom/omega**2)
dphi_dω0  = -Q_nom/(1 + (Q_nom*(omega/omega0_nom - omega0_nom/omega))**2) * \
              (-omega/omega0_nom**2 - 1/omega)
dphi_dQ   = -(omega/omega0_nom - omega0_nom/omega) / \
             (1 + (Q_nom*(omega/omega0_nom - omega0_nom/omega))**2)
dphi_true = np.sqrt((dphi_dω*domega)**2 + (dphi_dω0*domega0_nom)**2 + (dphi_dQ*dQ_nom)**2)

# ===================================
# 4) Generazione dati sperimentali
#    (oppure sostituisci con i tuoi reali)
# ===================================
np.random.seed(0)
G_data   = G_true   + np.random.normal(0, dG_true,   size=omega.size)
Gdb_data = Gdb_true + np.random.normal(0, dGdb_true, size=omega.size)
phi_data = phi_true + np.random.normal(0, dphi_true, size=omega.size)

# ===================================
# 5) Fit con curve_fit
# ===================================
# Fit su G_db → ω0, Q, K2
pG, covG = curve_fit(
    G_db, omega, Gdb_data, sigma=dGdb_true, absolute_sigma=True,
    p0=[omega0_nom, Q_nom, 0.0],
    bounds=([0,0,-np.inf],[np.inf,np.inf,np.inf])
)
omega0_fit, Q_fit, K2_fit      = pG
domega0_fit, dQ_fit, dK2_fit   = np.sqrt(np.diag(covG))

# Fit su phi → ω0, Q
pp, covp = curve_fit(
    phi_mod, omega, phi_data, sigma=dphi_true, absolute_sigma=True,
    p0=[omega0_nom, Q_nom],
    bounds=([0,0],[np.inf,np.inf])
)
omega0_fit_phi, Q_fit_phi     = pp
domega0_fit_phi, dQ_fit_phi   = np.sqrt(np.diag(covp))

# ===================================
# 6) Mesh per curve continue
# ===================================
omega_plot = np.logspace(np.log10(omega.min()), np.log10(omega.max()), 500)
G_true_p   = G_mod(omega_plot, omega0_nom  , Q_nom)
G_fit_p    = G_mod(omega_plot, omega0_fit  , Q_fit)
Gdb_true_p = G_db(omega_plot,  omega0_nom  , Q_nom,   K2_nom)
Gdb_fit_p  = G_db(omega_plot,  omega0_fit  , Q_fit,   K2_fit)
phi_true_p = phi_mod(omega_plot,omega0_nom  , Q_nom)
phi_fit_p  = phi_mod(omega_plot,omega0_fit_phi, Q_fit_phi)

# ===================================
# 7) Plots
# ===================================
# G lineare 1
plt.figure(figsize=(8,6))
plt.errorbar(omega, G_data, xerr=domega, yerr=dG_true,
             fmt='o', ecolor='black', capsize=5, elinewidth=3, label='Dati')
plt.plot(omega_plot, G_true_p, '--', label='Nominale')
plt.plot(omega_plot, G_fit_p,  '-',  label=f'Fit: ω₀={omega0_fit:.1f}, Q={Q_fit:.2f}')
plt.xscale('linear'); plt.xlabel('ω [rad/s]'); plt.ylabel('G(ω)')
plt.title('Modulo lineare (scala lineare)'); plt.grid(True, which='both', ls='--'); plt.legend()



# G lineare 2
plt.figure(figsize=(8,6))
plt.errorbar(omega, G_data, xerr=domega, yerr=dG_true,
             fmt='o', ecolor='black', capsize=5, elinewidth=3, label='Dati')
plt.plot(omega_plot, G_true_p, '--', label='Nominale')
plt.plot(omega_plot, G_fit_p,  '-',  label=f'Fit: ω₀={omega0_fit:.1f}, Q={Q_fit:.2f}')
plt.xscale('log'); plt.xlabel('ω [rad/s]'); plt.ylabel('G(ω)')
plt.title('Modulo lineare (scala semilogaritmica)'); plt.grid(True, which='both', ls='--'); plt.legend()




# G in dB
plt.figure(figsize=(8,6))
plt.errorbar(omega, Gdb_data, xerr=domega, yerr=dGdb_true,
             fmt='o', ecolor='black', capsize=5, elinewidth=2)
plt.plot(omega_plot, Gdb_true_p, '--', label='Nominale')
plt.plot(omega_plot, Gdb_fit_p,  '-',  label=f'Fit: ω₀={omega0_fit:.1f}, Q={Q_fit:.2f}, K₂={K2_fit:.2f}')
plt.xscale('log'); plt.xlabel('ω [rad/s]'); plt.ylabel('G_dB(ω) [dB]')
plt.title('Modulo in dB'); plt.grid(True, which='both', ls='--'); plt.legend()

# Fase
plt.figure(figsize=(8,6))
plt.errorbar(omega, phi_data, xerr=domega, yerr=dphi_true,
             fmt='o', ecolor='black', capsize=5, elinewidth=2)
#plt.plot(omega_plot, phi_true_p, '--', label='Nominale')
plt.plot(omega_plot, phi_fit_p,  '-',  label=f'Fit: ω₀={omega0_fit_phi:.1f}, Q={Q_fit_phi:.2f}')
plt.axhline(-np.pi/2, linestyle='--', color='gray')
plt.axhline(+np.pi/2, linestyle='--', color='gray')
plt.xscale('log'); plt.xlabel('ω [rad/s]'); plt.ylabel('Δφ(ω) [rad]')
plt.title('Fase'); plt.grid(True, which='both', ls='--'); 

plt.show()
