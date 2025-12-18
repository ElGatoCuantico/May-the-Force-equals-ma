#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 23:22:51 2025

@author: alberto
"""

import numpy as np
import matplotlib.pyplot as plt

# --- 1. Definizione del Sistema Dinamico ---
def duopoly_system(q1, q2, alpha1, alpha2, a, c1, c2, b1, b2):
    """Implementa il sistema dinamico discreto (equazioni 8)"""
    
    # Marginal Relative Profit for Player 1 (Phi_1)
    phi1 = a - c1 - 2*q1 - (b1 - b2)*q2
    
    # Marginal Relative Profit for Player 2 (Phi_2)
    phi2 = a - c2 - 2*q2 - (b2 - b1)*q1
    
    # Aggiornamento delle quantità
    q1_next = q1 + alpha1 * q1 * phi1
    q2_next = q2 + alpha2 * q2 * phi2
    
    # Assicuriamo che l'output non sia negativo
    q1_next = max(0, q1_next)
    q2_next = max(0, q2_next)
    
    return q1_next, q2_next

# --- 2. Parametri di Simulazione (Scenario Figura 3a) ---
a = 6.0
c1 = 0.1
c2 = 0.2
alpha2 = 0.46
b1 = 0.1
b2 = 0.6

# Intervallo per il parametro di biforcazione alpha1
alpha1_values = np.linspace(0.01, 0.4, 500)

# Iterazioni e transienti
TRANSIENT_ITERATIONS = 1500
PLOT_ITERATIONS = 100 

# Condizioni iniziali (FISSE per ogni alpha1)
q1_init, q2_init = 3.5, 2.0

# Inizializzazione per memorizzare i dati di plot
bifurcation_q1 = []
bifurcation_q2 = []
alpha1_plot = []

# --- 3. Esecuzione della Simulazione ---
for alpha1 in alpha1_values:
    # IMPORTANTE: Ripartire dalle condizioni iniziali per ogni alpha1
    q1, q2 = q1_init, q2_init
    
    # 1. Eliminazione del transiente
    for _ in range(TRANSIENT_ITERATIONS):
        q1, q2 = duopoly_system(q1, q2, alpha1, alpha2, a, c1, c2, b1, b2)
        
    # 2. Registrazione dei valori per il plot
    for _ in range(PLOT_ITERATIONS):
        q1, q2 = duopoly_system(q1, q2, alpha1, alpha2, a, c1, c2, b1, b2)
        
        # Registra solo se i valori sono ragionevoli
        if q1 < 10 and q2 < 10:
            alpha1_plot.append(alpha1)
            bifurcation_q1.append(q1)
            bifurcation_q2.append(q2)

# --- 4. Plot del Risultato (Blu e Rosso) ---
plt.figure(figsize=(10, 7))

# Plot q1 (Blu)
plt.plot(alpha1_plot, bifurcation_q1, 'b.', markersize=1.0, label=r'$q_1$ (Azienda 1)')

# Plot q2 (Rosso)
plt.plot(alpha1_plot, bifurcation_q2, 'r.', markersize=1.0, label=r'$q_2$ (Azienda 2)')

# Aggiunta di etichette e titolo
plt.xlabel(r'$\alpha_1$ (Velocità di aggiustamento)', fontsize=12)
plt.ylabel(r'$q_1, q_2$ (Output di Equilibrio)', fontsize=12)
plt.title(f'Diagramma di Biforcazione (Scenario Neimark-Sacker: $\\alpha_2={alpha2}, b_1={b1}, b_2={b2}$)', fontsize=13)
plt.legend(markerscale=5)
plt.grid(True, alpha=0.3)

# Impostazioni limiti per replicare la vista originale
plt.xlim(0, 0.4)
plt.ylim(0.2, 4.2)

# Mostra il grafico
plt.tight_layout()
plt.show()