#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 29 18:17:24 2025

@author: alberto
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from matplotlib.animation import FuncAnimation

# 1. Definizione del sistema (Attrattore di Halvorsen)
def dS_dt(S, t, a):
    x, y, z = S
    # Le equazioni fornite nel prompt
    dx = -a*x - 4*y - 4*z - y**2
    dy = -a*y - 4*z - 4*x - z**2
    dz = -a*z - 4*x - 4*y - x**2
    return [dx, dy, dz]

# 2. Parametri e Condizioni Iniziali
# Per ottenere il comportamento caotico tipico di questo sistema, usiamo a = 1.4
a = 1.4

# Condizioni iniziali (possono essere variate, ma queste funzionano bene)
x_0, y_0, z_0 = -5., 0., 0.
S_0 = (x_0, y_0, z_0)

# 3. Configurazione Temporale
t = np.linspace(0, 50, 100_000)

# 4. Risoluzione equazioni differenziali
sol = odeint(dS_dt, S_0, t, args=(a,))

sol_T = sol.T
x = sol_T[0]
y = sol_T[1]
z = sol_T[2]

# PLOT STATICO 3D 
fig_3d_static = plt.figure(4)
ax_3d_static = fig_3d_static.add_subplot(111, projection='3d')
ax_3d_static.plot(x, y, z, 'purple', lw=0.5, alpha=0.7)
ax_3d_static.set_xlabel("$x(t)$")
ax_3d_static.set_ylabel("$y(t)$")
ax_3d_static.set_zlabel("$z(t)$")
ax_3d_static.set_title(f"Attrattore di Halvorsen (statico) a={a}")
ax_3d_static.view_init(elev=25, azim=45)

# ANIMAZIONE 3D 

# Imposta la figura e gli assi per l'animazione 3D
fig_anim_3d = plt.figure(5, figsize=(10, 8))
ax_anim_3d = fig_anim_3d.add_subplot(111, projection='3d')

ax_anim_3d.set_xlabel("$x(t)$")
ax_anim_3d.set_ylabel("$y(t)$")
ax_anim_3d.set_zlabel("$z(t)$")
ax_anim_3d.set_title("Animazione 3D - Attrattore di Halvorsen")

# Imposta i limiti degli assi dinamicamente in base ai dati calcolati
# Aggiungiamo un margine (+/- 1) per non toccare i bordi
ax_anim_3d.set_xlim(np.min(x) - 1, np.max(x) + 1)
ax_anim_3d.set_ylim(np.min(y) - 1, np.max(y) + 1)
ax_anim_3d.set_zlim(np.min(z) - 1, np.max(z) + 1)

# Imposta la vista iniziale
ax_anim_3d.view_init(elev=25, azim=45)

# Crea gli oggetti 'linea' e 'punto' 3D
line_3d, = ax_anim_3d.plot([], [], [], color='darkblue', lw=0.8)
point_3d, = ax_anim_3d.plot([], [], [], 'ro', markersize=4)

# Coda sfumata (ultimi N punti in colore diverso)
tail_length = 800
line_tail, = ax_anim_3d.plot([], [], [], color='cyan', lw=1.5, alpha=0.8)

# Parametri dell'animazione
total_points = len(x)
num_frames = 600 # Numero di frame totale
step = max(1, total_points // num_frames)

# Funzione di inizializzazione
def init_3d():
    line_3d.set_data([], [])
    line_3d.set_3d_properties([])
    point_3d.set_data([], [])
    point_3d.set_3d_properties([])
    line_tail.set_data([], [])
    line_tail.set_3d_properties([])
    return line_3d, point_3d, line_tail

# Funzione di aggiornamento
def animate_3d(i):
    # Calcola l'indice finale dei dati per questo fotogramma
    i_data_end = min((i + 1) * step, total_points)
    
    # Prendi i dati per la linea completa (traccia storica)
    x_line = x[0:i_data_end]
    y_line = y[0:i_data_end]
    z_line = z[0:i_data_end]
    
    # Aggiorna la linea principale (quella più vecchia/statica)
    line_3d.set_data(x_line, y_line)
    line_3d.set_3d_properties(z_line)
    
    # Aggiorna il punto e la coda
    if len(x_line) > 0:
        # Punto corrente (testa)
        point_3d.set_data([x_line[-1]], [y_line[-1]])
        point_3d.set_3d_properties([z_line[-1]])
        
        # Coda (scia recente)
        tail_start = max(0, i_data_end - tail_length)
        x_tail = x[tail_start:i_data_end]
        y_tail = y[tail_start:i_data_end]
        z_tail = z[tail_start:i_data_end]
        
        line_tail.set_data(x_tail, y_tail)
        line_tail.set_3d_properties(z_tail)
        
    # Rotazione opzionale della vista per dare effetto 3D
    #ax_anim_3d.view_init(elev=25, azim=45 + i/2)
    
    return line_3d, point_3d, line_tail

# Crea l'animazione
ani_3d = FuncAnimation(
    fig_anim_3d, 
    animate_3d, 
    init_func=init_3d,
    frames=num_frames, 
    interval=20,  
    blit=False,   
    repeat=True
)

plt.show()