#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 23:37:24 2025

@author: alberto
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from matplotlib.animation import FuncAnimation



def dS_dt(S, t, s, r, b):
    x, y, z = S
    return [s*(y - x), r*x - y - x*z, x*y - b*z]

x_0, y_0, z_0 = 0., 1., 1.05
S_0 = (x_0, y_0, z_0)

t = np.linspace(0, 50, 100_000)
s, r, b = 10.0, 28, 8/3

sol = odeint(dS_dt, S_0, t, args=(s, r, b))

sol_T = sol.T
x = sol_T[0]
y = sol_T[1]
z = sol_T[2]

dx_dt_array = s*(y - x)
dy_dt_array = r*x - y - x*z
dz_dt_array = x*y - b*z

#  Plot  2D 

"""
# plot diagramma di fase (x, dx/dt)
plt.figure(1)
plt.plot(x, dx_dt_array, color='r')
plt.xlabel("$x(t)$")
plt.ylabel("$\dot{x}(t)$")
plt.title("Diagramma di fase (statico) $x$ vs $\dot{x}$")
plt.grid(True)

# plot diagramma di fase (y, dy/dt)
plt.figure(2)
plt.plot(y, dy_dt_array, color='g')
plt.xlabel("$y(t)$")
plt.ylabel("$\dot{y}(t)$")
plt.title("Diagramma di fase (statico) $y$ vs $\dot{y}$")
plt.grid(True)

# plot diagramma di fase (z, dz/dt)
plt.figure(3)
plt.plot(z, dz_dt_array, color='b')
plt.xlabel("$z(t)$")
plt.ylabel("$\dot{z}(t)$")
plt.title("Diagramma di fase (statico) $z$ vs $\dot{z}$")
plt.grid(True)
"""
#  Plot statico 3D
fig_3d_static = plt.figure(4)
ax_3d_static = fig_3d_static.add_subplot(111, projection='3d')
ax_3d_static.plot(x, y, z, 'purple', lw=0.5, alpha=0.7)
ax_3d_static.set_xlabel("$x(t)$")
ax_3d_static.set_ylabel("$y(t)$")
ax_3d_static.set_zlabel("$z(t)$")
ax_3d_static.set_title("Attrattore di Lorenz (statico)")
ax_3d_static.view_init(elev=20, azim=45)

#  ANIMAZIONE 3D 

# Imposta la figura e gli assi per l'animazione 3D
fig_anim_3d = plt.figure(5, figsize=(10, 8))
ax_anim_3d = fig_anim_3d.add_subplot(111, projection='3d')

ax_anim_3d.set_xlabel("$x(t)$")
ax_anim_3d.set_ylabel("$y(t)$")
ax_anim_3d.set_zlabel("$z(t)$")
ax_anim_3d.set_title("Animazione 3D dell'attrattore di Lorenz")

# Imposta i limiti degli assi
ax_anim_3d.set_xlim(np.min(x) - 2, np.max(x) + 2)
ax_anim_3d.set_ylim(np.min(y) - 2, np.max(y) + 2)
ax_anim_3d.set_zlim(np.min(z) - 2, np.max(z) + 2)

# Imposta la vista iniziale
ax_anim_3d.view_init(elev=20, azim=45)

#  Crea gli oggetti 'linea' e 'punto' 3D
line_3d, = ax_anim_3d.plot([], [], [], color='purple', lw=0.8)
point_3d, = ax_anim_3d.plot([], [], [], 'ro', markersize=6)

# Opzionale: aggiungi una "coda" sfumata (ultimi N punti in colore diverso)
tail_length = 500
line_tail, = ax_anim_3d.plot([], [], [], color='magenta', lw=1.5, alpha=0.8)

# Parametri dell'animazione
total_points = len(x)
num_frames = 500
step = max(1, total_points // num_frames)

# Variabile per la rotazione automatica (opzionale)
rotate = True  # Imposta False se non vuoi la rotazione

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
    
    # Prendi i dati per la linea completa (dall'inizio fino al punto corrente)
    x_line = x[0:i_data_end]
    y_line = y[0:i_data_end]
    z_line = z[0:i_data_end]
    
    # Aggiorna la linea principale
    line_3d.set_data(x_line, y_line)
    line_3d.set_3d_properties(z_line)
    
    # Aggiorna il punto e la coda
    if len(x_line) > 0:
        # Punto corrente
        point_3d.set_data([x_line[-1]], [y_line[-1]])
        point_3d.set_3d_properties([z_line[-1]])
        
        # Coda (ultimi N punti)
        tail_start = max(0, i_data_end - tail_length)
        x_tail = x[tail_start:i_data_end]
        y_tail = y[tail_start:i_data_end]
        z_tail = z[tail_start:i_data_end]
        
        line_tail.set_data(x_tail, y_tail)
        line_tail.set_3d_properties(z_tail)
    
    
    
    return line_3d, point_3d, line_tail

# Crea l'animazione
ani_3d = FuncAnimation(
    fig_anim_3d, 
    animate_3d, 
    init_func=init_3d,
    frames=num_frames, 
    interval=10,  
    blit=False,   
    repeat=True
)

plt.show()