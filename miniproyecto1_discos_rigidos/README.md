# Miniproyecto #1 — Técnicas de Muestreo y Simulación de Discos Rígidos 2D

Notebook computacional ([Miniproyecto1.ipynb](Miniproyecto1.ipynb)) desarrollado para el curso de **Física Estadística (0302470)**, Instituto de Física – Universidad de Antioquia (basado en la guía del profesor Johans Restrepo Cárdenas).

## Contenido

1. **Muestreo directo por rechazo (`direct_disks_box`):** análisis de la caída exponencial de la tasa de aceptación al aumentar la densidad o el número de discos rígidos en una caja 2D.
2. **Muestreo por Cadenas de Markov (MCMC):** algoritmo de Metropolis sobre discos rígidos, estudio de equilibrio, tamaño de paso óptimo y distribuciones espaciales.
3. **Dinámica Molecular por Eventos:** simulación determinista basada en tiempos de colisión disco–disco y disco–pared, histogramas de posiciones según densidad y verificación de ergodicidad frente al muestreo MCMC.

## Ejecución

Desde la raíz del repositorio (con `jupyter` instalado):

```bash
jupyter notebook miniproyecto1_discos_rigidos/Miniproyecto1.ipynb
```
