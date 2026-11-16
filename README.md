# Condensación de Bose–Einstein: Caja 3D vs. Potencial Armónico 3D

Simulación computacional en Python para el **Miniproyecto #2 de Física Estadística (0302470)**, Instituto de Física – Universidad de Antioquia.

El proyecto estudia la condensación de Bose–Einstein (BEC) de un gas ideal de $N$ bosones ($^{87}\mathrm{Rb}$) en dos geometrías tridimensionales: una **caja cúbica** ($L = L_0/\alpha$) y un **potencial armónico isotrópico** ($\omega = \alpha\omega_0$). Todas las simulaciones trabajan directamente sobre el **espectro cuántico discreto** de una partícula mediante tres métodos independientes (gran canónico exacto, canónico exacto por recursión y Monte Carlo canónico bosónico), usando las expresiones del límite termodinámico únicamente como referencia comparativa.

---

## Estructura del repositorio

```text
.
├── bec_caja3d.py                 # Simulación y análisis completo para la caja cúbica 3D
├── bec_armonico3d.py             # Simulación y análisis completo para el potencial armónico 3D
├── comparativa_caja_armonico.py  # Análisis comparativo entre ambos modelos
├── docs/
│   └── teoria_y_simulacion.md    # Desarrollo teórico completo y explicación computacional
├── requirements.txt              # Dependencias mínimas (numpy, scipy, matplotlib)
└── resultados/                   # Generado al ejecutar: gráficas (.png), tablas (.csv) y metadatos (.json)
    ├── caja/
    ├── armonico/
    └── comparativa/
```

---

## Requisitos e instalación

Probado en Python 3.13 (compatible con Python $\ge 3.10$). Instalar dependencias:

```bash
pip install -r requirements.txt
```

---

## Ejecución y reproducibilidad

Los tres scripts comparten semilla por defecto (`--semilla 20261116`), aceptan el modo `--rapido` (prueba de ~15–30 s cada uno) y el modo completo (mayor $N$, mayor estadística de Monte Carlo):

```bash
# 1. Caja cúbica 3D
python bec_caja3d.py              # corrida completa
python bec_caja3d.py --rapido     # prueba rápida

# 2. Potencial armónico 3D (importa el motor numérico de bec_caja3d.py)
python bec_armonico3d.py
python bec_armonico3d.py --rapido

# 3. Comparativa entre ambos modelos (importa ambos módulos)
python comparativa_caja_armonico.py
python comparativa_caja_armonico.py --rapido
```

Opciones adicionales disponibles en los scripts:
- `--semilla <int>`: cambia la semilla del generador `numpy.random.default_rng`.
- `--salida <ruta>`: directorio personalizado donde guardar figuras, CSV y JSON.

---

## Parámetros físicos de referencia

Calibrados para $^{87}\mathrm{Rb}$ ($m = 86.909\,\mathrm{u}$) con $\alpha = 1$:

| Modelo | Parámetro base ($\alpha = 1$) | Escala energética ($\alpha$) | $T_c^\infty$ ($N=1000, \alpha=1$) |
|---|---|---|---|
| **Caja cúbica 3D** ($L = L_0/\alpha$) | $L_0 = 10.0\,\mu\mathrm{m}$ | $\varepsilon_1(\alpha)/k_B = 0.2754\,\mathrm{nK}\cdot\alpha^2$ | $18.489\,\mathrm{nK}$ |
| **Potencial armónico 3D** ($\omega = \alpha\omega_0$) | $\nu_0 = 41.0\,\mathrm{Hz}$ | $\hbar\omega(\alpha)/k_B = 1.9677\,\mathrm{nK}\cdot\alpha$ | $18.506\,\mathrm{nK}$ |

Cada corrida guarda todos los parámetros exactos empleados y el tiempo de ejecución en `parametros.json` (o `resumen_comparativo.json`).

---

## Descripción de los resultados generados

### `resultados/caja/` (`bec_caja3d.py`)
- `fig01_ocupaciones.png`: distribución de ocupaciones $\langle n(\varepsilon)\rangle$ (GC vs. MC) y población de los 10 niveles más bajos.
- `fig02_fraccion_condensada_mu.png`: $\langle N_0\rangle/N$ y $\mu(T)$ (GC, canónico exacto, MC bosones vs. partículas distinguibles MB, teoría $1-t^{3/2}$).
- `fig03_capacidad_calorifica.png`: cúspide continua de $C_V/Nk_B$ en $T_c$ ($\approx 1.926$).
- `fig04_tamano_finito.png`: corrimiento positivo de $T_c(N)$ ($\propto +N^{-1/3}$) y convergencia con $N$.
- `fig05_condiciones_frontera.png`: espectro y condensación con condiciones periódicas frente a paredes duras (Dirichlet).
- `fig06_parametro_alpha.png`: compresión isotérmica con $\alpha$, colapso en $T/\alpha^2$ y mapa $(\alpha, T)$ con isentrópicas paralelas a $T_c(\alpha)$.
- `fig07_isotermas_PV.png`: isoterma $P\lambda_T^3/k_BT$ vs. $v/\lambda_T^3$ al variar $\alpha$.
- `fig08_rampas_alpha_mc.png`: histéresis en rampas lentas y rápidas de $\alpha$ con Monte Carlo.
- `fig09_fluctuaciones.png`: distribución $P(N_0)$ y $\Delta N_0(T)$ (canónico exacto, MC y gran canónico).
- `fig10_pregunta_propia_fluctuaciones.png`: escalamiento anómalo $\langle \delta N_0^2\rangle \propto N^{4/3}$ en la caja 3D.
- Archivos CSV: `mc_bosones.csv`, `gc_N*.csv`, `tamano_finito.csv`, `fluctuaciones_vs_N.csv`.

### `resultados/armonico/` (`bec_armonico3d.py`)
- `fig01`–`fig04`: ocupaciones, fracción condensada ($1-t^3$), salto discontinuo de $C/Nk_B$ ($10.80\to 4.23$) y corrimiento negativo de tamaño finito ($\propto -0.727\,N^{-1/3}$).
- `fig05_perfiles_espaciales.png`: perfiles radiales cuánticos $n(r)$ (GC y MC con autofunciones de Hermite) mostrando la estructura bimodal por debajo de $T_c$, y convergencia de la densidad central en el espacio de fases $\mathcal{D} = n_{\mathrm{térm}}(\mathbf{0})\lambda_T^3 \to \zeta(3/2)$.
- `fig06_parametro_alpha.png`: compresión isotérmica ($\alpha_c \propto T$), colapso en $T/\alpha$ e isentrópicas en $(\alpha, T)$.
- `fig07_isotermas_PV_armonico.png`: isoterma en variables conjugadas armónicas ($\mathcal{V}=\omega^{-3}$, $\mathcal{P}_{\mathrm{térm}}=\omega^3 U/3 \to \zeta(4)$).
- `fig08_rampas_alpha_mc.png`, `fig09_fluctuaciones.png`, `fig10_pregunta_propia_fluctuaciones.png`: rampas dinámicas y confirmación de fluctuaciones **normales** $\langle \delta N_0^2\rangle \propto N^1$ en el potencial armónico.
- Archivos CSV: `mc_bosones.csv`, `gc_N*.csv`, `tamano_finito.csv`, `perfiles_espaciales.csv`, `fluctuaciones_vs_N.csv`.

### `resultados/comparativa/` (`comparativa_caja_armonico.py`)
- `comp01_densidad_estados_y_fraccion.png`: comparación de espectros acumulados ($\varepsilon^{3/2}$ vs. $\varepsilon^3$), $N_0/N$ y ajuste log-log de exponentes térmicos.
- `comp02_calor_especifico_y_entropia.png`: cúspide vs. salto en $C/Nk_B$ y entropía por partícula $S/Nk_B$.
- `comp03_espacio_fases_y_saturacion_N.png`: criterio unificador $\mathcal{D} \to \zeta(3/2)$ y condensación aumentando $N$ a $T=18.5\,\mathrm{nK}$ fija.
- `comp04_parametro_alpha_comparativa.png`: comparación de $\alpha_c(T, N)$, escalamientos $T^{1/2}$ vs. $T^1$, y condensación adiabática al deformar la geometría (caja $\to$ trampa) a $S/Nk_B$ fijo.
- `comp05_convergencia_tamano_finito.png`: signos opuestos del corrimiento de $T_c(N)$ y convergencia en $T_c^\infty$.
- `comp06_pregunta_propia_fluctuaciones.png`: contraste directo de $\langle \delta N_0^2\rangle$ ($\propto N^{4/3}$ en caja vs. $\propto N^1$ en trampa vs. $\propto N^2$ en gran canónico).
- `resumen_comparativo.csv` y `resumen_comparativo.json`: tabla resumen con todos los exponentes y valores críticos numéricos frente a la teoría.

---

## Fundamento teórico detallado

Consultar [docs/teoria_y_simulacion.md](docs/teoria_y_simulacion.md) para la deducción completa de cada ecuación, el algoritmo de Metropolis–Hastings bosónico, la reconstrucción espacial en la trampa armónica y el análisis de las preguntas propias.
