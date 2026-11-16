#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
===============================================================================
 bec_caja3d.py
 Condensación de Bose-Einstein de un gas ideal de bosones en una CAJA CÚBICA 3D
-------------------------------------------------------------------------------
 Miniproyecto 2 - Física Estadística (Instituto de Física, UdeA)

 MODELO
   N bosones idénticos, sin interacción, en una caja cúbica de lado
                         L = L0 / alpha                (alpha = parámetro de control)
   Niveles de una partícula (k = vector de onda):
     * condiciones periódicas : eps = (hbar^2/2m)(2 pi/L)^2 (nx^2+ny^2+nz^2), n_i en Z
     * paredes duras (Dirichlet): eps = (hbar^2 pi^2/2mL^2)(nx^2+ny^2+nz^2), n_i >= 1
   Unidad de energía: eps1(alpha) = hbar^2 pi^2 / (2 m L^2) = alpha^2 * eps1(1).
   Temperatura adimensional: tau = k_B T / eps1(alpha).

 IDEA CENTRAL
   NO se usan las fórmulas del límite termodinámico para "resolver" el problema.
   Se construye el espectro discreto EXACTO (niveles + degeneraciones) y sobre
   él se aplican tres métodos independientes:
     A) Gran canónico exacto  : se resuelve mu de  sum_l g_l/(e^{(e_l-mu)/tau}-1) = N
     B) Canónico exacto       : recursión  Z_N = (1/N) sum_k Z_1(k beta) Z_{N-k}
     C) Monte Carlo canónico  : Metropolis sobre números de ocupación de N bosones
                                (o de partículas distinguibles, para contrastar).
   La condensación aparece (o no) como RESULTADO; las fórmulas teóricas
   (Tc, 1-(T/Tc)^{3/2}, Cv, ...) solo se usan para comparar.

 PREGUNTAS QUE SE EXPLORAN
   * ¿Cómo cambia la distribución de ocupaciones al bajar T?  (fig01)
   * N0/N(T), mu(T), Cv(T); ¿se identifica Tc?                  (fig02, fig03)
   * Dependencia con N y efectos de tamaño finito              (fig04)
   * Condiciones de frontera periódicas vs. paredes duras       (fig05, secundario)
   * Parámetro alpha: ¿comprimir = enfriar? ¿compresión adiabática?  (fig06-fig08)
   * Pregunta propia: fluctuaciones del condensado, ¿~N^{4/3}?  (fig09, fig10)

 USO
   python bec_caja3d.py            # corrida completa (~3-5 min)
   python bec_caja3d.py --rapido   # prueba rápida (~1 min)
   Opciones: --semilla S  --salida DIR

 SALIDAS: resultados/caja/*.png, *.csv y parametros.json
===============================================================================
"""
import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.signal import fftconvolve
from scipy.special import gamma, xlogy, zeta

try:  # consola de Windows: permitir tildes y símbolos
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*IntegrationWarning.*")

# =============================================================================
# 1. CONSTANTES FÍSICAS Y PARÁMETROS
# =============================================================================
HBAR = 1.054571817e-34      # J s
KB = 1.380649e-23           # J/K
UMA = 1.66053906660e-27     # kg
ZETA32, ZETA52 = zeta(1.5), zeta(2.5)
# Suma de Epstein de la red cúbica: Z3(s) = sum'_{n en Z^3} |n|^{-2s}
#   Z3(1) = -8.91363 (continuación analítica; Ziff, Uhlenbeck y Kac 1977)
#   Z3(2) = 16.5323  (se recalcula numéricamente en el script)
Z3_1 = -8.91363

PARAMS = dict(
    masa_uma=86.909180527,      # 87Rb
    L0_m=10e-6,                 # lado de la caja de referencia (alpha = 1)
    cf="periodica",             # condiciones de frontera principales
    N_gc=[100, 1000, 10000, 100000],
    N_mc=500,                   # partículas en el Monte Carlo
    t_mc=[0.10, 1.80, 18],      # (t_min, t_max, n) con t = T/Tc_inf
    barridos_term=500,          # barridos de termalización (1 barrido = N intentos)
    barridos_med=2500,          # barridos de medición
    barridos_mb=1200,           # barridos para el gas de partículas distinguibles
    N_alpha=1000,
    T_alpha_nK=[10.0, 20.0, 40.0],
    alpha_rango=[0.3, 3.0],
    N_fs=[100, 215, 464, 1000, 2154, 4642, 10000, 21544, 46416, 100000, 215443, 464159, 1000000],
    N_fluct=[100, 200, 400, 800, 1600, 3200, 6400],
    t_fluct=0.5,
    N_rampa=300,
    rampa_T_rel=0.8,            # T de la rampa = 0.8 Tc(alpha=1, N_rampa)
    rampa_alpha=[0.6, 2.0],
    rampa_barridos_lenta=2000,  # barridos por tramo (compresión y expansión)
    rampa_barridos_rapida=60,
    rampa_replicas=12,
    semilla=20261116,
)

PARAMS_RAPIDO = dict(
    N_gc=[100, 1000, 10000],
    N_mc=200, t_mc=[0.10, 1.80, 10],
    barridos_term=200, barridos_med=600, barridos_mb=300,
    N_fs=[100, 316, 1000, 3162, 10000, 31623, 100000],
    N_fluct=[100, 200, 400, 800, 1600],
    N_rampa=150, rampa_barridos_lenta=400, rampa_barridos_rapida=30, rampa_replicas=6,
)


def masa():
    return PARAMS["masa_uma"] * UMA


def eps1_nK(alpha=1.0):
    """Unidad de energía eps1 = hbar^2 pi^2/(2 m L^2) en nK, con L = L0/alpha."""
    L = PARAMS["L0_m"] / alpha
    return HBAR**2 * np.pi**2 / (2.0 * masa() * L**2) / KB * 1e9


def tau_c_inf(N):
    """Tc del límite termodinámico en unidades de eps1 (igual para ambas CF):
       k_B Tc = (2 pi hbar^2/m)(n/zeta(3/2))^{2/3}  =>  tau_c = (4/pi)(N/zeta(3/2))^{2/3}."""
    return (4.0 / np.pi) * (np.asarray(N, float) / ZETA32) ** (2.0 / 3.0)


# =============================================================================
# 2. ESPECTRO DISCRETO DE UNA PARTÍCULA
# =============================================================================
def espectro_caja(e_max, cf="periodica"):
    """Niveles de energía (relativos al fundamental) y degeneraciones de la caja.

    La degeneración g(s) del valor s = nx^2+ny^2+nz^2 se obtiene como la triple
    convolución del indicador 1D a(s) = #{n : n^2 = s} (vía FFT): es el número de
    formas de escribir s como suma de tres cuadrados.

    Devuelve e (unidades eps1, e[0] = 0), g, y la energía absoluta del fundamental.
    """
    if cf == "periodica":
        s_max = int(np.ceil(e_max / 4.0)) + 1
        k = np.arange(-int(np.sqrt(s_max)) - 1, int(np.sqrt(s_max)) + 2)
        fac = 4.0
    elif cf == "dirichlet":
        s_max = int(np.ceil(e_max)) + 4
        k = np.arange(1, int(np.sqrt(s_max)) + 2)
        fac = 1.0
    else:
        raise ValueError("cf debe ser 'periodica' o 'dirichlet'")
    s1 = k**2
    a = np.bincount(s1[s1 <= s_max], minlength=s_max + 1).astype(float)
    g_s = np.rint(fftconvolve(fftconvolve(a, a), a)[: s_max + 1])
    s = np.nonzero(g_s > 0.5)[0]
    e_abs = fac * s.astype(float)
    return e_abs - e_abs[0], g_s[s], e_abs[0]


# =============================================================================
# 3. MÉTODO A: GRAN CANÓNICO EXACTO SOBRE EL ESPECTRO DISCRETO
# =============================================================================
def resolver_x_gc(N, tau, e, g, corte=50.0):
    """Encuentra x = (eps0 - mu)/k_B T > 0 tal que sum_l g_l n_l = N, con
    n_l = 1/(exp(e_l/tau + x) - 1). Se busca y = ln x (bisección/Brent)."""
    m = e <= corte * tau
    a, gg = e[m] / tau, g[m]

    def f(y):
        return np.sum(gg / np.expm1(a + np.exp(y))) - N

    return np.exp(brentq(f, -90.0, 40.0, xtol=1e-13, maxiter=500))


def gc_barrido(N, taus, e, g, corte=50.0):
    """Observables gran canónicos para cada tau: N0, mu, U, S, C (= dU/dT)."""
    taus = np.asarray(taus, float)
    r = {k: np.empty(len(taus)) for k in ("x", "N0", "U", "S")}
    for i, tau in enumerate(taus):
        x = resolver_x_gc(N, tau, e, g, corte)
        m = e <= corte * tau
        n = 1.0 / np.expm1(e[m] / tau + x)             # ocupación por estado
        r["x"][i] = x
        r["N0"][i] = n[0]
        r["U"][i] = np.sum(g[m] * e[m] * n)             # energía (sobre el fundamental)
        r["S"][i] = np.sum(g[m] * ((1 + n) * np.log1p(n) - xlogy(n, n)))  # S/k_B
    r["C"] = np.gradient(r["U"], taus) if len(taus) > 1 else np.full_like(taus, np.nan)  # C/k_B
    r["mu"] = -r["x"] * taus                            # mu - eps0 (unid. eps1)
    r["tau"] = taus
    return r


def gc_ocupaciones(N, tau, e, g, corte=50.0):
    """Ocupación media por estado de cada nivel (gran canónico)."""
    x = resolver_x_gc(N, tau, e, g, corte)
    return 1.0 / np.expm1(e / tau + x), x


def tau_c_finito(N, e, g, tau_est=None):
    """Tc de tamaño finito: la T a la cual los estados EXCITADOS, con mu = eps0,
    pueden alojar exactamente N partículas (criterio de saturación)."""
    def f(tau):
        m = (e > 0) & (e <= 60 * tau)
        return np.sum(g[m] / np.expm1(e[m] / tau)) - N
    t0 = tau_c_inf(N) if tau_est is None else tau_est
    return brentq(f, 0.2 * t0, 4.0 * t0, xtol=1e-12)


def fluct_demonio(tau, e, g):
    """Aproximación de 'demonio de Maxwell' para T < Tc (canónico):
    <dN0^2> ~ sum_{l>=1} g_l n_l (n_l + 1), con n_l = 1/(e^{e_l/tau} - 1)."""
    m = (e > 0) & (e <= 60 * tau)
    n = 1.0 / np.expm1(e[m] / tau)
    return np.sum(g[m] * n * (n + 1))


# =============================================================================
# 4. MÉTODO B: CANÓNICO EXACTO (RECURSIÓN)
# =============================================================================
def _log_Z1(N, tau, e, g, corte=60.0):
    """ln Z_1(k beta) para k = 1..N (función de partición de una partícula)."""
    assert abs(g[0] - 1) < 1e-12 and e[0] == 0.0
    m = (e > 0) & (e <= corte * tau)
    a, gg = e[m] / tau, g[m]
    Z1 = np.ones(N)
    k0, bloque = 0, 256
    while k0 < N:
        k = np.arange(k0 + 1, min(k0 + bloque, N) + 1)
        extra = np.exp(-np.outer(k, a)) @ gg
        Z1[k - 1] += extra
        if extra[-1] < 1e-18:
            break
        k0 += bloque
    return np.log(Z1)


def _log_Z_rec(N, lz1):
    """ln Z_n para n = 0..N:  Z_n = (1/n) sum_{k=1}^n Z_1(k beta) Z_{n-k}.
    Todos los términos son positivos => recursión estable (en escala log)."""
    lz = np.zeros(N + 1)
    for n in range(1, N + 1):
        t = lz1[:n] + lz[n - 1::-1]
        mx = t.max()
        lz[n] = mx + np.log(np.exp(t - mx).sum()) - np.log(n)
    return lz


def canonico_exacto(N, tau, e, g, solo_lnZ=False):
    """Ensamble canónico exacto. Usa P(N0 >= k) = Z_{N-k}/Z_N (con eps0 = 0)."""
    lz = _log_Z_rec(N, _log_Z1(N, tau, e, g))
    if solo_lnZ:
        return dict(lnZ=lz[N])
    k = np.arange(1, N + 1)
    Pge = np.zeros(N + 2)
    Pge[: N + 1] = np.exp(lz[N - np.arange(N + 1)] - lz[N])   # P(N0 >= k), k=0..N
    N0 = Pge[1 : N + 1].sum()
    N0sq = ((2 * k - 1) * Pge[1 : N + 1]).sum()
    return dict(lnZ=lz[N], N0=N0, var=N0sq - N0**2, P=Pge[: N + 1] - Pge[1:])


def canonico_barrido(N, taus, e, g, h=2e-3):
    """N0, var(N0), U, C y S canónicos; U y C por diferencias finitas de ln Z_N."""
    taus = np.asarray(taus, float)
    r = {k: np.empty(len(taus)) for k in ("N0", "var", "U", "C", "S")}
    for i, tau in enumerate(taus):
        c0 = canonico_exacto(N, tau, e, g)
        fm = canonico_exacto(N, tau * (1 - h), e, g, True)["lnZ"]
        fp = canonico_exacto(N, tau * (1 + h), e, g, True)["lnZ"]
        d1 = (fp - fm) / (2 * h * tau)
        d2 = (fp - 2 * c0["lnZ"] + fm) / (h * tau) ** 2
        r["N0"][i], r["var"][i] = c0["N0"], c0["var"]
        r["U"][i] = tau**2 * d1
        r["C"][i] = 2 * tau * d1 + tau**2 * d2
        r["S"][i] = c0["lnZ"] + r["U"][i] / tau
    r["tau"] = taus
    return r


# =============================================================================
# 5. MÉTODO C: MONTE CARLO CANÓNICO (METROPOLIS SOBRE OCUPACIONES)
# =============================================================================
def mc_canonico(N, tau_sched, e, g, rng, estadistica="bose", corte=20.0,
                barrido_occ=0, propuesta="uniforme"):
    """Metropolis-Hastings para N partículas distribuidas en niveles {e_l, g_l}.

    tau_sched: arreglo (n_barridos, R) con la temperatura de cada una de las R
    cadenas en cada barrido (permite T fija o protocolos dependientes del tiempo).
    Todas las cadenas avanzan simultáneamente (vectorizado con NumPy).

    Movimiento: se escoge una partícula al azar (nivel i, prob. n_i/N) y un nivel
    destino j con probabilidad q(j) entre los L_r niveles con e <= corte*tau_max:
      * propuesta="uniforme": q(j) = 1/L_r (útil también en rampas dinámicas).
      * propuesta="termica" : q(0) = 0.25, q(j>0) prop. g_j e^{-e_j/tau}
        (muestreo por importancia de Metropolis-Hastings; cancela el factor de
        Boltzmann en niveles excitados y reduce drásticamente la autocorrelación).
    Balance detallado con peso de Bose W = prod_l C(n_l+g_l-1, n_l) e^{-beta n_l e_l}:
        A_bose = min{1, e^{-beta (e_j - e_i)} (n_j + g_j)/(n_i + g_i - 1) * q(i)/q(j)}
    Para partículas distinguibles (Maxwell-Boltzmann):
        A_MB   = min{1, e^{-beta (e_j - e_i)} (g_j/g_i) * q(i)/q(j)}
    """
    tau_sched = np.atleast_2d(np.asarray(tau_sched, float))
    nb, R = tau_sched.shape
    L_r = np.clip(np.searchsorted(e, corte * tau_sched.max(axis=0), side="right"), 2, len(e))
    Lmax = int(L_r.max())
    ee, gg = e[:Lmax], g[:Lmax].astype(float)
    filas = np.arange(R)
    termica = propuesta == "termica"
    if termica:
        if not np.allclose(tau_sched, tau_sched[0]):
            raise ValueError("propuesta='termica' requiere tau constante en cada cadena.")
        q = np.zeros((R, Lmax))
        for r_ in range(R):
            Lr = int(L_r[r_])
            w_r = gg[1:Lr] * np.exp(-ee[1:Lr] / tau_sched[0, r_])
            q[r_, 0] = 0.25
            q[r_, 1:Lr] = 0.75 * w_r / w_r.sum()
        cdf = np.cumsum(q, axis=1)
        cdf[:, -1] = 1.0
    part = (rng.random((R, N)) * L_r[:, None]).astype(np.int64)   # arranque "caliente"
    occ = np.zeros((R, Lmax), dtype=np.int64)
    for r_ in range(R):
        occ[r_] = np.bincount(part[r_], minlength=Lmax)
    E = (occ * ee).sum(axis=1).astype(float)
    N0_t, E_t = np.empty((nb, R)), np.empty((nb, R))
    occ_sum, n_occ, acept = np.zeros((R, Lmax)), 0, np.zeros(R)
    bose = estadistica == "bose"
    for b in range(nb):
        beta = 1.0 / tau_sched[b]
        P = rng.integers(0, N, size=(N, R))
        if termica:
            U1 = rng.random((N, R))
            J = np.empty((N, R), dtype=np.int64)
            for r_ in range(R):
                J[:, r_] = np.minimum(np.searchsorted(cdf[r_], U1[:, r_]), L_r[r_] - 1)
        else:
            J = (rng.random((N, R)) * L_r).astype(np.int64)
        U = rng.random((N, R))
        for s in range(N):
            p, j = P[s], J[s]
            i = part[filas, p]
            de = ee[j] - ee[i]
            boltz = np.exp(np.minimum(-beta * de, 700.0))
            if bose:
                w = boltz * (occ[filas, j] + gg[j]) / (occ[filas, i] + gg[i] - 1.0)
            else:
                w = boltz * gg[j] / gg[i]
            if termica:
                w = w * (q[filas, i] / q[filas, j])
            ac = U[s] < w
            fa, ia, ja = filas[ac], i[ac], j[ac]
            occ[fa, ia] -= 1
            occ[fa, ja] += 1
            part[fa, p[ac]] = ja
            E[fa] += de[ac]
            acept[fa] += ia != ja
        N0_t[b], E_t[b] = occ[:, 0], E
        if b >= barrido_occ:
            occ_sum += occ
            n_occ += 1
    return dict(N0=N0_t, E=E_t, occ=occ_sum / max(n_occ, 1), e=ee, g=gg, acept=acept / (nb * N))


def media_error(x, nbloques=20):
    """Media y error estándar por bloques (tiene en cuenta autocorrelación)."""
    n = (x.shape[0] // nbloques) * nbloques
    bl = x[:n].reshape(nbloques, -1, *x.shape[1:]).mean(axis=1)
    return x[:n].mean(axis=0), bl.std(axis=0, ddof=1) / np.sqrt(nbloques)


def cv_mc(E, tau, nbloques=20):
    """C/k_B = var(E)/tau^2 (teorema de fluctuación-disipación), con error por bloques."""
    n = (E.shape[0] // nbloques) * nbloques
    bl = E[:n].reshape(nbloques, -1, *E.shape[1:]).var(axis=1) / tau**2
    return E[:n].var(axis=0) / tau**2, bl.std(axis=0, ddof=1) / np.sqrt(nbloques)


# =============================================================================
# 6. TEORÍA DEL LÍMITE TERMODINÁMICO (SOLO PARA COMPARAR)
# =============================================================================
def g_bose(s, z):
    """Funciones de Bose g_s(z) = sum_k z^k/k^s, 0 <= z <= 1."""
    z = np.atleast_1d(np.asarray(z, float))
    out = np.empty_like(z)
    for i, zi in enumerate(z):
        if zi <= 0:
            out[i] = 0.0
        elif zi < 0.5:
            k = np.arange(1, 120)
            out[i] = np.sum(zi**k / k**s)
        elif zi >= 1.0 - 1e-15 and s > 1:
            out[i] = zeta(s)
        else:   # representación integral con x = u^2 (sin singularidades)
            f = lambda u: u ** (2 * s - 1) * zi / (np.exp(u * u) - zi)
            pts = [np.sqrt(max(1.0 - zi, 1e-12))]
            out[i] = 2.0 * quad(f, 0, 12, points=pts, limit=400, epsrel=1e-11)[0] / gamma(s)
    return out


def z_de_t(t, s=1.5):
    """Fugacidad z(T > Tc) a densidad fija: g_s(z) = zeta(s) t^{-s} (caja: s = 3/2)."""
    obj = zeta(s) / t**s
    return brentq(lambda z: g_bose(s, z)[0] - obj, 1e-14, 1 - 1e-15, xtol=1e-15)


def teoria_caja(t):
    """N0/N, mu/kTc, C/Nk, S/Nk del gas ideal homogéneo en el límite termodinámico."""
    t = np.atleast_1d(np.asarray(t, float))
    r = {k: np.empty(len(t)) for k in ("f0", "mu", "C", "S")}
    for i, ti in enumerate(t):
        if ti <= 1.0:
            r["f0"][i] = 1 - ti**1.5
            r["mu"][i] = 0.0
            r["C"][i] = 15 / 4 * ZETA52 / ZETA32 * ti**1.5
            r["S"][i] = 5 / 2 * ZETA52 / ZETA32 * ti**1.5
        else:
            z = z_de_t(ti)
            g12, g32, g52 = g_bose(0.5, z)[0], g_bose(1.5, z)[0], g_bose(2.5, z)[0]
            r["f0"][i] = 0.0
            r["mu"][i] = ti * np.log(z)
            r["C"][i] = 15 / 4 * g52 / g32 - 9 / 4 * g32 / g12
            r["S"][i] = 5 / 2 * g52 / g32 - np.log(z)
    return r


# =============================================================================
# 7. UTILIDADES DE GRÁFICAS
# =============================================================================
def estilo():
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10.5,
        "axes.grid": True, "grid.alpha": 0.3, "axes.titlesize": 11,
        "legend.fontsize": 8.5, "legend.framealpha": 0.85,
    })


def guardar(fig, carpeta, nombre):
    fig.tight_layout()
    ruta = os.path.join(carpeta, nombre)
    fig.savefig(ruta)
    plt.close(fig)
    print(f"   -> {ruta}")


def malla_t(rapido=False):
    k = 1 if not rapido else 3
    return np.unique(np.concatenate([np.linspace(0.02, 0.8, 60 // k),
                                     np.linspace(0.8, 1.2, 121 // k),
                                     np.linspace(1.2, 2.0, 40 // k)]))


def cerca(arr, v):
    return int(np.argmin(np.abs(np.asarray(arr) - v)))


# =============================================================================
# 8. PROGRAMA PRINCIPAL
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="BEC en una caja cúbica 3D")
    ap.add_argument("--rapido", action="store_true", help="corrida corta de prueba")
    ap.add_argument("--semilla", type=int, default=None)
    ap.add_argument("--salida", default=os.path.join("resultados", "caja"))
    args = ap.parse_args()
    if args.rapido:
        PARAMS.update(PARAMS_RAPIDO)
    if args.semilla is not None:
        PARAMS["semilla"] = args.semilla
    out = args.salida
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(PARAMS["semilla"])
    estilo()
    t0 = time.time()
    cf = PARAMS["cf"]
    e1 = eps1_nK(1.0)
    print("=" * 72)
    print(" BEC - gas ideal de bosones en una caja cúbica 3D")
    print(f" 87Rb, L0 = {PARAMS['L0_m']*1e6:.1f} um, eps1(alpha=1)/k_B = {e1:.4f} nK, CF = {cf}")
    for N in (100, 1000, 10000):
        print(f"   N = {N:6d}: Tc_inf(alpha=1) = {tau_c_inf(N)*e1:8.3f} nK")
    print("=" * 72)

    # ------------------------------------------------------------------ A) GC
    print("[A] Gran canónico exacto sobre el espectro discreto ...")
    tg = malla_t(args.rapido)
    GC = {}
    for N in PARAMS["N_gc"]:
        taus = tg * tau_c_inf(N)
        e, g, _ = espectro_caja(55 * taus.max(), cf)
        GC[N] = gc_barrido(N, taus, e, g)
        print(f"   N = {N:7d}: {len(e):7d} niveles, tau_c(N)/tau_inf = "
              f"{tau_c_finito(N, e, g)/tau_c_inf(N):.4f}")
    T_teo = np.linspace(0.01, 2.0, 160)
    TEO = teoria_caja(T_teo)

    # ------------------------------------------------------------ B) canónico
    Nmc = PARAMS["N_mc"]
    print(f"[B] Canónico exacto (recursión), N = {Nmc} ...")
    tcan = np.linspace(0.05, 2.0, 60 if not args.rapido else 25)
    e_mc, g_mc, _ = espectro_caja(60 * 2.0 * tau_c_inf(Nmc), cf)
    CAN = canonico_barrido(Nmc, tcan * tau_c_inf(Nmc), e_mc, g_mc)
    GCmc = gc_barrido(Nmc, tg * tau_c_inf(Nmc), e_mc, g_mc)

    # -------------------------------------------------------------- C) MC
    print(f"[C] Monte Carlo canónico, N = {Nmc} (bosones y distinguibles) ...")
    tmc = np.linspace(*PARAMS["t_mc"][:2], int(PARAMS["t_mc"][2]))
    taus_mc = tmc * tau_c_inf(Nmc)
    nt, nm = PARAMS["barridos_term"], PARAMS["barridos_med"]
    t1 = time.time()
    MC = mc_canonico(Nmc, np.tile(taus_mc, (nt + nm, 1)), e_mc, g_mc, rng, "bose",
                     barrido_occ=nt, propuesta="termica")
    print(f"   bosones: {time.time()-t1:.1f} s, aceptación media {MC['acept'].mean():.2f}")
    N0m, N0e = media_error(MC["N0"][nt:])
    Cm, Ce = cv_mc(MC["E"][nt:], taus_mc)
    t1 = time.time()
    nmb = PARAMS["barridos_mb"]
    MB = mc_canonico(Nmc, np.tile(taus_mc, (nt + nmb, 1)), e_mc, g_mc, rng, "mb",
                     propuesta="termica")
    N0mb, N0mbe = media_error(MB["N0"][nt:])
    print(f"   distinguibles: {time.time()-t1:.1f} s")
    # verificación: MC vs canónico exacto
    can_mc = np.array([canonico_exacto(Nmc, ta, e_mc, g_mc)["N0"] for ta in taus_mc])
    dev = np.abs(N0m - can_mc) / np.maximum(N0e, 1e-9)
    print(f"   chequeo MC vs exacto: |dif|/error mediana = {np.median(dev):.2f}, máx = {dev.max():.2f}")

    # =================================================================== FIG 1
    print("Figuras:")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    sel = [cerca(tmc, v) for v in (1.6, 1.0, 0.7, 0.3)]
    cols = plt.cm.coolwarm(np.linspace(1, 0, len(sel)))
    for c, k in zip(cols, sel):
        tau = taus_mc[k]
        n_gc, _ = gc_ocupaciones(Nmc, tau, e_mc, g_mc)
        m = e_mc <= 12 * tau
        ax[0].semilogy(e_mc[m] / tau, n_gc[m], "-", color=c, lw=1.4,
                       label=f"GC exacto  $T/T_c$={tmc[k]:.2f}")
        Lk = len(MC["e"])
        nmc_state = MC["occ"][k] / MC["g"]
        mm = (MC["e"] <= 12 * tau) & (MC["occ"][k] > 0)
        ax[0].semilogy(MC["e"][mm] / tau, nmc_state[mm], "o", ms=3, color=c, alpha=0.6)
    xx = np.linspace(0.01, 12, 200)
    ax[0].semilogy(xx, np.exp(-xx) * 5, "k:", lw=1, label=r"$\propto e^{-\varepsilon/k_BT}$ (clásico)")
    ax[0].set_xlabel(r"$(\varepsilon-\varepsilon_0)/k_BT$")
    ax[0].set_ylabel(r"ocupación media por estado $\langle n(\varepsilon)\rangle$")
    ax[0].set_title(f"(a) Distribución de Bose-Einstein, N={Nmc} (puntos: Monte Carlo)")
    ax[0].legend()
    ax[0].set_ylim(1e-4, 2 * Nmc)
    # (b) población de los niveles más bajos
    nlev = 10
    ancho = 0.8 / len(sel)
    for q, (c, k) in enumerate(zip(cols, sel)):
        frac = MC["occ"][k][:nlev] / Nmc
        ax[1].bar(np.arange(nlev) + (q - len(sel) / 2 + 0.5) * ancho, frac, ancho, color=c,
                  label=f"$T/T_c$={tmc[k]:.2f}")
    ax[1].set_xticks(range(nlev))
    ax[1].set_xticklabels([f"{e_mc[i]:.0f}\n(g={g_mc[i]:.0f})" for i in range(nlev)], fontsize=8)
    ax[1].set_xlabel(r"nivel: $(\varepsilon-\varepsilon_0)/\varepsilon_1$ y degeneración")
    ax[1].set_ylabel(r"fracción de partículas en el nivel $g_l\langle n_l\rangle/N$")
    ax[1].set_title("(b) Monte Carlo: el estado fundamental se vuelve macroscópico")
    ax[1].set_yscale("log")
    ax[1].legend()
    guardar(fig, out, "fig01_ocupaciones.png")

    # =================================================================== FIG 2
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for N in PARAMS["N_gc"]:
        ax[0].plot(GC[N]["tau"] / tau_c_inf(N), GC[N]["N0"] / N, lw=1.3, label=f"GC exacto N={N}")
    ax[0].plot(tcan, CAN["N0"] / Nmc, "k--", lw=1.2, label=f"canónico exacto N={Nmc}")
    ax[0].errorbar(tmc, N0m / Nmc, N0e / Nmc, fmt="o", ms=4.5, color="crimson", capsize=2,
                   label=f"Monte Carlo bosones N={Nmc}")
    ax[0].errorbar(tmc, N0mb / Nmc, N0mbe / Nmc, fmt="x", ms=5, color="gray",
                   label="Monte Carlo distinguibles (MB)")
    ax[0].plot(T_teo, TEO["f0"], "k-", lw=2.2, alpha=0.6, label=r"teoría $1-(T/T_c)^{3/2}$")
    ax[0].set_xlabel(r"$T/T_c^{\infty}$")
    ax[0].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[0].set_title("(a) Fracción condensada")
    ax[0].legend()
    for N in PARAMS["N_gc"]:
        tc = tau_c_inf(N)
        ax[1].plot(GC[N]["tau"] / tc, GC[N]["mu"] / tc, lw=1.3, label=f"N={N}")
    ax[1].plot(T_teo, TEO["mu"], "k-", lw=2.2, alpha=0.6, label="teoría (límite termodinámico)")
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$(\mu-\varepsilon_0)/k_BT_c^{\infty}$")
    ax[1].set_title(r"(b) Potencial químico: $\mu\to\varepsilon_0^-$ en la fase condensada")
    ax[1].set_ylim(-1.6, 0.05)
    ax[1].legend()
    guardar(fig, out, "fig02_fraccion_condensada_mu.png")

    # =================================================================== FIG 3
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for N in PARAMS["N_gc"]:
        ax.plot(GC[N]["tau"] / tau_c_inf(N), GC[N]["C"] / N, lw=1.3, label=f"GC exacto N={N}")
    ax.plot(tcan, CAN["C"] / Nmc, "k--", lw=1.2, label=f"canónico exacto N={Nmc}")
    ax.errorbar(tmc, Cm / Nmc, Ce / Nmc, fmt="o", ms=4, color="crimson", capsize=2,
                label="Monte Carlo (fluctuaciones de E)")
    ax.plot(T_teo, TEO["C"], "k-", lw=2.2, alpha=0.6, label="teoría")
    ax.axhline(1.5, color="gray", ls=":", lw=1)
    ax.text(1.75, 1.53, "clásico 3/2", fontsize=8, color="gray")
    ax.set_xlabel(r"$T/T_c^{\infty}$")
    ax.set_ylabel(r"$C_V/Nk_B$")
    ax.set_title(r"Capacidad calorífica: cúspide en $T_c$ (máx. teórico 1.926)")
    ax.legend()
    guardar(fig, out, "fig03_capacidad_calorifica.png")

    # =================================================================== FIG 4
    print("   tamaño finito ...")
    Nfs = np.array(PARAMS["N_fs"])
    dTc = {}
    for c_ in ("periodica", "dirichlet"):
        vals = []
        for N in Nfs:
            e, g, _ = espectro_caja(60 * 4 * tau_c_inf(N), c_)
            vals.append(tau_c_finito(N, e, g) / tau_c_inf(N) - 1)
        dTc[c_] = np.array(vals)
    xN = Nfs ** (-1 / 3)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for c_, mk in (("periodica", "o"), ("dirichlet", "s")):
        p = np.polyfit(xN[-6:], dTc[c_][-6:], 1)
        ax[0].plot(xN, dTc[c_], mk, label=f"{c_}: numérico (ajuste pendiente {p[0]:+.3f})")
        xx = np.linspace(0, xN.max(), 50)
        ax[0].plot(xx, np.polyval(p, xx), "--", lw=1, color=ax[0].lines[-1].get_color())
    coef_per = 2 * abs(Z3_1) / (3 * np.pi) * ZETA32 ** (-2 / 3)
    ax[0].plot(xx, coef_per * xx, "k:", lw=1.5, label=f"teoría periódica: $+{coef_per:.3f}\\,N^{{-1/3}}$")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel(r"$N^{-1/3}$")
    ax[0].set_ylabel(r"$T_c(N)/T_c^{\infty}-1$")
    ax[0].set_title("(a) Corrimiento de $T_c$ por tamaño finito")
    ax[0].legend()
    for N in PARAMS["N_gc"]:
        tt = GC[N]["tau"] / tau_c_inf(N)
        l, = ax[1].plot(tt, GC[N]["N0"] / N, lw=1.3, label=f"N={N}")
        fs = np.clip(1 - tt**1.5 + abs(Z3_1) / 4 * tt * tau_c_inf(N) / N, 0, 1)
        ax[1].plot(tt, np.where(tt < 1.3, fs, np.nan), ":", color=l.get_color(), lw=1.2)
    ax[1].plot(T_teo, TEO["f0"], "k-", lw=2, alpha=0.6, label=r"$N\to\infty$")
    ax[1].set_xlim(0.6, 1.4)
    ax[1].set_ylim(0, 0.5)
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[1].set_title("(b) Convergencia con N (punteado: teoría con corrección finita)")
    ax[1].legend()
    guardar(fig, out, "fig04_tamano_finito.png")
    np.savetxt(os.path.join(out, "tamano_finito.csv"), np.column_stack([Nfs, dTc["periodica"], dTc["dirichlet"]]),
               delimiter=",", header="N,dTc_periodica,dTc_dirichlet", comments="")

    # =================================================================== FIG 5
    print("   condiciones de frontera ...")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for c_, col, dx in (("periodica", "tab:blue", -0.15), ("dirichlet", "tab:orange", 0.15)):
        e, g, e0 = espectro_caja(40, c_)
        ax[0].bar(e[:8] + dx * 2, g[:8], width=0.6, color=col, alpha=0.8,
                  label=f"{c_}: $\\varepsilon_0$={e0:.0f}$\\varepsilon_1$, gap={e[1]:.0f}$\\varepsilon_1$")
    ax[0].set_xlabel(r"$(\varepsilon-\varepsilon_0)/\varepsilon_1$")
    ax[0].set_ylabel("degeneración $g$")
    ax[0].set_title("(a) Espectro bajo: periódicas vs. paredes duras")
    ax[0].legend()
    for N, ls in ((1000, "-"), (100000 if not args.rapido else 10000, "--")):
        for c_, col in (("periodica", "tab:blue"), ("dirichlet", "tab:orange")):
            taus = tg * tau_c_inf(N)
            e, g, _ = espectro_caja(55 * taus.max(), c_)
            r = GC[N] if (c_ == cf and N in GC) else gc_barrido(N, taus, e, g)
            ax[1].plot(tg, r["N0"] / N, ls, color=col, lw=1.3, label=f"{c_}, N={N}")
    ax[1].plot(T_teo, TEO["f0"], "k-", lw=2, alpha=0.5, label="teoría")
    ax[1].set_xlim(0.5, 1.5)
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[1].set_title("(b) Ambas CF convergen al mismo límite termodinámico")
    ax[1].legend()
    guardar(fig, out, "fig05_condiciones_frontera.png")

    # =================================================================== FIG 6
    print("   parámetro alpha ...")
    Na = PARAMS["N_alpha"]
    TA = np.array(PARAMS["T_alpha_nK"])
    amin, amax = PARAMS["alpha_rango"]
    # Todo depende de (T, alpha) solo a través de tau = k_B T/(alpha^2 eps1(1)):
    # se calcula una sola tabla en tau y se usa para cualquier (T, alpha).
    tau_tab = np.logspace(np.log10(0.02 * tau_c_inf(Na)), np.log10(6 * tau_c_inf(Na)), 300)
    e, g, _ = espectro_caja(55 * tau_tab.max(), cf)
    TAB = gc_barrido(Na, tau_tab, e, g)
    f0_de_tau = lambda tau: np.interp(np.log(tau), np.log(tau_tab), TAB["N0"] / Na)
    s_de_tau = lambda tau: np.interp(np.log(tau), np.log(tau_tab), TAB["S"] / Na)
    alphas = np.logspace(np.log10(amin), np.log10(amax), 200)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    a_can = np.logspace(np.log10(amin), np.log10(amax), 14)
    for T_nK in TA:
        l, = ax[0].plot(alphas, f0_de_tau(T_nK / (alphas**2 * e1)), lw=1.5, label=f"T = {T_nK:.0f} nK")
        f_can = [canonico_exacto(Na, T_nK / (a**2 * e1), e, g)["N0"] / Na for a in a_can]
        ax[0].plot(a_can, f_can, "o", ms=3.5, color=l.get_color())
        ac = np.sqrt(T_nK / (tau_c_inf(Na) * e1))
        ax[0].axvline(ac, color=l.get_color(), ls=":", lw=1)
        ax[1].plot(T_nK / alphas**2, f0_de_tau(T_nK / (alphas**2 * e1)), lw=3 - T_nK / 25,
                   alpha=0.7, label=f"T = {T_nK:.0f} nK")
    ax[0].set_xscale("log")
    ax[0].set_xlabel(r"$\alpha$  (L = L$_0/\alpha$)")
    ax[0].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[0].set_title(f"(a) Compresión isotérmica, N={Na}\n(línea: GC; puntos: canónico; punteado: $\\alpha_c$ teórico)")
    ax[0].legend()
    tt = np.linspace(0.01, 2, 200)
    ax[1].plot(tt * tau_c_inf(Na) * e1, teoria_caja(tt)["f0"], "k-", lw=1, label="teoría $N\\to\\infty$")
    ax[1].set_xlim(0, 2.2 * tau_c_inf(Na) * e1)
    ax[1].set_xlabel(r"$T/\alpha^2$  [nK]")
    ax[1].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[1].set_title(r"(b) Colapso: solo importa $k_BT/\varepsilon_1(\alpha)\propto T/\alpha^2$")
    ax[1].legend()
    # (c) mapa en el plano (alpha, T) con isotermas e isentrópicas
    AA, TT = np.meshgrid(np.logspace(np.log10(amin), np.log10(amax), 220), np.linspace(1, 120, 220))
    TAU = TT / (AA**2 * e1)
    pc = ax[2].pcolormesh(AA, TT, f0_de_tau(TAU), cmap="viridis", shading="auto")
    fig.colorbar(pc, ax=ax[2], label=r"$\langle N_0\rangle/N$")
    a_line = np.logspace(np.log10(amin), np.log10(amax), 100)
    ax[2].plot(a_line, tau_c_inf(Na) * e1 * a_line**2, "w-", lw=2, label=r"$T_c^{\infty}(\alpha)\propto\alpha^2$")
    cs = ax[2].contour(AA, TT, s_de_tau(TAU), levels=[0.3, 0.6, 1.0, 1.5, 2.5], colors="orange",
                       linestyles="--", linewidths=1)
    ax[2].clabel(cs, fmt=lambda v: f"S/N={v:g}", fontsize=7)
    ax[2].annotate("", xy=(2.0, 20), xytext=(0.6, 20), arrowprops=dict(arrowstyle="->", color="r", lw=2))
    ax[2].text(0.62, 23, "compresión isotérmica", color="r", fontsize=8)
    ax[2].set_xscale("log")
    ax[2].set_ylim(1, 120)
    ax[2].set_xlabel(r"$\alpha$")
    ax[2].set_ylabel("T [nK]")
    ax[2].set_title("(c) Isentrópicas (naranja) paralelas a $T_c(\\alpha)$:\nla compresión adiabática NO condensa")
    ax[2].legend(loc="upper left", fontsize=8)
    guardar(fig, out, "fig06_parametro_alpha.png")

    # =================================================================== FIG 7
    print("   isotermas P-v ...")
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for N in [n for n in PARAMS["N_gc"] if n >= 1000]:
        r = GC[N]
        tau = r["tau"]
        lam3_V = (4 / (np.pi * tau)) ** 1.5         # lambda^3/V
        Plam = (2 / 3) * (r["U"] / tau) * lam3_V    # P lambda^3/k_B T (PV = 2U/3)
        ax.plot(1 / (N * lam3_V), Plam, lw=1.4, label=f"GC exacto N={N}")
    zz = np.linspace(0.02, 0.9999, 120)
    ax.plot(1 / g_bose(1.5, zz), g_bose(2.5, zz), "k-", lw=2, alpha=0.6, label="teoría")
    ax.plot([0, 1 / ZETA32], [ZETA52, ZETA52], "k-", lw=2, alpha=0.6)
    ax.axvline(1 / ZETA32, color="gray", ls=":")
    ax.text(1 / ZETA32 + 0.01, 0.4, r"$v_c=\lambda^3/\zeta(3/2)$", fontsize=9)
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel(r"$v/\lambda_T^3$   (v = V/N;  V = L$_0^3/\alpha^3$)")
    ax.set_ylabel(r"$P\lambda_T^3/k_BT$")
    ax.set_title("Isoterma: al comprimir (subir α) la presión se\nvuelve independiente del volumen (coexistencia)")
    ax.legend()
    guardar(fig, out, "fig07_isotermas_PV.png")

    # =================================================================== FIG 8
    print("   rampas de alpha (Monte Carlo) ...")
    Nr = PARAMS["N_rampa"]
    er, gr, _ = espectro_caja(60 * 2 * tau_c_inf(Nr) / PARAMS["rampa_alpha"][0] ** 2, cf)
    T_r = PARAMS["rampa_T_rel"] * tau_c_inf(Nr) * e1
    ai, af = PARAMS["rampa_alpha"]
    R = PARAMS["rampa_replicas"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a_eq = np.linspace(ai, af, 30)
    f_eq = [canonico_exacto(Nr, T_r / (a**2 * e1), er, gr)["N0"] / Nr for a in a_eq]
    for q, (nombre, nr) in enumerate((("lenta", PARAMS["rampa_barridos_lenta"]),
                                      ("rápida", PARAMS["rampa_barridos_rapida"]))):
        neq = 300 if not args.rapido else 100
        a_t = np.concatenate([np.full(neq, ai), np.linspace(ai, af, nr), np.linspace(af, ai, nr)])
        sched = np.tile((T_r / (a_t**2 * e1))[:, None], (1, R))
        t1 = time.time()
        res = mc_canonico(Nr, sched, er, gr, rng, "bose")
        f = res["N0"].mean(axis=1) / Nr
        print(f"      rampa {nombre}: {time.time()-t1:.1f} s")
        ax[q].plot(a_t[neq:neq + nr], f[neq:neq + nr], "-", color="tab:blue", lw=1, label="compresión")
        ax[q].plot(a_t[neq + nr:], f[neq + nr:], "-", color="tab:red", lw=1, label="expansión")
        ax[q].plot(a_eq, f_eq, "k--", lw=1.5, label="equilibrio (canónico exacto)")
        ax[q].set_xlabel(r"$\alpha$")
        ax[q].set_ylabel(r"$\langle N_0\rangle/N$ (promedio de réplicas)")
        ax[q].set_title(f"Rampa {nombre}: {nr} barridos por tramo, T={T_r:.1f} nK, N={Nr}")
        ax[q].legend()
    guardar(fig, out, "fig08_rampas_alpha_mc.png")

    # =================================================================== FIG 9
    print("   fluctuaciones y distribución P(N0) ...")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for c, tv in zip(("tab:blue", "tab:green", "tab:red"), (0.3, 0.6, 0.9)):
        k = cerca(tmc, tv)
        tau = taus_mc[k]
        ce = canonico_exacto(Nmc, tau, e_mc, g_mc)
        _, x = gc_ocupaciones(Nmc, tau, e_mc, g_mc)
        kk = np.arange(Nmc + 1)
        paso = max(1, Nmc // 65)
        bins = np.arange(0, Nmc + paso + 1, paso) - 0.5
        ax[0].hist(MC["N0"][nt:, k], bins=bins, density=True, alpha=0.35, color=c)
        ax[0].plot(kk, ce["P"], "-", color=c, lw=1.6, label=f"$T/T_c$={tmc[k]:.2f}: canónico exacto")
        ax[0].plot(kk, -np.expm1(-x) * np.exp(-x * kk), ":", color=c, lw=1.6, label="gran canónico")
    ax[0].set_xlabel(r"$N_0$")
    ax[0].set_ylabel(r"$P(N_0)$")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-5, 0.3)
    ax[0].set_title("(a) Distribución de $N_0$ (histogramas: Monte Carlo)")
    ax[0].legend(fontsize=7.5)
    # (b) desviación estándar de N0
    vm = MC["N0"][nt:].std(axis=0)
    ax[1].plot(tcan, np.sqrt(CAN["var"]), "k-", lw=1.5, label="canónico exacto")
    ax[1].plot(tmc, vm, "o", color="crimson", label="Monte Carlo")
    ax[1].plot(tg, np.sqrt(GCmc["N0"] * (GCmc["N0"] + 1)), ":", color="tab:purple", lw=1.5,
               label=r"gran canónico $\sqrt{N_0(N_0+1)}$")
    td = tcan[tcan < 1]
    ax[1].plot(td, [np.sqrt(fluct_demonio(t_ * tau_c_inf(Nmc), e_mc, g_mc)) for t_ in td], "--",
               color="tab:orange", label=r"aprox. $\sum_{l\geq1} g_l\bar n_l(\bar n_l+1)$")
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$\Delta N_0=\sqrt{\langle N_0^2\rangle-\langle N_0\rangle^2}$")
    ax[1].set_ylim(0, 0.6 * Nmc)
    ax[1].set_title(f"(b) Fluctuaciones del condensado, N={Nmc}")
    ax[1].legend()
    guardar(fig, out, "fig09_fluctuaciones.png")

    # ================================================================== FIG 10
    print("   pregunta propia: escalamiento de las fluctuaciones con N ...")
    tf = PARAMS["t_fluct"]
    NF = np.array(PARAMS["N_fluct"])
    fl = {}
    for c_ in ("periodica", "dirichlet"):
        v, v_dem, n0 = [], [], []
        for N in NF:
            tau = tf * tau_c_inf(N)
            e, g, _ = espectro_caja(60 * tau, c_)
            ce = canonico_exacto(int(N), tau, e, g)
            v.append(ce["var"]); n0.append(ce["N0"]); v_dem.append(fluct_demonio(tau, e, g))
        fl[c_] = dict(var=np.array(v), dem=np.array(v_dem), N0=np.array(n0))
    # Z3(2) a partir del mismo espectro periódico: sum' 1/|n|^4 (+ cola 4 pi/sqrt(S))
    e, g, _ = espectro_caja(4 * 40000, "periodica")
    s = e[1:] / 4
    Z3_2 = np.sum(g[1:] / s**2) + 4 * np.pi / np.sqrt(s.max())
    tauF = tf * tau_c_inf(NF)
    teo_lead = Z3_2 * tauF**2 / 16
    teo_2 = teo_lead + zeta(0.5) * (np.pi * tauF / 4) ** 1.5
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for c_, mk in (("periodica", "o"), ("dirichlet", "s")):
        p = np.polyfit(np.log(NF[-4:]), np.log(fl[c_]["var"][-4:]), 1)
        ax[0].loglog(NF, fl[c_]["var"], mk, label=f"canónico exacto, {c_} (pendiente {p[0]:.3f})")
    ax[0].loglog(NF, teo_lead, "k-", lw=1, label=f"teoría: $Z_3(2)\\tau^2/16$, $Z_3(2)$={Z3_2:.3f}")
    ax[0].loglog(NF, teo_2, "k--", lw=1, label=r"teoría + término $\zeta(1/2)(\pi\tau/4)^{3/2}$")
    ax[0].loglog(NF, fl["periodica"]["N0"] ** 2, ":", color="tab:purple", label=r"gran canónico $\approx N_0^2$")
    ax[0].loglog(NF, NF.astype(float), "-.", color="gray", lw=1, label=r"$\propto N$ (referencia)")
    ax[0].set_xlabel("N")
    ax[0].set_ylabel(r"$\langle\delta N_0^2\rangle$")
    ax[0].set_title(f"(a) Fluctuaciones anómalas a $T/T_c$={tf}")
    ax[0].legend(fontsize=7.5)
    for c_, mk in (("periodica", "o"), ("dirichlet", "s")):
        ax[1].semilogx(NF, fl[c_]["var"] / NF ** (4 / 3), mk + "-", label=c_)
    ax[1].axhline(Z3_2 / 16 * (4 / np.pi) ** 2 * ZETA32 ** (-4 / 3) * tf**2, color="k", lw=1,
                  label=r"límite teórico periódico $0.466\,t^2$")
    ax[1].set_xlabel("N")
    ax[1].set_ylabel(r"$\langle\delta N_0^2\rangle/N^{4/3}$")
    ax[1].set_title(r"(b) $\langle\delta N_0^2\rangle/N^{4/3}\to$ constante")
    ax[1].legend()
    guardar(fig, out, "fig10_pregunta_propia_fluctuaciones.png")

    # ================================================================ DATOS
    np.savetxt(os.path.join(out, "mc_bosones.csv"),
               np.column_stack([tmc, taus_mc, N0m, N0e, can_mc, Cm, Ce, N0mb]), delimiter=",",
               header="t,tau,N0_mc,err,N0_canonico_exacto,C_mc,err_C,N0_mc_distinguibles", comments="")
    for N in PARAMS["N_gc"]:
        r = GC[N]
        np.savetxt(os.path.join(out, f"gc_N{N}.csv"),
                   np.column_stack([r["tau"] / tau_c_inf(N), r["tau"], r["N0"] / N, r["mu"], r["U"] / N,
                                    r["C"] / N, r["S"] / N]), delimiter=",",
                   header="t,tau,N0/N,mu,U/N,C/N,S/N", comments="")
    np.savetxt(os.path.join(out, "fluctuaciones_vs_N.csv"),
               np.column_stack([NF, fl["periodica"]["var"], fl["dirichlet"]["var"], teo_lead]),
               delimiter=",", header="N,var_periodica,var_dirichlet,teoria_lider", comments="")
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in PARAMS.items()}
    meta.update(eps1_nK_alpha1=e1, modo_rapido=args.rapido, Z3_2_numerico=float(Z3_2),
                tiempo_s=round(time.time() - t0, 1))
    with open(os.path.join(out, "parametros.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"Listo en {time.time()-t0:.1f} s. Resultados en '{out}'.")


if __name__ == "__main__":
    main()
