#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
===============================================================================
 bec_armonico3d.py
 Condensación de Bose-Einstein de un gas ideal en un POTENCIAL ARMÓNICO 3D
-------------------------------------------------------------------------------
 Miniproyecto 2 - Física Estadística (Instituto de Física, UdeA)

 MODELO
   N bosones idénticos, sin interacción, en una trampa armónica isotrópica:
                      V(r) = (1/2) m omega^2 (x^2 + y^2 + z^2)
   con parámetro de control de confinamiento:
                      omega = alpha * omega0
   Niveles de una partícula:
     eps_{nx,ny,nz} = hbar omega (nx + ny + nz + 3/2),   nx,ny,nz >= 0
     e_n = (eps_n - eps_0)/(hbar omega) = n = 0, 1, 2, ...
     degeneración: g_n = (n + 1)(n + 2) / 2.
   Unidad de energía: hbar omega(alpha) = alpha * hbar omega0.
   Longitud del oscilador: a_ho(alpha) = sqrt(hbar / (m omega(alpha))).
   Temperatura adimensional: tau = k_B T / (hbar omega(alpha)).

 IDEA CENTRAL
   Se emplea EXACTAMENTE el mismo motor numérico que en la caja 3D (espectro
   discreto + gran canónico exacto + canónico exacto por recursión + Monte Carlo
   canónico). Las fórmulas del límite termodinámico (Tc, 1-(T/Tc)^3, salto en
   Cv) NO se usan para resolver, sino exclusivamente para contrastar.

 CARACTERÍSTICAS PROPIAS DE LA TRAMPA QUE SE EXPLORAN
   * Espectro lineal (g_n ~ n^2/2) => densidad de estados rho(e) ~ e^2 (vs e^{1/2})
   * Perfiles espaciales n(r) exactos con autofunciones de Hermite: distribución
     bimodal y saturación de la densidad en el espacio de fases en r = 0  (fig05)
   * Salto discontinuo en la capacidad calorífica Cv/Nk_B: 10.80 -> 4.23  (fig03)
   * Corrimiento negativo de tamaño finito: Tc(N)/Tc^inf - 1 ~ -0.727 N^{-1/3} (fig04)
   * Parámetro alpha: escala lineal Tc ~ alpha (vs alpha^2 en caja); compresión
     isotérmica vs adiabática e isoterma generalizada P_arm - v_arm       (fig06-fig08)
   * Pregunta propia: fluctuaciones normales <dN0^2> ~ N^1 en la trampa (fig09-fig10)

 USO
   python bec_armonico3d.py            # corrida completa
   python bec_armonico3d.py --rapido   # prueba rápida (~1 min)
   Opciones: --semilla S  --salida DIR

 SALIDAS: resultados/armonico/*.png, *.csv y parametros.json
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
from scipy.integrate import trapezoid
from scipy.special import zeta

from bec_caja3d import (
    HBAR,
    KB,
    UMA,
    canonico_barrido,
    canonico_exacto,
    cerca,
    cv_mc,
    estilo,
    fluct_demonio,
    g_bose,
    gc_barrido,
    gc_ocupaciones,
    guardar,
    malla_t,
    mc_canonico,
    media_error,
    tau_c_finito,
    z_de_t,
)

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*IntegrationWarning.*")

# =============================================================================
# 1. CONSTANTES FÍSICAS Y PARÁMETROS
# =============================================================================
ZETA2 = zeta(2.0)      # pi^2 / 6  ~ 1.644934
ZETA3 = zeta(3.0)      # ~ 1.202057
ZETA4 = zeta(4.0)      # pi^4 / 90 ~ 1.082323
ZETA32 = zeta(1.5)     # ~ 2.612375
GAMMA_EM = 0.5772156649015329

PARAMS = dict(
    masa_uma=86.909180527,      # 87Rb
    nu0_Hz=41.0,                # frecuencia de referencia (alpha = 1): Tc(1000) ~ 18.5 nK
    N_gc=[100, 1000, 10000, 100000],
    N_mc=500,
    t_mc=[0.10, 1.80, 18],
    barridos_term=500,
    barridos_med=2500,
    barridos_mb=1200,
    N_alpha=1000,
    T_alpha_nK=[10.0, 20.0, 40.0],
    alpha_rango=[0.3, 3.0],
    N_fs=[100, 215, 464, 1000, 2154, 4642, 10000, 21544, 46416, 100000, 215443, 464159, 1000000],
    N_fluct=[100, 200, 400, 800, 1600, 3200, 6400],
    t_fluct=0.5,
    N_rampa=300,
    rampa_T_rel=0.8,
    rampa_alpha=[0.6, 2.0],
    rampa_barridos_lenta=2000,
    rampa_barridos_rapida=60,
    rampa_replicas=12,
    semilla=20261116,
)

PARAMS_RAPIDO = dict(
    N_gc=[100, 1000, 10000],
    N_mc=200,
    t_mc=[0.10, 1.80, 10],
    barridos_term=200,
    barridos_med=600,
    barridos_mb=300,
    N_fs=[100, 316, 1000, 3162, 10000, 31623, 100000],
    N_fluct=[100, 200, 400, 800, 1600],
    N_rampa=150,
    rampa_barridos_lenta=400,
    rampa_barridos_rapida=30,
    rampa_replicas=6,
)


def masa():
    return PARAMS["masa_uma"] * UMA


def hw_nK(alpha=1.0):
    """Unidad de energía hbar*omega(alpha)/k_B en nK, con omega = alpha * 2*pi*nu0."""
    omega = alpha * 2.0 * np.pi * PARAMS["nu0_Hz"]
    return HBAR * omega / KB * 1e9


def a_ho_um(alpha=1.0):
    """Longitud característica del oscilador armónico a_ho = sqrt(hbar/(m*omega)) en um."""
    omega = alpha * 2.0 * np.pi * PARAMS["nu0_Hz"]
    return np.sqrt(HBAR / (masa() * omega)) * 1e6


def tau_c_inf(N):
    """Tc del límite termodinámico en unidades de hbar*omega:
       k_B Tc = hbar*omega * (N / zeta(3))^{1/3}."""
    return (np.asarray(N, float) / ZETA3) ** (1.0 / 3.0)


# =============================================================================
# 2. ESPECTRO DISCRETO DE UNA PARTÍCULA
# =============================================================================
def espectro_armonico(e_max):
    """Niveles de energía del oscilador armónico isotrópico 3D (relativos a eps0 = 3/2 hbar*omega).
    n = nx + ny + nz >= 0, g_n = (n + 1)(n + 2) / 2."""
    n_max = int(np.ceil(e_max))
    n = np.arange(0, n_max + 1, dtype=float)
    g = (n + 1.0) * (n + 2.0) / 2.0
    return n, g, 1.5


# =============================================================================
# 3. PERFILES ESPACIALES EXACTOS Y DENSIDAD EN EL ESPACIO DE FASES
# =============================================================================
def bases_ho_1d(u, n_max):
    """Autofunciones normalizadas phi_k(u) del oscilador 1D por recurrencia estable.
    phi_0(u) = pi^{-1/4} e^{-u^2/2}, phi_1(u) = sqrt(2) u phi_0(u),
    phi_k(u) = sqrt(2/k) u phi_{k-1} - sqrt((k-1)/k) phi_{k-2}."""
    u = np.asarray(u, float)
    phi = np.empty((n_max + 1, len(u)), dtype=float)
    phi[0] = np.pi ** (-0.25) * np.exp(-0.5 * u**2)
    if n_max >= 1:
        phi[1] = np.sqrt(2.0) * u * phi[0]
    for k in range(2, n_max + 1):
        phi[k] = np.sqrt(2.0 / k) * u * phi[k - 1] - np.sqrt((k - 1.0) / k) * phi[k - 2]
    return phi


def densidad_radial_ho(u, n_occ, phi=None):
    """Densidad radial cuántica exacta n(r) * a_ho^3 a partir de las ocupaciones
    medias por estado n_occ[n] (para n = 0..n_max).

    Por simetría SO(3) del oscilador isotrópico, la suma sobre cada capa n
      S_n(r) = a_ho^3 sum_{nx+ny+nz=n} |psi_{nx,ny,nz}(r,0,0)|^2
    se simplifica analíticamente gracias a la identidad combinatoria de los
    polinomios de Hermite en 0:
      S_n(u) = (1/pi) sum_{0 <= k <= n, k = n (mod 2)} |phi_k(u)|^2.
    Así, sum_n n_occ[n] S_n(u) se evalúa en O(n_max * N_u) mediante sumas
    acumuladas inversas por paridad.

    Devuelve (n_total, n_condensado, n_termica) en unidades de a_ho^{-3}.
    """
    n_occ = np.asarray(n_occ, float)
    n_max = len(n_occ) - 1
    if phi is None:
        phi = bases_ho_1d(u, n_max)
    n_cond = n_occ[0] * (phi[0] ** 2) / np.pi
    occ_ex = n_occ.copy()
    occ_ex[0] = 0.0
    peso = np.empty_like(occ_ex)
    peso[0::2] = np.cumsum(occ_ex[0::2][::-1])[::-1]
    if n_max >= 1:
        peso[1::2] = np.cumsum(occ_ex[1::2][::-1])[::-1]
    n_term = (peso @ (phi[: n_max + 1] ** 2)) / np.pi
    return n_cond + n_term, n_cond, n_term


def densidad_espacio_fases_centro(N, taus, e, g):
    """Calcula la densidad térmica en el espacio de fases en el centro de la trampa:
        D = n_term(r=0) * lambda_T^3,   con (lambda_T / a_ho)^3 = (2*pi/tau)^{3/2}.
    En r=0 solo contribuyen las capas pares n = 2m >= 2, con |phi_{2p}(0)|^2 dado
    por la recurrencia exacta |phi_{2p}(0)|^2 = ((2p-1)/(2p)) |phi_{2p-2}(0)|^2.
    Devuelve (D_cuantica, D_LDA = g_{3/2}(z)).
    """
    taus = np.asarray(taus, float)
    n_max = len(e) - 1
    M = n_max // 2
    phi2_0 = np.empty(M + 1)
    phi2_0[0] = np.pi ** (-0.5)
    for m in range(1, M + 1):
        phi2_0[m] = phi2_0[m - 1] * (2.0 * m - 1.0) / (2.0 * m)
    D_q = np.empty(len(taus))
    D_lda = np.empty(len(taus))
    for i, tau in enumerate(taus):
        nocc, x = gc_ocupaciones(N, tau, e, g)
        n_even = nocc[0 : 2 * M + 1 : 2].copy()
        n_even[0] = 0.0
        peso = np.cumsum(n_even[::-1])[::-1]
        nterm0 = np.sum(peso * phi2_0) / np.pi
        D_q[i] = nterm0 * (2.0 * np.pi / tau) ** 1.5
        D_lda[i] = g_bose(1.5, np.exp(-x))[0]
    return D_q, D_lda


# =============================================================================
# 4. TEORÍA DEL LÍMITE TERMODINÁMICO (SOLO PARA COMPARAR)
# =============================================================================
def teoria_armonico(t):
    """N0/N, mu/kTc, C/Nk, S/Nk del gas ideal en trampa armónica 3D (N -> inf)."""
    t = np.atleast_1d(np.asarray(t, float))
    r = {k: np.empty(len(t)) for k in ("f0", "mu", "C", "S")}
    for i, ti in enumerate(t):
        if ti <= 1.0:
            r["f0"][i] = 1.0 - ti**3
            r["mu"][i] = 0.0
            r["C"][i] = 12.0 * ZETA4 / ZETA3 * ti**3
            r["S"][i] = 4.0 * ZETA4 / ZETA3 * ti**3
        else:
            z = z_de_t(ti, s=3.0)
            g2 = g_bose(2.0, z)[0]
            g3 = g_bose(3.0, z)[0]
            g4 = g_bose(4.0, z)[0]
            r["f0"][i] = 0.0
            r["mu"][i] = ti * np.log(z)
            r["C"][i] = 12.0 * g4 / g3 - 9.0 * g3 / g2
            r["S"][i] = 4.0 * g4 / g3 - np.log(z)
    return r


# =============================================================================
# 5. PROGRAMA PRINCIPAL
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="BEC en un potencial armónico isotrópico 3D")
    ap.add_argument("--rapido", action="store_true", help="corrida corta de prueba")
    ap.add_argument("--semilla", type=int, default=None)
    ap.add_argument("--salida", default=os.path.join("resultados", "armonico"))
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
    hw = hw_nK(1.0)
    aho = a_ho_um(1.0)
    print("=" * 72)
    print(" BEC - gas ideal de bosones en un potencial armónico isotrópico 3D")
    print(f" 87Rb, nu0 = {PARAMS['nu0_Hz']:.1f} Hz, hbar*omega0/k_B = {hw:.4f} nK, a_ho(1) = {aho:.2f} um")
    for N in (100, 1000, 10000):
        print(f"   N = {N:6d}: Tc_inf(alpha=1) = {tau_c_inf(N)*hw:8.3f} nK")
    print("=" * 72)

    # ------------------------------------------------------------------ A) GC
    print("[A] Gran canónico exacto sobre el espectro discreto ...")
    tg = malla_t(args.rapido)
    GC = {}
    max_err_N = 0.0
    for N in PARAMS["N_gc"]:
        taus = tg * tau_c_inf(N)
        e, g, _ = espectro_armonico(55 * taus.max())
        GC[N] = gc_barrido(N, taus, e, g)
        # Verificación de conservación de partículas en T_c
        nocc_c, _ = gc_ocupaciones(N, tau_c_inf(N), e, g)
        err_N = abs(np.sum(g * nocc_c) - N) / N
        max_err_N = max(max_err_N, err_N)
        print(f"   N = {N:7d}: {len(e):6d} niveles, tau_c(N)/tau_inf = "
              f"{tau_c_finito(N, e, g, tau_est=tau_c_inf(N))/tau_c_inf(N):.4f}, "
              f"últ.nivel={(g[-1]*nocc_c[-1])/N:.1e}")
    print(f"   chequeo conservación GC: max |sum g_n n_n - N|/N = {max_err_N:.2e}")
    T_teo = np.linspace(0.01, 2.0, 160)
    TEO = teoria_armonico(T_teo)

    # ------------------------------------------------------------ B) canónico
    Nmc = PARAMS["N_mc"]
    print(f"[B] Canónico exacto (recursión), N = {Nmc} ...")
    tcan = np.linspace(0.05, 2.0, 60 if not args.rapido else 25)
    e_mc, g_mc, _ = espectro_armonico(60 * 2.0 * tau_c_inf(Nmc))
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
        nmc_state = MC["occ"][k] / MC["g"]
        mm = (MC["e"] <= 12 * tau) & (MC["occ"][k] > 0)
        ax[0].semilogy(MC["e"][mm] / tau, nmc_state[mm], "o", ms=3, color=c, alpha=0.6)
    xx = np.linspace(0.01, 12, 200)
    ax[0].semilogy(xx, np.exp(-xx) * 5, "k:", lw=1, label=r"$\propto e^{-\varepsilon/k_BT}$ (clásico)")
    ax[0].set_xlabel(r"$(\varepsilon-\varepsilon_0)/k_BT$")
    ax[0].set_ylabel(r"ocupación media por estado $\langle n(\varepsilon)\rangle$")
    ax[0].set_title(f"(a) Distribución de Bose-Einstein en trampa armónica, N={Nmc}")
    ax[0].legend()
    ax[0].set_ylim(1e-4, 2 * Nmc)
    nlev = 10
    ancho = 0.8 / len(sel)
    for q, (c, k) in enumerate(zip(cols, sel)):
        frac = MC["occ"][k][:nlev] / Nmc
        ax[1].bar(np.arange(nlev) + (q - len(sel) / 2 + 0.5) * ancho, frac, ancho, color=c,
                  label=f"$T/T_c$={tmc[k]:.2f}")
    ax[1].set_xticks(range(nlev))
    ax[1].set_xticklabels([f"{e_mc[i]:.0f}\n(g={g_mc[i]:.0f})" for i in range(nlev)], fontsize=8)
    ax[1].set_xlabel(r"capa $n$: $(\varepsilon-\varepsilon_0)/\hbar\omega$ y degeneración $g_n=(n+1)(n+2)/2$")
    ax[1].set_ylabel(r"fracción de partículas en el nivel $g_n\langle n_n\rangle/N$")
    ax[1].set_title("(b) Monte Carlo: colapso al estado fundamental $n=0$")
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
    ax[0].plot(T_teo, TEO["f0"], "k-", lw=2.2, alpha=0.6, label=r"teoría $1-(T/T_c)^3$")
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
    ax[1].set_ylim(-2.8, 0.1)
    ax[1].legend()
    guardar(fig, out, "fig02_fraccion_condensada_mu.png")

    # =================================================================== FIG 3
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for N in PARAMS["N_gc"]:
        ax.plot(GC[N]["tau"] / tau_c_inf(N), GC[N]["C"] / N, lw=1.3, label=f"GC exacto N={N}")
    ax.plot(tcan, CAN["C"] / Nmc, "k--", lw=1.2, label=f"canónico exacto N={Nmc}")
    ax.errorbar(tmc, Cm / Nmc, Ce / Nmc, fmt="o", ms=4, color="crimson", capsize=2,
                label="Monte Carlo (fluctuaciones de E)")
    t_m = T_teo <= 1.0
    ax.plot(T_teo[t_m], TEO["C"][t_m], "k-", lw=2.2, alpha=0.6, label="teoría (salto 10.80 → 4.23)")
    ax.plot(T_teo[~t_m], TEO["C"][~t_m], "k-", lw=2.2, alpha=0.6)
    ax.plot([1.0, 1.0], [TEO["C"][~t_m][0], TEO["C"][t_m][-1]], "k:", lw=1.3, alpha=0.6)
    ax.axhline(3.0, color="gray", ls=":", lw=1)
    ax.text(1.50, 2.68, "clásico 3 (Dulong-Petit)", fontsize=8, color="gray")
    ax.set_xlabel(r"$T/T_c^{\infty}$")
    ax.set_ylabel(r"$C/Nk_B$")
    ax.set_title(r"Capacidad calorífica a $\omega$ fija: salto discontinuo en $T_c$")
    ax.legend()
    guardar(fig, out, "fig03_capacidad_calorifica.png")

    # =================================================================== FIG 4
    print("   tamaño finito ...")
    Nfs = np.array(PARAMS["N_fs"])
    dTc = []
    for N in Nfs:
        e, g, _ = espectro_armonico(60 * 4 * tau_c_inf(N))
        dTc.append(tau_c_finito(N, e, g, tau_est=tau_c_inf(N)) / tau_c_inf(N) - 1.0)
    dTc = np.array(dTc)
    xN = Nfs ** (-1.0 / 3.0)
    coef_teo = -ZETA2 / (2.0 * ZETA3 ** (2.0 / 3.0))   # -0.7275
    p = np.polyfit(xN[-6:], dTc[-6:], 1)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].plot(xN, dTc, "o", ms=6, label=f"numérico (ajuste pendiente {p[0]:+.3f})")
    xx = np.linspace(0, xN.max(), 50)
    ax[0].plot(xx, np.polyval(p, xx), "--", lw=1.2)
    ax[0].plot(xx, coef_teo * xx, "k:", lw=1.6,
               label=f"teoría (Grossmann-Holthaus): ${coef_teo:.3f}\\,N^{{-1/3}}$")
    ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_xlabel(r"$N^{-1/3}$")
    ax[0].set_ylabel(r"$T_c(N)/T_c^{\infty}-1$")
    ax[0].set_title("(a) Corrimiento negativo de $T_c$ en la trampa armónica")
    ax[0].legend()
    for N in PARAMS["N_gc"]:
        tt = GC[N]["tau"] / tau_c_inf(N)
        l, = ax[1].plot(tt, GC[N]["N0"] / N, lw=1.3, label=f"N={N}")
        # Corrección líder O(N^{-1/3}) debida al término (3/2)n en g_n
        fs = np.clip(1.0 - tt**3 - 1.5 * ZETA2 * ZETA3 ** (-2.0 / 3.0) * N ** (-1.0 / 3.0) * tt**2, 0, 1)
        ax[1].plot(tt, np.where(tt < 1.15, fs, np.nan), ":", color=l.get_color(), lw=1.2)
    ax[1].plot(T_teo, TEO["f0"], "k-", lw=2, alpha=0.6, label=r"$N\to\infty$")
    ax[1].set_xlim(0.5, 1.3)
    ax[1].set_ylim(0, 0.8)
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[1].set_title("(b) Convergencia con N (punteado: teoría con corrección finita)")
    ax[1].legend()
    guardar(fig, out, "fig04_tamano_finito.png")
    np.savetxt(os.path.join(out, "tamano_finito.csv"), np.column_stack([Nfs, dTc]),
               delimiter=",", header="N,dTc_armonico", comments="")

    # =================================================================== FIG 5
    print("   perfiles espaciales y densidad en el espacio de fases ...")
    u = np.linspace(0.0, 9.0, 260)
    phi_mc = bases_ho_1d(u, len(MC["e"]) - 1)
    # Chequeo rápido de ortonormalidad de las bases de Hermite (hasta más allá del punto de retorno)
    k_chk = min(200, len(MC["e"]) - 1)
    u_chk = np.linspace(0, np.sqrt(2.0 * k_chk) + 8.0, 3000)
    phi_chk = bases_ho_1d(u_chk, k_chk)
    err_norm = abs(2.0 * trapezoid(phi_chk[-1] ** 2, u_chk) - 1.0)
    print(f"   chequeo base HO (k={k_chk}): |norm - 1| = {err_norm:.2e}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    perfiles_csv = [u]
    hdr_perf = ["r_over_aho"]
    for c, k in zip(cols, sel):
        tau = taus_mc[k]
        n_gc, _ = gc_ocupaciones(Nmc, tau, e_mc, g_mc)
        phi_gc = bases_ho_1d(u, len(n_gc) - 1)
        ntot_gc, _, _ = densidad_radial_ho(u, n_gc, phi_gc)
        ntot_mc, _, _ = densidad_radial_ho(u, MC["occ"][k] / MC["g"], phi_mc)
        ax[0].plot(u, ntot_gc / Nmc, "-", color=c, lw=1.6, label=f"GC $T/T_c$={tmc[k]:.2f}")
        ax[0].plot(u[::8], (ntot_mc / Nmc)[::8], "o", ms=3.2, color=c, alpha=0.75)
        perfiles_csv.extend([ntot_gc / Nmc, ntot_mc / Nmc])
        hdr_perf.extend([f"n_gc_t{tmc[k]:.2f}", f"n_mc_t{tmc[k]:.2f}"])
        if abs(tmc[k] - 0.7) == min(abs(tmc[j] - 0.7) for j in sel):
            _, x_07 = gc_ocupaciones(Nmc, tau, e_mc, g_mc)
            n_lda_term = (tau / (2 * np.pi)) ** 1.5 * g_bose(1.5, np.exp(-x_07 - u**2 / (2 * tau)))
            ax[0].plot(u, n_lda_term / Nmc, "k--", lw=1.3, label=f"pedestal térmico LDA ($T/T_c$={tmc[k]:.2f})")
    ax[0].set_xlabel(r"$r / a_{\mathrm{ho}}$")
    ax[0].set_ylabel(r"densidad $n(r)\,a_{\mathrm{ho}}^3 / N$")
    ax[0].set_yscale("log")
    ax[0].set_ylim(1e-5, 0.25)
    ax[0].set_title(f"(a) Perfil radial (puntos: MC): distribución bimodal bajo $T_c$, N={Nmc}")
    ax[0].legend(fontsize=7.8)

    for N in PARAMS["N_gc"]:
        taus_D = tg * tau_c_inf(N)
        e_D, g_D, _ = espectro_armonico(55 * taus_D.max())
        Dq, Dlda = densidad_espacio_fases_centro(N, taus_D, e_D, g_D)
        l, = ax[1].plot(tg, Dq, lw=1.4, label=f"cuántico exacto N={N}")
        if N == PARAMS["N_gc"][-1]:
            ax[1].plot(tg, Dlda, "--", color="k", lw=1.3, label=f"semiclásico LDA (N={N})")
    ax[1].axhline(ZETA32, color="crimson", ls=":", lw=1.4, label=rf"saturación $\zeta(3/2)\approx{ZETA32:.3f}$")
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$\mathcal{D} = n_{\mathrm{térm}}(\mathbf{0})\,\lambda_T^3$")
    ax[1].set_title(r"(b) Densidad en el espacio de fases en $r=0$")
    ax[1].legend(fontsize=8)
    guardar(fig, out, "fig05_perfiles_espaciales.png")
    np.savetxt(os.path.join(out, "perfiles_espaciales.csv"), np.column_stack(perfiles_csv),
               delimiter=",", header=",".join(hdr_perf), comments="")

    # =================================================================== FIG 6
    print("   parámetro alpha ...")
    Na = PARAMS["N_alpha"]
    TA = np.array(PARAMS["T_alpha_nK"])
    amin, amax = PARAMS["alpha_rango"]
    # Todo depende de (T, alpha) solo a través de tau = k_B T / (alpha * hbar * omega0)
    tau_tab = np.logspace(np.log10(0.02 * tau_c_inf(Na)), np.log10(6 * tau_c_inf(Na)), 300)
    e, g, _ = espectro_armonico(55 * tau_tab.max())
    TAB = gc_barrido(Na, tau_tab, e, g)
    f0_de_tau = lambda tau: np.interp(np.log(tau), np.log(tau_tab), TAB["N0"] / Na)
    s_de_tau = lambda tau: np.interp(np.log(tau), np.log(tau_tab), TAB["S"] / Na)
    alphas = np.logspace(np.log10(amin), np.log10(amax), 200)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    a_can = np.logspace(np.log10(amin), np.log10(amax), 14)
    for T_nK in TA:
        l, = ax[0].plot(alphas, f0_de_tau(T_nK / (alphas * hw)), lw=1.5, label=f"T = {T_nK:.0f} nK")
        f_can = [canonico_exacto(Na, T_nK / (a * hw), e, g)["N0"] / Na for a in a_can]
        ax[0].plot(a_can, f_can, "o", ms=3.5, color=l.get_color())
        ac = T_nK / (tau_c_inf(Na) * hw)   # escala lineal con T (vs sqrt(T) en caja)
        if amin <= ac <= amax:
            ax[0].axvline(ac, color=l.get_color(), ls=":", lw=1)
        ax[1].plot(T_nK / alphas, f0_de_tau(T_nK / (alphas * hw)), lw=3.2 - T_nK / 25,
                   alpha=0.7, label=f"T = {T_nK:.0f} nK")
    ax[0].set_xscale("log")
    ax[0].set_xlabel(r"$\alpha$  ($\omega = \alpha\,\omega_0$)")
    ax[0].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[0].set_title(f"(a) Compresión isotérmica, N={Na}\n(línea: GC; puntos: canónico; punteado: $\\alpha_c\\propto T$)")
    ax[0].legend()
    tt = np.linspace(0.01, 2, 200)
    ax[1].plot(tt * tau_c_inf(Na) * hw, teoria_armonico(tt)["f0"], "k-", lw=1, label=r"teoría $N\to\infty$")
    ax[1].set_xlim(0, 2.2 * tau_c_inf(Na) * hw)
    ax[1].set_xlabel(r"$T/\alpha$  [nK]")
    ax[1].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[1].set_title(r"(b) Colapso: solo importa $k_BT/\hbar\omega(\alpha)\propto T/\alpha$")
    ax[1].legend()
    AA, TT = np.meshgrid(np.logspace(np.log10(amin), np.log10(amax), 220), np.linspace(1, 80, 220))
    TAU = TT / (AA * hw)
    pc = ax[2].pcolormesh(AA, TT, f0_de_tau(TAU), cmap="viridis", shading="auto")
    fig.colorbar(pc, ax=ax[2], label=r"$\langle N_0\rangle/N$")
    a_line = np.logspace(np.log10(amin), np.log10(amax), 100)
    ax[2].plot(a_line, tau_c_inf(Na) * hw * a_line, "w-", lw=2, label=r"$T_c^{\infty}(\alpha)\propto\alpha$")
    cs = ax[2].contour(AA, TT, s_de_tau(TAU), levels=[0.5, 1.0, 2.0, 3.6, 5.0], colors="orange",
                       linestyles="--", linewidths=1)
    ax[2].clabel(cs, fmt=lambda v: f"S/N={v:g}", fontsize=7)
    ax[2].annotate("", xy=(2.0, 20), xytext=(0.6, 20), arrowprops=dict(arrowstyle="->", color="r", lw=2))
    ax[2].text(0.62, 23, "compresión isotérmica", color="r", fontsize=8)
    ax[2].set_xscale("log")
    ax[2].set_ylim(1, 80)
    ax[2].set_xlabel(r"$\alpha$")
    ax[2].set_ylabel("T [nK]")
    ax[2].set_title("(c) Isentrópicas (naranja) paralelas a $T_c(\\alpha)\\propto\\alpha$:\ncompresión adiabática NO condensa")
    ax[2].legend(loc="upper left", fontsize=8)
    guardar(fig, out, "fig06_parametro_alpha.png")

    # =================================================================== FIG 7
    print("   isotermas generalizadas P_arm - v_arm ...")
    # Variables conjugadas armónicas (Sandoval-Figueroa & Romero-Rochín):
    #   V_arm = omega^{-3} ~ alpha^{-3},  P_arm = -(dF/dV_arm)_T = omega^3 E / 3,
    #   Lambda_T = hbar / (k_B T)  =>  V_arm/Lambda_T^3 = tau^3,  v_arm/Lambda_T^3 = tau^3/N.
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    for N in [n for n in PARAMS["N_gc"] if n >= 1000]:
        r = GC[N]
        tau = r["tau"]
        v_lam = tau**3 / N
        Plam = (r["U"] / 3.0) / tau**4          # contribución térmica P_arm * Lambda_T^3 / k_B T
        ax.plot(v_lam, Plam, lw=1.4, label=f"GC exacto N={N}")
    zz = np.linspace(0.02, 0.9999, 120)
    ax.plot(1.0 / g_bose(3.0, zz), g_bose(4.0, zz), "k-", lw=2, alpha=0.6, label="teoría")
    ax.plot([0, 1.0 / ZETA3], [ZETA4, ZETA4], "k-", lw=2, alpha=0.6)
    ax.axvline(1.0 / ZETA3, color="gray", ls=":")
    ax.text(1.0 / ZETA3 + 0.02, 0.4, r"$v_c = \Lambda_T^3/\zeta(3)$", fontsize=9)
    ax.set_xlim(0, 2.2)
    ax.set_ylim(0, 1.8)
    ax.set_xlabel(r"$v_{\mathrm{arm}}/\Lambda_T^3$   ($\mathcal{V} = \omega^{-3}\propto\alpha^{-3}$, $\Lambda_T = \hbar/k_BT$)")
    ax.set_ylabel(r"$\mathcal{P}_{\mathrm{térm}}\Lambda_T^3/k_BT$")
    ax.set_title("Isoterma armónica: al comprimir (subir $\\alpha$) la presión\narmónica satura en $\\zeta(4)\\approx 1.082$ (coexistencia)")
    ax.legend()
    guardar(fig, out, "fig07_isotermas_PV_armonico.png")

    # =================================================================== FIG 8
    print("   rampas de alpha (Monte Carlo) ...")
    Nr = PARAMS["N_rampa"]
    er, gr, _ = espectro_armonico(60 * 2 * tau_c_inf(Nr) / PARAMS["rampa_alpha"][0])
    T_r = PARAMS["rampa_T_rel"] * tau_c_inf(Nr) * hw
    ai, af = PARAMS["rampa_alpha"]
    R = PARAMS["rampa_replicas"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    a_eq = np.linspace(ai, af, 30)
    f_eq = [canonico_exacto(Nr, T_r / (a * hw), er, gr)["N0"] / Nr for a in a_eq]
    for q, (nombre, nr) in enumerate((("lenta", PARAMS["rampa_barridos_lenta"]),
                                      ("rápida", PARAMS["rampa_barridos_rapida"]))):
        neq = 300 if not args.rapido else 100
        a_t = np.concatenate([np.full(neq, ai), np.linspace(ai, af, nr), np.linspace(af, ai, nr)])
        sched = np.tile((T_r / (a_t * hw))[:, None], (1, R))
        t1 = time.time()
        res = mc_canonico(Nr, sched, er, gr, rng, "bose", propuesta="uniforme")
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
    ax[0].set_title("(a) Distribución de $N_0$ en trampa armónica (histogramas: MC)")
    ax[0].legend(fontsize=7.5)
    vm = MC["N0"][nt:].std(axis=0)
    ax[1].plot(tcan, np.sqrt(CAN["var"]), "k-", lw=1.5, label="canónico exacto")
    ax[1].plot(tmc, vm, "o", color="crimson", label="Monte Carlo")
    ax[1].plot(tg, np.sqrt(GCmc["N0"] * (GCmc["N0"] + 1)), ":", color="tab:purple", lw=1.5,
               label=r"gran canónico $\sqrt{N_0(N_0+1)}$")
    td = tcan[tcan < 1]
    ax[1].plot(td, [np.sqrt(fluct_demonio(t_ * tau_c_inf(Nmc), e_mc, g_mc)) for t_ in td], "--",
               color="tab:orange", label=r"aprox. $\sum_{n\geq 1} g_n\bar n_n(\bar n_n+1)$")
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$\Delta N_0=\sqrt{\langle N_0^2\rangle-\langle N_0\rangle^2}$")
    ax[1].set_ylim(0, 0.5 * Nmc)
    ax[1].set_title(f"(b) Fluctuaciones del condensado, N={Nmc}")
    ax[1].legend()
    guardar(fig, out, "fig09_fluctuaciones.png")

    # ================================================================== FIG 10
    print("   pregunta propia: fluctuaciones normales (~N) en la trampa ...")
    tf = PARAMS["t_fluct"]
    NF = np.array(PARAMS["N_fluct"])
    v_can, v_dem, n0_arr = [], [], []
    for N in NF:
        tau = tf * tau_c_inf(N)
        e, g, _ = espectro_armonico(60 * tau)
        ce = canonico_exacto(int(N), tau, e, g)
        v_can.append(ce["var"])
        n0_arr.append(ce["N0"])
        v_dem.append(fluct_demonio(tau, e, g))
    v_can, v_dem, n0_arr = np.array(v_can), np.array(v_dem), np.array(n0_arr)
    # Demonio de Maxwell hasta N = 10^6 para visualizar la convergencia asintótica a N^1
    NF_ext = np.unique(np.concatenate([NF, [15000, 30000, 100000, 300000, 1000000]]))
    tau_ext = tf * tau_c_inf(NF_ext)
    dem_ext = []
    for tau in tau_ext:
        e, g, _ = espectro_armonico(60 * tau)
        dem_ext.append(fluct_demonio(tau, e, g))
    dem_ext = np.array(dem_ext)
    coef_norm = (ZETA2 / ZETA3) * tf**3
    teo_lead = coef_norm * NF_ext
    teo_sub = ZETA2 * tau_ext**3 + (1.5 * np.log(tau_ext) + 1.5 * (1 + GAMMA_EM) + ZETA2) * tau_ext**2

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    p_fl = np.polyfit(np.log(NF[-4:]), np.log(v_can[-4:]), 1)
    ax[0].loglog(NF, v_can, "o", ms=6, label=f"canónico exacto (pendiente N≤{NF[-1]}: {p_fl[0]:.3f})")
    ax[0].loglog(NF_ext, dem_ext, "s--", ms=4, lw=1.1, label="aprox. $\\sum g_n\\bar n_n(\\bar n_n+1)$")
    ax[0].loglog(NF_ext, teo_lead, "k-", lw=1.1, label=rf"teoría líder $(\zeta(2)/\zeta(3))t^3 N \approx {coef_norm:.3f}N$")
    ax[0].loglog(NF, n0_arr**2, ":", color="tab:purple", lw=1.5, label=r"gran canónico $\approx N_0^2$")
    ax[0].loglog(NF_ext, 0.12 * NF_ext ** (4.0 / 3.0), "-.", color="gray", lw=1.1, label=r"$\propto N^{4/3}$ (ref. caja)")
    ax[0].set_xlabel("N")
    ax[0].set_ylabel(r"$\langle\delta N_0^2\rangle$")
    ax[0].set_title(f"(a) Fluctuaciones normales ($\\propto N$) en trampa armónica, $T/T_c$={tf}")
    ax[0].legend(fontsize=7.5)

    ax[1].semilogx(NF, v_can / NF, "o", ms=6, label="canónico exacto")
    ax[1].semilogx(NF_ext, dem_ext / NF_ext, "s--", ms=4, lw=1.1, label="aprox. $\\sum g_n\\bar n_n(\\bar n_n+1)$")
    ax[1].semilogx(NF_ext, teo_sub / NF_ext, "k--", lw=1.1, label=r"teoría + término $\propto N^{-1/3}\ln N$")
    ax[1].axhline(coef_norm, color="k", lw=1.2, label=rf"límite asintótico ${coef_norm:.4f}$")
    ax[1].set_xlabel("N")
    ax[1].set_ylabel(r"$\langle\delta N_0^2\rangle / N$")
    ax[1].set_title(r"(b) $\langle\delta N_0^2\rangle/N \to (\zeta(2)/\zeta(3))\,t^3$ (fluctuación normal)")
    ax[1].legend(fontsize=8)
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
               np.column_stack([NF, v_can, v_dem, coef_norm * NF]),
               delimiter=",", header="N,var_canonico,var_demonio,teoria_lider", comments="")
    meta = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in PARAMS.items()}
    meta.update(hw_nK_alpha1=hw, a_ho_um_alpha1=aho, modo_rapido=args.rapido,
                coef_fluct_asintotico=float(coef_norm), tiempo_s=round(time.time() - t0, 1))
    with open(os.path.join(out, "parametros.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"Listo en {time.time()-t0:.1f} s. Resultados en '{out}'.")


if __name__ == "__main__":
    main()
