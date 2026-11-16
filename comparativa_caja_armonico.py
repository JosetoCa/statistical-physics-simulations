#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
===============================================================================
 comparativa_caja_armonico.py
 Análisis comparativo: gas ideal de bosones en CAJA 3D vs. POTENCIAL ARMÓNICO 3D
-------------------------------------------------------------------------------
 Miniproyecto 2 - Física Estadística (Instituto de Física, UdeA)

 Importa directamente el espectro, los métodos numéricos (GC exacto, canónico
 exacto por recursión y Monte Carlo) y las referencias teóricas de:
   * bec_caja3d.py
   * bec_armonico3d.py

 EJES COMPARATIVOS
   1. Densidad de estados rho(eps) ~ eps^{gamma-1}: gamma = 3/2 vs gamma = 3,
      ley de potencia de la fracción térmica 1 - N0/N ~ (T/Tc)^gamma. (comp01)
   2. Capacidad calorífica y entropía: cúspide continua (1.926) vs salto
      discontinuo (10.80 -> 4.23); consecuencias termodinámicas.        (comp02)
   3. Criterio común de condensación: densidad en el espacio de fases
      D = n_term(0) lambda_T^3 -> zeta(3/2) ~ 2.612, y condensación por
      aumento de N a temperatura fija.                                 (comp03)
   4. Parámetro físico de control alpha (L = L0/alpha vs omega = alpha*omega0):
      escalamiento de alpha_c(T, N), compresión isotérmica vs adiabática,
      y condensación adiabática por cambio de geometría (caja -> trampa).(comp04)
   5. Convergencia al límite termodinámico con N (signos opuestos en dTc).(comp05)
   6. Pregunta propia: fluctuaciones del condensado en el ensamble canónico:
      fluctuaciones anómalas ~ N^{4/3} (caja) vs normales ~ N (trampa)
      frente a la catástrofe gran canónica ~ N^2.                      (comp06)

 USO
   python comparativa_caja_armonico.py
   python comparativa_caja_armonico.py --rapido
===============================================================================
"""
import argparse
import csv
import json
import os
import sys
import time
import warnings

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import zeta

import bec_caja3d as caja
import bec_armonico3d as arm

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*IntegrationWarning.*")

ZETA2 = zeta(2.0)
ZETA3 = zeta(3.0)
ZETA4 = zeta(4.0)
ZETA32 = zeta(1.5)
ZETA52 = zeta(2.5)


def densidad_espacio_fases_caja(N, taus, e, g):
    """D = n_term * lambda_T^3 en la caja uniforme: (N - N0) * (4/(pi*tau))^{3/2}."""
    taus = np.asarray(taus, float)
    D = np.empty(len(taus))
    for i, tau in enumerate(taus):
        nocc, _ = caja.gc_ocupaciones(N, tau, e, g)
        N0 = nocc[0]
        D[i] = (N - N0) * (4.0 / (np.pi * tau)) ** 1.5
    return D


def main():
    ap = argparse.ArgumentParser(description="Comparativa BEC: caja 3D vs potencial armónico 3D")
    ap.add_argument("--rapido", action="store_true", help="corrida rápida de prueba")
    ap.add_argument("--semilla", type=int, default=20261116)
    ap.add_argument("--salida", default=os.path.join("resultados", "comparativa"))
    args = ap.parse_args()

    out = args.salida
    os.makedirs(out, exist_ok=True)
    caja.estilo()
    rng = np.random.default_rng(args.semilla)
    t0 = time.time()

    e1_nK = caja.eps1_nK(1.0)
    hw_nK = arm.hw_nK(1.0)
    N_comp = 50000 if not args.rapido else 10000
    N_mc = 400 if not args.rapido else 200
    nb_term = 300 if not args.rapido else 150
    nb_med = 1500 if not args.rapido else 500

    print("=" * 74)
    print(" COMPARATIVA BEC: CAJA CÚBICA 3D vs. POTENCIAL ARMÓNICO ISOTRÓPICO 3D")
    print(f" 87Rb | Caja: L0 = {caja.PARAMS['L0_m']*1e6:.1f} um (eps1/kB = {e1_nK:.4f} nK)"
          f" | Trampa: nu0 = {arm.PARAMS['nu0_Hz']:.1f} Hz (hw/kB = {hw_nK:.4f} nK)")
    print(f" N=1000, alpha=1 -> Tc_caja = {caja.tau_c_inf(1000)*e1_nK:.2f} nK,"
          f" Tc_arm = {arm.tau_c_inf(1000)*hw_nK:.2f} nK")
    print("=" * 74)

    # ------------------------------------------------------------------ Datos base
    tg = caja.malla_t(args.rapido)
    taus_c = tg * caja.tau_c_inf(N_comp)
    taus_a = tg * arm.tau_c_inf(N_comp)
    ec, gc, _ = caja.espectro_caja(55 * taus_c.max(), "periodica")
    ea, ga, _ = arm.espectro_armonico(55 * taus_a.max())
    GC_c = caja.gc_barrido(N_comp, taus_c, ec, gc)
    GC_a = arm.gc_barrido(N_comp, taus_a, ea, ga)

    # También N=1000 para ver evolución y calibración alpha=1
    ec1, gc1, _ = caja.espectro_caja(55 * 2.0 * caja.tau_c_inf(1000), "periodica")
    ea1, ga1, _ = arm.espectro_armonico(55 * 2.0 * arm.tau_c_inf(1000))
    GC_c1 = caja.gc_barrido(1000, tg * caja.tau_c_inf(1000), ec1, gc1)
    GC_a1 = arm.gc_barrido(1000, tg * arm.tau_c_inf(1000), ea1, ga1)

    T_teo = np.linspace(0.01, 2.0, 200)
    TEO_c = caja.teoria_caja(T_teo)
    TEO_a = arm.teoria_armonico(T_teo)

    # Monte Carlo comparativo a igual N_mc
    tmc = np.linspace(0.15, 1.75, 13 if not args.rapido else 9)
    ec_mc, gc_mc, _ = caja.espectro_caja(60 * 2.0 * caja.tau_c_inf(N_mc), "periodica")
    ea_mc, ga_mc, _ = arm.espectro_armonico(60 * 2.0 * arm.tau_c_inf(N_mc))
    taus_mc_c = tmc * caja.tau_c_inf(N_mc)
    taus_mc_a = tmc * arm.tau_c_inf(N_mc)
    print(f"[1/6] Monte Carlo comparativo (N={N_mc}) ...")
    MC_c = caja.mc_canonico(N_mc, np.tile(taus_mc_c, (nb_term + nb_med, 1)), ec_mc, gc_mc,
                            rng, "bose", barrido_occ=nb_term, propuesta="termica")
    MC_a = arm.mc_canonico(N_mc, np.tile(taus_mc_a, (nb_term + nb_med, 1)), ea_mc, ga_mc,
                           rng, "bose", barrido_occ=nb_term, propuesta="termica")
    N0c_m, N0c_e = caja.media_error(MC_c["N0"][nb_term:])
    N0a_m, N0a_e = arm.media_error(MC_a["N0"][nb_term:])
    Cc_m, Cc_e = caja.cv_mc(MC_c["E"][nb_term:], taus_mc_c)
    Ca_m, Ca_e = arm.cv_mc(MC_a["E"][nb_term:], taus_mc_a)

    # ========================================================== COMP 1: DOS & f0
    print("[2/6] Figuras comparativas ...")
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    # (a) Conteo acumulado de estados N_est(E) vs E/Tc
    E_c = ec * e1_nK / (caja.tau_c_inf(N_comp) * e1_nK)   # E / k_B Tc
    E_a = ea * hw_nK / (arm.tau_c_inf(N_comp) * hw_nK)
    mc_dos = (E_c > 0) & (E_c <= 2.5)
    ma_dos = (E_a > 0) & (E_a <= 2.5)
    ax[0].loglog(E_c[mc_dos], np.cumsum(gc)[mc_dos] / N_comp, "b-", lw=1.6,
                 label=r"caja 3D: $\mathcal{N}(\varepsilon)\propto \varepsilon^{3/2}$")
    ax[0].loglog(E_a[ma_dos], np.cumsum(ga)[ma_dos] / N_comp, "r-", lw=1.6,
                 label=r"armónico 3D: $\mathcal{N}(\varepsilon)\propto \varepsilon^3$")
    ax[0].set_xlabel(r"$(\varepsilon-\varepsilon_0) / k_B T_c^{\infty}$")
    ax[0].set_ylabel(r"estados acumulados $\mathcal{N}(\varepsilon)/N$")
    ax[0].set_title(f"(a) Espectro discreto acumulado (N={N_comp})")
    ax[0].legend(fontsize=8.5)

    # (b) Fracción condensada
    ax[1].plot(tg, GC_c["N0"] / N_comp, "b-", lw=1.6, label=f"caja GC (N={N_comp})")
    ax[1].plot(tg, GC_a["N0"] / N_comp, "r-", lw=1.6, label=f"armónico GC (N={N_comp})")
    ax[1].errorbar(tmc, N0c_m / N_mc, N0c_e / N_mc, fmt="bo", ms=4, capsize=2, label=f"caja MC (N={N_mc})")
    ax[1].errorbar(tmc, N0a_m / N_mc, N0a_e / N_mc, fmt="rs", ms=4, capsize=2, label=f"armónico MC (N={N_mc})")
    ax[1].plot(T_teo, TEO_c["f0"], "b--", lw=1.3, alpha=0.65, label=r"teoría $1-t^{3/2}$")
    ax[1].plot(T_teo, TEO_a["f0"], "r--", lw=1.3, alpha=0.65, label=r"teoría $1-t^3$")
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[1].set_title("(b) Fracción condensada: mayor condensado en la trampa")
    ax[1].legend(fontsize=7.8)

    # (c) Exponente térmico de agotamiento (1 - N0/N) ~ t^gamma
    m_fit = (tg >= 0.15) & (tg <= 0.70)
    f_ex_c = 1.0 - GC_c["N0"] / N_comp
    f_ex_a = 1.0 - GC_a["N0"] / N_comp
    g_fit_c = np.polyfit(np.log(tg[m_fit]), np.log(f_ex_c[m_fit]), 1)[0]
    g_fit_a = np.polyfit(np.log(tg[m_fit]), np.log(f_ex_a[m_fit]), 1)[0]
    m_sub = tg < 0.95
    ax[2].loglog(tg[m_sub], f_ex_c[m_sub], "b-", lw=1.6,
                 label=f"caja (ajuste $\\gamma = {g_fit_c:.3f}$, teo. 1.500)")
    ax[2].loglog(tg[m_sub], f_ex_a[m_sub], "r-", lw=1.6,
                 label=f"armónico (ajuste $\\gamma = {g_fit_a:.3f}$, teo. 3.000)")
    ax[2].loglog(tg[m_sub], tg[m_sub] ** 1.5, "b:", lw=1.2)
    ax[2].loglog(tg[m_sub], tg[m_sub] ** 3.0, "r:", lw=1.2)
    ax[2].set_xlabel(r"$T/T_c^{\infty}$")
    ax[2].set_ylabel(r"fracción térmica $N_{\mathrm{ex}}/N$")
    ax[2].set_title(r"(c) Ley de potencia térmica $N_{\mathrm{ex}}/N \propto (T/T_c)^\gamma$")
    ax[2].legend(fontsize=8)
    caja.guardar(fig, out, "comp01_densidad_estados_y_fraccion.png")

    # ========================================================== COMP 2: Cv & S
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax[0].plot(tg, GC_c["C"] / N_comp, "b-", lw=1.7, label=f"caja GC (N={N_comp})")
    ax[0].plot(tg, GC_a["C"] / N_comp, "r-", lw=1.7, label=f"armónico GC (N={N_comp})")
    ax[0].errorbar(tmc, Cc_m / N_mc, Cc_e / N_mc, fmt="bo", ms=4, capsize=2, label=f"caja MC (N={N_mc})")
    ax[0].errorbar(tmc, Ca_m / N_mc, Ca_e / N_mc, fmt="rs", ms=4, capsize=2, label=f"armónico MC (N={N_mc})")
    ax[0].plot(T_teo, TEO_c["C"], "b--", lw=1.2, alpha=0.6, label="teoría caja (cúspide 1.926)")
    tm = T_teo <= 1.0
    ax[0].plot(T_teo[tm], TEO_a["C"][tm], "r--", lw=1.2, alpha=0.6, label="teoría armónico (salto 10.80→4.23)")
    ax[0].plot(T_teo[~tm], TEO_a["C"][~tm], "r--", lw=1.2, alpha=0.6)
    ax[0].plot([1.0, 1.0], [TEO_a["C"][~tm][0], TEO_a["C"][tm][-1]], "r:", lw=1.2, alpha=0.6)
    ax[0].set_xlabel(r"$T/T_c^{\infty}$")
    ax[0].set_ylabel(r"$C / N k_B$")
    ax[0].set_title(r"(a) Capacidad calorífica: $\gamma=3/2$ (cúspide) vs $\gamma=3$ (salto)")
    ax[0].legend(fontsize=8)

    ax[1].plot(tg, GC_c["S"] / N_comp, "b-", lw=1.7, label=f"entropía caja $S/Nk_B$ (en $T_c$: {5/2*ZETA52/ZETA32:.2f})")
    ax[1].plot(tg, GC_a["S"] / N_comp, "r-", lw=1.7, label=f"entropía armónico $S/Nk_B$ (en $T_c$: {4*ZETA4/ZETA3:.2f})")
    ax[1].plot(T_teo, TEO_c["S"], "b--", lw=1.1, alpha=0.6)
    ax[1].plot(T_teo, TEO_a["S"], "r--", lw=1.1, alpha=0.6)
    ax[1].axvline(1.0, color="gray", ls=":", lw=1)
    ax[1].set_xlabel(r"$T/T_c^{\infty}$")
    ax[1].set_ylabel(r"$S / N k_B$")
    ax[1].set_title("(b) Entropía por partícula: mayor capacidad térmica en trampa")
    ax[1].legend(fontsize=8.2)
    caja.guardar(fig, out, "comp02_calor_especifico_y_entropia.png")

    # ============================================== COMP 3: DENSIDAD ESPACIO FASES & N
    print("[3/6] Criterio común: densidad en el espacio de fases y barrido en N ...")
    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.6))
    for N_d, ls in ((1000, "--"), (N_comp, "-")):
        tc_c = tg * caja.tau_c_inf(N_d)
        tc_a = tg * arm.tau_c_inf(N_d)
        ec_d, gc_d, _ = caja.espectro_caja(55 * tc_c.max(), "periodica")
        ea_d, ga_d, _ = arm.espectro_armonico(55 * tc_a.max())
        Dc = densidad_espacio_fases_caja(N_d, tc_c, ec_d, gc_d)
        Da, Dlda = arm.densidad_espacio_fases_centro(N_d, tc_a, ea_d, ga_d)
        ax[0].plot(tg, Dc, ls, color="tab:blue", lw=1.5, label=f"caja uniforme N={N_d}")
        ax[0].plot(tg, Da, ls, color="tab:red", lw=1.5, label=f"armónico centro cuántico N={N_d}")
        if N_d == N_comp:
            ax[0].plot(tg, Dlda, ":", color="darkred", lw=1.5, label=f"armónico LDA (N={N_d})")
    ax[0].axhline(ZETA32, color="k", ls="-.", lw=1.2, label=rf"saturación universal $\zeta(3/2)\approx{ZETA32:.3f}$")
    ax[0].set_xlabel(r"$T/T_c^{\infty}$")
    ax[0].set_ylabel(r"$\mathcal{D} = n_{\mathrm{térm}}(\mathbf{0})\,\lambda_T^3$")
    ax[0].set_title(r"(a) Criterio común: saturación en $\mathcal{D} = \zeta(3/2)$")
    ax[0].legend(fontsize=7.6)

    # (b) Segunda ruta a la condensación: T fija (~18.5 nK), alpha=1, aumentar N
    T_fija = 18.5
    N_barr = np.unique(np.round(np.logspace(np.log10(200), np.log10(20000), 28)).astype(int))
    N0_c_N, N0_a_N = [], []
    tau_c_fija = T_fija / e1_nK
    tau_a_fija = T_fija / hw_nK
    ec_f, gc_f, _ = caja.espectro_caja(60 * tau_c_fija, "periodica")
    ea_f, ga_f, _ = arm.espectro_armonico(60 * tau_a_fija)
    for Nb in N_barr:
        nocc_c, _ = caja.gc_ocupaciones(int(Nb), tau_c_fija, ec_f, gc_f)
        nocc_a, _ = arm.gc_ocupaciones(int(Nb), tau_a_fija, ea_f, ga_f)
        N0_c_N.append(nocc_c[0])
        N0_a_N.append(nocc_a[0])
    N0_c_N, N0_a_N = np.array(N0_c_N), np.array(N0_a_N)
    Nc_c = ZETA32 * (np.pi * tau_c_fija / 4.0) ** 1.5
    Nc_a = ZETA3 * tau_a_fija ** 3
    ax[1].plot(N_barr, N0_c_N, "b-", lw=1.6, label=rf"caja $N_0$ ($N_c^\infty\approx{Nc_c:.0f}$)")
    ax[1].plot(N_barr, N_barr - N0_c_N, "b--", lw=1.3, label=r"caja $N_{\mathrm{ex}}$ (satura en $N_c$)")
    ax[1].plot(N_barr, N0_a_N, "r-", lw=1.6, label=rf"armónico $N_0$ ($N_c^\infty\approx{Nc_a:.0f}$)")
    ax[1].plot(N_barr, N_barr - N0_a_N, "r--", lw=1.3, label=r"armónico $N_{\mathrm{ex}}$ (satura en $N_c$)")
    ax[1].axvline(0.5 * (Nc_c + Nc_a), color="gray", ls=":", lw=1)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("número total de partículas $N$")
    ax[1].set_ylabel(r"partículas ($N_0$ y $N_{\mathrm{ex}}$)")
    ax[1].set_title(f"(b) Condensación aumentando N a T={T_fija} nK fija ($\\alpha=1$)")
    ax[1].legend(fontsize=7.8)
    caja.guardar(fig, out, "comp03_espacio_fases_y_saturacion_N.png")

    # ============================================= COMP 4: PARÁMETRO ALPHA
    print("[4/6] Comparativa del parámetro de control alpha y compresión adiabática ...")
    alphas = np.logspace(np.log10(0.35), np.log10(3.5), 180)
    tau_tab_c = np.logspace(np.log10(0.02 * caja.tau_c_inf(1000)), np.log10(6.0 * caja.tau_c_inf(1000)), 300)
    tau_tab_a = np.logspace(np.log10(0.02 * arm.tau_c_inf(1000)), np.log10(6.0 * arm.tau_c_inf(1000)), 300)
    ec_t, gc_t, _ = caja.espectro_caja(55 * tau_tab_c.max(), "periodica")
    ea_t, ga_t, _ = arm.espectro_armonico(55 * tau_tab_a.max())
    TAB_c = caja.gc_barrido(1000, tau_tab_c, ec_t, gc_t)
    TAB_a = arm.gc_barrido(1000, tau_tab_a, ea_t, ga_t)
    f0_c = lambda tau: np.interp(np.log(tau), np.log(tau_tab_c), TAB_c["N0"] / 1000.0)
    f0_a = lambda tau: np.interp(np.log(tau), np.log(tau_tab_a), TAB_a["N0"] / 1000.0)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for T_nK, ls in ((18.5, "-"), (40.0, "--")):
        ax[0].plot(alphas, f0_c(T_nK / (alphas**2 * e1_nK)), ls, color="tab:blue", lw=1.6,
                   label=f"caja T={T_nK:.1f} nK")
        ax[0].plot(alphas, f0_a(T_nK / (alphas * hw_nK)), ls, color="tab:red", lw=1.6,
                   label=f"armónico T={T_nK:.1f} nK")
    ax[0].axvline(1.0, color="gray", ls=":", lw=1)
    ax[0].set_xscale("log")
    ax[0].set_xlabel(r"parámetro de confinamiento $\alpha$")
    ax[0].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[0].set_title(r"(a) Compresión isotérmica ($N=1000$): $\alpha_c^{\mathrm{caja}}\propto\sqrt{T}$ vs $\alpha_c^{\mathrm{arm}}\propto T$")
    ax[0].legend(fontsize=7.8)

    # (b) Escalamiento de alpha_c(T) y alpha_c(N)
    Ts = np.linspace(5.0, 80.0, 50)
    ac_T_c = np.sqrt(Ts / (caja.tau_c_inf(1000) * e1_nK))
    ac_T_a = Ts / (arm.tau_c_inf(1000) * hw_nK)
    Ns = np.logspace(2, 5, 40)
    ac_N_c = np.sqrt(20.0 / (caja.tau_c_inf(Ns) * e1_nK))
    ac_N_a = 20.0 / (arm.tau_c_inf(Ns) * hw_nK)
    ax[1].loglog(Ts, ac_T_c, "b-", lw=1.6, label=r"caja $\alpha_c(T, N=1000)\propto T^{1/2}$")
    ax[1].loglog(Ts, ac_T_a, "r-", lw=1.6, label=r"armónico $\alpha_c(T, N=1000)\propto T^{1}$")
    ax2 = ax[1].twiny()
    ax2.loglog(Ns, ac_N_c, "b--", lw=1.2, label=r"caja $\alpha_c(N, 20\mathrm{nK})\propto N^{-1/3}$")
    ax2.loglog(Ns, ac_N_a, "r--", lw=1.2, label=r"armónico $\alpha_c(N, 20\mathrm{nK})\propto N^{-1/3}$")
    ax2.set_xlabel("N (curvas discontinuas, T=20 nK)", fontsize=9)
    ax[1].set_xlabel("T [nK] (curvas continuas, N=1000)")
    ax[1].set_ylabel(r"$\alpha_c$")
    ax[1].set_ylim(0.06, 7.5)
    ax[1].set_title(r"(b) Leyes de escala de $\alpha_c$")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, fontsize=7.0, loc="lower left")

    # (c) Condensación adiabática por cambio de forma (S/N fijo): N0/N vs S/(N k_B)
    ax[2].plot(GC_c["S"] / N_comp, GC_c["N0"] / N_comp, "b-", lw=1.7, label=f"caja (N={N_comp})")
    ax[2].plot(GC_a["S"] / N_comp, GC_a["N0"] / N_comp, "r-", lw=1.7, label=f"armónico (N={N_comp})")
    ax[2].plot(TEO_c["S"], TEO_c["f0"], "b--", lw=1.1, alpha=0.6)
    ax[2].plot(TEO_a["S"], TEO_a["f0"], "r--", lw=1.1, alpha=0.6)
    ax[2].annotate("", xy=(1.5, 1.0 - 1.5 / (4 * ZETA4 / ZETA3)), xytext=(1.5, 0.03),
                   arrowprops=dict(arrowstyle="->", color="darkgreen", lw=2))
    ax[2].text(1.58, 0.28, "deformación adiabática\n(caja → armónico a S/N=1.5)\nproduce BEC (~58%)",
               color="darkgreen", fontsize=8)
    ax[2].set_xlim(0, 4.5)
    ax[2].set_ylim(-0.02, 1.02)
    ax[2].set_xlabel(r"entropía por partícula $S / N k_B$")
    ax[2].set_ylabel(r"$\langle N_0\rangle/N$")
    ax[2].set_title(r"(c) $\alpha$ conserva $S$ y no condensa; cambiar forma sí")
    ax[2].legend(fontsize=8)
    caja.guardar(fig, out, "comp04_parametro_alpha_comparativa.png")

    # ============================================== COMP 5: CONVERGENCIA EN N
    print("[5/6] Convergencia con N (tamaño finito) ...")
    Nfs = np.array([100, 215, 464, 1000, 2154, 4642, 10000, 21544, 46416, 100000]
                   if not args.rapido else [100, 316, 1000, 3162, 10000, 31623, 100000])
    dTc_c, dTc_a, f0_Tc_c, f0_Tc_a = [], [], [], []
    for Nf in Nfs:
        tc_c = caja.tau_c_inf(Nf)
        tc_a = arm.tau_c_inf(Nf)
        ec_n, gc_n, _ = caja.espectro_caja(60 * 4 * tc_c, "periodica")
        ea_n, ga_n, _ = arm.espectro_armonico(60 * 4 * tc_a)
        dTc_c.append(caja.tau_c_finito(Nf, ec_n, gc_n) / tc_c - 1.0)
        dTc_a.append(caja.tau_c_finito(Nf, ea_n, ga_n, tau_est=tc_a) / tc_a - 1.0)
        nocc_c, _ = caja.gc_ocupaciones(int(Nf), tc_c, ec_n, gc_n)
        nocc_a, _ = arm.gc_ocupaciones(int(Nf), tc_a, ea_n, ga_n)
        f0_Tc_c.append(nocc_c[0] / Nf)
        f0_Tc_a.append(nocc_a[0] / Nf)
    dTc_c, dTc_a = np.array(dTc_c), np.array(dTc_a)
    f0_Tc_c, f0_Tc_a = np.array(f0_Tc_c), np.array(f0_Tc_a)

    fig, ax = plt.subplots(1, 2, figsize=(12.2, 4.6))
    xN = Nfs ** (-1.0 / 3.0)
    pc_fs = np.polyfit(xN[-4:], dTc_c[-4:], 1)
    pa_fs = np.polyfit(xN[-4:], dTc_a[-4:], 1)
    coef_per = 2 * abs(caja.Z3_1) / (3 * np.pi) * ZETA32 ** (-2 / 3)
    coef_arm = -ZETA2 / (2 * ZETA3 ** (2 / 3))
    xx = np.linspace(0, xN.max(), 50)
    ax[0].plot(xN, dTc_c, "bo", label=f"caja periódica (pend. {pc_fs[0]:+.3f}, teo. {coef_per:+.3f})")
    ax[0].plot(xx, coef_per * xx, "b:", lw=1.4)
    ax[0].plot(xN, dTc_a, "rs", label=f"armónico (pend. {pa_fs[0]:+.3f}, teo. {coef_arm:+.3f})")
    ax[0].plot(xx, coef_arm * xx, "r:", lw=1.4)
    ax[0].axhline(0, color="k", lw=0.7)
    ax[0].set_xlabel(r"$N^{-1/3}$")
    ax[0].set_ylabel(r"$T_c(N)/T_c^{\infty} - 1$")
    ax[0].set_title(r"(a) Corrimiento de $T_c(N)$: signos opuestos ($\propto N^{-1/3}$)")
    ax[0].legend(fontsize=8)

    sc_f0_c = np.polyfit(np.log(Nfs[-4:]), np.log(f0_Tc_c[-4:]), 1)[0]
    sc_f0_a = np.polyfit(np.log(Nfs[-4:]), np.log(f0_Tc_a[-4:]), 1)[0]
    ax[1].loglog(Nfs, f0_Tc_c, "bo-", lw=1.4, label=f"caja en $T_c^\\infty$ (pendiente {sc_f0_c:.3f})")
    ax[1].loglog(Nfs, f0_Tc_a, "rs-", lw=1.4, label=f"armónico en $T_c^\\infty$ (pendiente {sc_f0_a:.3f})")
    ax[1].loglog(Nfs, np.abs(dTc_c), "b^:", lw=1.1, label=r"$|\Delta T_c/T_c|$ caja")
    ax[1].loglog(Nfs, np.abs(dTc_a), "rv:", lw=1.1, label=r"$|\Delta T_c/T_c|$ armónico")
    ax[1].set_xlabel("N")
    ax[1].set_ylabel("desviación respecto a $N\\to\\infty$")
    ax[1].set_title(r"(b) Convergencia al límite termodinámico en $T_c^\infty$")
    ax[1].legend(fontsize=7.8)
    caja.guardar(fig, out, "comp05_convergencia_tamano_finito.png")

    # ========================================= COMP 6: PREGUNTA PROPIA FLUCT
    print("[6/6] Pregunta propia comparada: fluctuaciones anómalas vs normales ...")
    tf = 0.5
    NF = np.array([100, 200, 400, 800, 1600, 3200, 6400] if not args.rapido else [100, 200, 400, 800, 1600])
    var_c, var_a, n0_c_fl, n0_a_fl = [], [], [], []
    for Nf in NF:
        tc_c = tf * caja.tau_c_inf(Nf)
        tc_a = tf * arm.tau_c_inf(Nf)
        ec_fl, gc_fl, _ = caja.espectro_caja(60 * tc_c, "periodica")
        ea_fl, ga_fl, _ = arm.espectro_armonico(60 * tc_a)
        cec = caja.canonico_exacto(int(Nf), tc_c, ec_fl, gc_fl)
        cea = arm.canonico_exacto(int(Nf), tc_a, ea_fl, ga_fl)
        var_c.append(cec["var"]); n0_c_fl.append(cec["N0"])
        var_a.append(cea["var"]); n0_a_fl.append(cea["N0"])
    var_c, var_a = np.array(var_c), np.array(var_a)
    n0_c_fl, n0_a_fl = np.array(n0_c_fl), np.array(n0_a_fl)

    # Extensión con demonio de Maxwell hasta N=10^5 para visualizar la asíntota exacta
    NF_ext = np.unique(np.concatenate([NF, [15000, 40000, 100000]]))
    dem_c, dem_a = [], []
    for Nf in NF_ext:
        tc_c = tf * caja.tau_c_inf(Nf)
        tc_a = tf * arm.tau_c_inf(Nf)
        ec_fl, gc_fl, _ = caja.espectro_caja(60 * tc_c, "periodica")
        ea_fl, ga_fl, _ = arm.espectro_armonico(60 * tc_a)
        dem_c.append(caja.fluct_demonio(tc_c, ec_fl, gc_fl))
        dem_a.append(arm.fluct_demonio(tc_a, ea_fl, ga_fl))
    dem_c, dem_a = np.array(dem_c), np.array(dem_a)

    # También desviación estándar MC en función de T a N=N_mc
    std_mc_c = MC_c["N0"][nb_term:].std(axis=0)
    std_mc_a = MC_a["N0"][nb_term:].std(axis=0)
    std_can_c = np.array([np.sqrt(caja.canonico_exacto(N_mc, t, ec_mc, gc_mc)["var"]) for t in taus_mc_c])
    std_can_a = np.array([np.sqrt(arm.canonico_exacto(N_mc, t, ea_mc, ga_mc)["var"]) for t in taus_mc_a])

    slope_c = np.polyfit(np.log(NF_ext[-4:]), np.log(dem_c[-4:]), 1)[0]
    slope_a = np.polyfit(np.log(NF_ext[-4:]), np.log(dem_a[-4:]), 1)[0]
    slope_c_ex = np.polyfit(np.log(NF[-4:]), np.log(var_c[-4:]), 1)[0]
    slope_a_ex = np.polyfit(np.log(NF[-4:]), np.log(var_a[-4:]), 1)[0]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    ax[0].loglog(NF, var_c, "bo", ms=5.5, label=f"caja canónico exacto (pend. {slope_c_ex:.2f})")
    ax[0].loglog(NF_ext, dem_c, "b--", lw=1.2, label=f"caja demonio hasta $10^5$ (pend. {slope_c:.3f}, teo. 1.333)")
    ax[0].loglog(NF, var_a, "rs", ms=5.5, label=f"armónico canónico exacto (pend. {slope_a_ex:.2f})")
    ax[0].loglog(NF_ext, dem_a, "r--", lw=1.2, label=f"armónico demonio hasta $10^5$ (pend. {slope_a:.3f}, teo. 1.000)")
    ax[0].loglog(NF, n0_a_fl**2, ":", color="tab:purple", lw=1.4, label=r"gran canónico $\approx N_0^2\propto N^2$")
    ax[0].set_xlabel("N")
    ax[0].set_ylabel(r"$\langle\delta N_0^2\rangle$")
    ax[0].set_title(f"(a) Escalamiento de la varianza a $T/T_c$={tf}")
    ax[0].legend(fontsize=7.2)

    ax[1].semilogx(NF, var_c / NF, "bo", ms=5.5, label="caja canónico")
    ax[1].semilogx(NF_ext, dem_c / NF_ext, "b--", lw=1.2, label=r"caja ($\propto N^{1/3}$, diverge)")
    ax[1].semilogx(NF, var_a / NF, "rs", ms=5.5, label="armónico canónico")
    ax[1].semilogx(NF_ext, dem_a / NF_ext, "r--", lw=1.2, label=r"armónico ($\to (\zeta(2)/\zeta(3))t^3$)")
    ax[1].axhline((ZETA2 / ZETA3) * tf**3, color="r", ls=":", lw=1.2)
    ax[1].set_xlabel("N")
    ax[1].set_ylabel(r"$\langle\delta N_0^2\rangle / N$")
    ax[1].set_title(r"(b) $\langle\delta N_0^2\rangle/N$: anómalo (caja) vs normal (trampa)")
    ax[1].legend(fontsize=7.6)

    ax[2].plot(tmc, std_can_c / np.sqrt(N_mc), "b-", lw=1.5, label=f"caja canónico (N={N_mc})")
    ax[2].plot(tmc, std_mc_c / np.sqrt(N_mc), "bo", ms=4.5, label="caja MC")
    ax[2].plot(tmc, std_can_a / np.sqrt(N_mc), "r-", lw=1.5, label=f"armónico canónico (N={N_mc})")
    ax[2].plot(tmc, std_mc_a / np.sqrt(N_mc), "rs", ms=4.5, label="armónico MC")
    ax[2].set_xlabel(r"$T/T_c^{\infty}$")
    ax[2].set_ylabel(r"$\Delta N_0 / \sqrt{N}$")
    ax[2].set_title(f"(c) Fluctuaciones normalizadas vs T (N={N_mc})")
    ax[2].legend(fontsize=7.8)
    caja.guardar(fig, out, "comp06_pregunta_propia_fluctuaciones.png")

    # ========================================================== TABLA RESUMEN
    cv_peak_c = float((GC_c["C"] / N_comp).max())
    cv_peak_a = float((GC_a["C"] / N_comp).max())
    resumen = [
        ("Espectro de una partícula", "Cuadrático en k (eps ~ n^2)", "Lineal en n (eps ~ n)"),
        ("Exponente densidad de estados gamma", "3/2 = 1.500", "3.000"),
        ("Exponente térmico ajustado (N_ex/N ~ t^gamma)", f"{g_fit_c:.4f}", f"{g_fit_a:.4f}"),
        ("Tc_inf(N=1000, alpha=1) [nK]", f"{caja.tau_c_inf(1000)*e1_nK:.3f}", f"{arm.tau_c_inf(1000)*hw_nK:.3f}"),
        ("Dependencia con parámetro alpha", "L = L0/alpha => Tc ~ alpha^2", "omega = alpha*omega0 => Tc ~ alpha"),
        ("alpha_c(T, N)", "prop. T^{1/2} * N^{-1/3}", "prop. T * N^{-1/3}"),
        ("Compresión adiabática (alpha)", "No condensa (S = S(T/alpha^2))", "No condensa (S = S(T/alpha))"),
        ("C(Tc)/NkB teórico / numérico", f"1.926 (cúspide) / {cv_peak_c:.3f}", f"10.805 -> 4.228 (salto) / {cv_peak_a:.3f}"),
        ("Entropía en Tc: S(Tc)/NkB teórico", f"{5/2*ZETA52/ZETA32:.4f}", f"{4*ZETA4/ZETA3:.4f}"),
        ("C clásico (T -> inf) / NkB", "3/2 = 1.500", "3.000 (Dulong-Petit)"),
        ("Corrimiento Tc(N)/Tc_inf - 1 [N^{-1/3}]", f"{pc_fs[0]:+.4f} (teo. {coef_per:+.4f})", f"{pa_fs[0]:+.4f} (teo. {coef_arm:+.4f})"),
        ("Saturación espacio de fases D = n(0) lambda^3", "zeta(3/2) = 2.612 (uniforme)", "zeta(3/2) = 2.612 (en r=0, conv. N^{-1/6})"),
        ("Fluctuaciones var(N0) ~ N^beta (canónico ex./10^5)", f"beta={slope_c_ex:.3f}/{slope_c:.3f} (teo. 4/3=1.333)", f"beta={slope_a_ex:.3f}/{slope_a:.3f} (teo. 1.000)"),
    ]
    csv_path = os.path.join(out, "resumen_comparativo.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["Propiedad", "Caja_3D", "Potencial_armonico_3D"])
        w.writerows(resumen)
    print(f"   -> {csv_path}")

    meta = dict(
        modo_rapido=args.rapido,
        N_comp=N_comp,
        N_mc=N_mc,
        gamma_caja=float(g_fit_c),
        gamma_armonico=float(g_fit_a),
        pendiente_dTc_caja=float(pc_fs[0]),
        pendiente_dTc_armonico=float(pa_fs[0]),
        pendiente_fluct_caja_ex=float(slope_c_ex),
        pendiente_fluct_caja_1e5=float(slope_c),
        pendiente_fluct_armonico_ex=float(slope_a_ex),
        pendiente_fluct_armonico_1e5=float(slope_a),
        tiempo_s=round(time.time() - t0, 1),
    )
    with open(os.path.join(out, "resumen_comparativo.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2, ensure_ascii=False)
    print(f"Listo en {time.time()-t0:.1f} s. Resultados en '{out}'.")


if __name__ == "__main__":
    main()
