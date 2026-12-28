# Desarrollo teórico completo y metodología computacional: Condensación de Bose–Einstein en caja 3D y potencial armónico 3D

Este documento presenta el desarrollo teórico paso a paso (nivel de último año de pregrado en Física) y la descripción exhaustiva de la implementación computacional y los resultados obtenidos en los tres scripts del proyecto:

1. [`bec_caja3d.py`](../bec_caja3d.py) — Gas ideal de bosones en una **caja cúbica 3D** ($L = L_0/\alpha$).
2. [`bec_armonico3d.py`](../bec_armonico3d.py) — Gas ideal de bosones en un **potencial armónico isotrópico 3D** ($\omega = \alpha\,\omega_0$).
3. [`comparativa_caja_armonico.py`](../comparativa_caja_armonico.py) — **Comparativa cuantitativa** entre ambos confinamientos.

De acuerdo con el planteamiento de [Miniproyecto2_Nov2026.pdf](../Miniproyecto2_Nov2026.pdf), **las fórmulas analíticas del límite termodinámico no se utilizan para resolver el problema**, sino exclusivamente como referencia de contraste. Toda la física observada emerge de resolver el **espectro cuántico discreto** de una partícula mediante tres algoritmos independientes: gran canónico exacto, canónico exacto por recursión y Monte Carlo canónico bosónico.

---

## Tabla de contenidos

1. [Fundamentos estadísticos y espectros discretos de una partícula](#1-fundamentos-estadísticos-y-espectros-discretos-de-una-partícula)
2. [Derivación paso a paso de la teoría del límite termodinámico y tamaño finito](#2-derivación-paso-a-paso-de-la-teoría-del-límite-termodinámico-y-tamaño-finito)
3. [Parámetro de control $\alpha$, compresión adiabática, espacio de fases e isotermas](#3-parámetro-de-control-alpha-compresión-adiabática-espacio-de-fases-e-isotermas)
4. [Arquitectura del código y derivación de cada método numérico](#4-arquitectura-del-código-y-derivación-de-cada-método-numérico)
5. [Pregunta propia: derivación completa de las fluctuaciones del condensado](#5-pregunta-propia-derivación-completa-de-las-fluctuaciones-del-condensado)
6. [Síntesis de resultados observados y guía de figuras](#6-síntesis-de-resultados-observados-y-guía-de-figuras)

---

## 1. Fundamentos estadísticos y espectros discretos de una partícula

### 1.1. Derivación de la distribución de Bose–Einstein en el ensamble gran canónico

Consideremos $N$ bosones idénticos de espín entero y sin interacciones mutuas, gobernados por un hamiltoniano aditivo de una partícula $H = \sum_{p=1}^N h_p$. Sean $\{|\alpha\rangle\}$ los autoestados ortonormales de $h$ con energías $\varepsilon_\alpha$, agrupados en niveles energéticos distintos $\{\varepsilon_l, g_l\}_{l\ge 0}$, donde $\varepsilon_0 < \varepsilon_1 < \dots$ y $g_l$ es la degeneración del nivel $l$ (en ambos modelos estudiados, el estado fundamental es no degenerado: $g_0 = 1$).

Al no existir principio de exclusión de Pauli, un microestado completamente simétrico en el espacio de Fock queda unívocamente especificado por los números de ocupación $\{n_\alpha\}$ con $n_\alpha \in \{0, 1, 2, \dots\}$. Su energía total y número total de partículas son $E(\{n_\alpha\}) = \sum_\alpha n_\alpha \varepsilon_\alpha$ y $N(\{n_\alpha\}) = \sum_\alpha n_\alpha$. En el ensamble gran canónico a temperatura $T$ ($\beta \equiv 1/(k_B T)$) y potencial químico $\mu$, la gran función de partición es:
$$\mathcal{Z}(T, \mu) = \sum_{\{n_\alpha\}} e^{-\beta \sum_\alpha (\varepsilon_\alpha - \mu) n_\alpha} = \prod_\alpha \left( \sum_{n_\alpha = 0}^{\infty} \left[e^{-\beta(\varepsilon_\alpha - \mu)}\right]^{n_\alpha} \right).$$

Para que la serie geométrica converja en todos los estados —empezando por el fundamental $\alpha = 0$—, la razón debe satisfacer estrictamente $e^{-\beta(\varepsilon_0 - \mu)} < 1$, lo cual impone la cota física fundamental:
$$\mu < \varepsilon_0.$$

Introduciendo las energías de excitación respecto al estado fundamental,
$$e_l \equiv \varepsilon_l - \varepsilon_0 \ge 0 \qquad (e_0 = 0),$$
y el parámetro adimensional positivo
$$x \equiv \beta(\varepsilon_0 - \mu) = -\ln z > 0, \qquad z \equiv e^{\beta(\mu - \varepsilon_0)} \in (0, 1),$$
la gran función de partición y el gran potencial $\Omega = -k_B T \ln\mathcal{Z}$ toman la forma:
$$\mathcal{Z} = \prod_{l=0}^{\infty} \left(\frac{1}{1 - e^{-\beta e_l - x}}\right)^{g_l}, \qquad \Omega(T, \mu) = k_B T \sum_{l=0}^{\infty} g_l \ln\!\left(1 - e^{-\beta e_l - x}\right).$$

A partir de $\Omega$, se obtienen directamente los tres observables termodinámicos implementados en `gc_barrido` (`bec_caja3d.py`):
1. **Ocupación promedio por estado** en el nivel $l$:
   $$\langle n_l \rangle = \frac{1}{g_l}\frac{\partial \Omega}{\partial \varepsilon_l} = \frac{1}{e^{\beta e_l + x} - 1},$$
   de modo que la condición de número medio total $N = -\partial\Omega/\partial\mu$ fija $x(T, N)$ mediante la ecuación implícita:
   $$N = \underbrace{\frac{1}{e^x - 1}}_{N_0} + \sum_{l \ge 1} \frac{g_l}{e^{\beta e_l + x} - 1}.$$
2. **Energía interna** (medida sobre el fundamental $N\varepsilon_0$):
   $$U = \sum_{l=0}^{\infty} g_l e_l \langle n_l \rangle.$$
3. **Entropía**: derivando $\Omega$ respecto a $T$ con $\mu$ fijo y sustituyendo $e^{\beta e_l + x} = 1 + 1/n_l$, se obtiene:
   $$S = -\left(\frac{\partial \Omega}{\partial T}\right)_\mu = k_B \sum_{l=0}^{\infty} g_l \Big[ (1 + \langle n_l \rangle)\ln(1 + \langle n_l \rangle) - \langle n_l \rangle \ln \langle n_l \rangle \Big].$$
   En el código se evalúa como `(1 + n) * np.log1p(n) - xlogy(n, n)`, donde `scipy.special.xlogy(n, n)` evita indeterminaciones $0\ln 0$ cuando $\langle n_l\rangle \to 0$.

#### Por qué emerge la condensación y por qué falla el paso ingenuo al continuo
Cuando la temperatura baja o el volumen/confinamiento cambia de modo que la capacidad térmica máxima de los estados excitados (el límite cuando $x \to 0^+$, i.e. $\mu \to \varepsilon_0^-$),
$$N_{\mathrm{ex}}^{\max}(T) \equiv \sum_{l \ge 1} \frac{g_l}{e^{\beta e_l} - 1},$$
se vuelve menor que $N$, las partículas excedentes solo pueden alojarse en el término $l = 0$: $N_0 \approx N - N_{\mathrm{ex}}^{\max}(T) = O(N)$, lo que exige que $x = \ln(1 + 1/N_0) \simeq 1/N_0 \sim O(1/N)$. Si se reemplaza ingenuamente toda la suma $\sum_{l\ge 0}$ por una integral $\int_0^\infty \rho(e)\langle n(e)\rangle\,de$, dado que $\rho(0)=0$ en 3D, el estado fundamental recibe peso nulo y la ecuación integral aparenta no tener solución para $N > N_{\mathrm{ex}}^{\max}(T)$. Por ello, **en la teoría analítica debe separarse $N_0$ antes de tomar el continuo**, mientras que **en la simulación sobre el espectro discreto no hace falta separarlo a mano**: basta conservar el término $l=0$ en la suma discreta y la ocupación macroscópica aparece automáticamente al resolver $x$.

---

### 1.2. Espectro de la caja cúbica 3D ($L = L_0/\alpha$)

Para una partícula libre de masa $m$ en una caja cúbica de lado $L = L_0/\alpha$ y volumen $V = L^3 = L_0^3/\alpha^3$, la ecuación de Schrödinger estacionaria es $-\frac{\hbar^2}{2m}\nabla^2\psi = \varepsilon\psi$. Definimos la escala energética de referencia:
$$\varepsilon_1(\alpha) \equiv \frac{\hbar^2 \pi^2}{2 m L^2} = \alpha^2\,\varepsilon_1(1), \qquad \tau \equiv \frac{k_B T}{\varepsilon_1(\alpha)} = \frac{k_B T}{\alpha^2 \varepsilon_1(1)}.$$

El código contempla dos condiciones de frontera:
1. **Condiciones periódicas** ($\psi(\mathbf{r}+L\hat{\mathbf{e}}_i)=\psi(\mathbf{r})$, usadas por defecto y coincidentes con el modelo libre $\varepsilon_{\mathbf{k}} = \hbar^2 k^2/2m$ de la guía):
   $$\psi_{\mathbf{n}}(\mathbf{r}) = \frac{1}{\sqrt{V}}e^{i\mathbf{k}\cdot\mathbf{r}}, \qquad \mathbf{k} = \frac{2\pi}{L}(n_x, n_y, n_z), \qquad n_x, n_y, n_z \in \mathbb{Z}.$$
   Luego:
   $$\varepsilon_{\mathbf{n}} = \frac{\hbar^2(2\pi)^2}{2mL^2}(n_x^2 + n_y^2 + n_z^2) = 4\,\varepsilon_1(\alpha)\,s, \qquad s \equiv n_x^2 + n_y^2 + n_z^2 \in \{0, 1, 2, 3, 4, 5, 6, 8, \dots\}.$$
   Aquí $\varepsilon_0 = 0$, $g_0 = 1$, y el primer nivel excitado ($s=1$) está a $e_1 = 4\varepsilon_1$ con degeneración $g_1 = 6$ ($(\pm 1,0,0)$ y permutaciones). Nótese que $s=7, 15, 23, \dots$ tienen $g(s)=0$ por el teorema de los tres cuadrados de Legendre ($s \neq 4^a(8b+7)$).
2. **Paredes duras o condiciones de Dirichlet** ($\psi=0$ en las seis caras de la caja):
   $$\psi_{\mathbf{n}}(\mathbf{r}) = \sqrt{\frac{8}{V}}\sin\!\left(\frac{\pi n_x x}{L}\right)\sin\!\left(\frac{\pi n_y y}{L}\right)\sin\!\left(\frac{\pi n_z z}{L}\right), \qquad n_x, n_y, n_z \in \{1, 2, 3, \dots\}.$$
   Entonces $\varepsilon_{\mathbf{n}} = \varepsilon_1(\alpha)\,s$, con energía de punto cero $\varepsilon_0 = 3\varepsilon_1(\alpha)$ (estado $(1,1,1)$, $g_0=1$), energías relativas $e_{\mathbf{n}} = \varepsilon_1(\alpha)(s - 3)$, y primer nivel excitado $(2,1,1)$ a $e_1 = 3\varepsilon_1(\alpha)$ con degeneración $g_1 = 3$.

#### Densidad de estados $\rho_{\mathrm{caja}}(e)$
En el límite $kL \gg 1$, el volumen de una celda en el espacio $\mathbf{k}$ es $(2\pi/L)^3$ para condiciones periódicas (todos los octantes) y $(\pi/L)^3$ para Dirichlet (solo el octante $k_i > 0$, es decir, $1/8$ de la esfera). En ambos casos el conteo acumulado de estados hasta momento $k = \sqrt{2me/\hbar^2}$ resulta idéntico:
$$\mathcal{N}_{\mathrm{caja}}(e) = \frac{V}{(2\pi)^3} \cdot \frac{4\pi}{3} k^3 = \frac{1}{8}\frac{V}{\pi^3}\cdot \frac{4\pi}{3} k^3 = \frac{V}{6\pi^2}\left(\frac{2m}{\hbar^2}\right)^{3/2} e^{3/2}.$$
Derivando respecto a $e$ (y reescribiendo en función de $\varepsilon_1$ usando $\frac{2m}{\hbar^2} = \frac{\pi^2}{L^2 \varepsilon_1}$):
$$\rho_{\mathrm{caja}}(e) = \frac{d\mathcal{N}_{\mathrm{caja}}}{de} = \frac{V}{4\pi^2}\left(\frac{2m}{\hbar^2}\right)^{3/2} e^{1/2} = \frac{\pi}{4}\frac{e^{1/2}}{\varepsilon_1^{3/2}} \propto e^{\gamma - 1}, \qquad \gamma = \frac{3}{2}.$$

Para $^{87}\mathrm{Rb}$ ($m = 86.909180527\,\mathrm{u}$) con $L_0 = 10.0\,\mu\mathrm{m}$ ($\alpha = 1$), el código evalúa $\varepsilon_1(1)/k_B = 0.275438\,\mathrm{nK}$.

---

### 1.3. Espectro del potencial armónico isotrópico 3D ($\omega = \alpha\,\omega_0$)

Para $N$ bosones en el potencial armónico isotrópico $V(\mathbf{r}) = \frac{1}{2}m\omega^2(x^2+y^2+z^2)$ con $\omega = \alpha\,\omega_0$, el hamiltoniano de una partícula se separa en tres osciladores armónicos unidimensionales independientes, con autoestados $\psi_{n_x,n_y,n_z}(\mathbf{r}) = a_{\mathrm{ho}}^{-3/2}\phi_{n_x}(x/a_{\mathrm{ho}})\phi_{n_y}(y/a_{\mathrm{ho}})\phi_{n_z}(z/a_{\mathrm{ho}})$, longitud característica $a_{\mathrm{ho}}(\alpha) = \sqrt{\hbar/(m\omega(\alpha))}$ y energías:
$$\varepsilon_{n_x, n_y, n_z} = \hbar\omega\left(n_x + n_y + n_z + \frac{3}{2}\right), \qquad n_x, n_y, n_z \in \{0, 1, 2, \dots\}.$$
Tomando $\hbar\omega(\alpha) = \alpha\,\hbar\omega_0$ como unidad de energía y midiendo respecto al fundamental $\varepsilon_0 = \frac{3}{2}\hbar\omega$ (`e_0 = 1.5` en `espectro_armonico`):
$$e_n = n = n_x + n_y + n_z \in \{0, 1, 2, \dots\}, \qquad \tau \equiv \frac{k_B T}{\hbar\omega(\alpha)} = \frac{k_B T}{\alpha\,\hbar\omega_0}.$$

#### Derivación de la degeneración $g_n$ y densidad de estados $\rho_{\mathrm{arm}}(e)$
El número de ternas de enteros no negativos $(n_x, n_y, n_z)$ que suman $n$ equivale (por el argumento combinatorio de *estrellas y barras*) a colocar $2$ separadores entre $n$ objetos indistinguibles en $n + 2$ posiciones:
$$g_n = \binom{n + 2}{2} = \frac{(n+1)(n+2)}{2} = \frac{n^2}{2} + \frac{3n}{2} + 1.$$
Por la identidad del palo de hockey en coeficientes binomiales, el número acumulado de estados hasta la capa $n = e/(\hbar\omega)$ es exactamente:
$$\mathcal{N}_{\mathrm{arm}}(n) = \sum_{k=0}^{n} \binom{k+2}{2} = \binom{n+3}{3} = \frac{(n+1)(n+2)(n+3)}{6} = \frac{1}{6}\left(\frac{e}{\hbar\omega}\right)^3 + O\!\left(\left(\frac{e}{\hbar\omega}\right)^2\right).$$
Diferenciando el término líder respecto a $e$:
$$\rho_{\mathrm{arm}}(e) = \frac{e^2}{2(\hbar\omega)^3} \propto e^{\gamma - 1}, \qquad \gamma = 3.$$

Con $\nu_0 = 41.0\,\mathrm{Hz}$ ($\omega_0 = 2\pi\nu_0$) para $^{87}\mathrm{Rb}$, se tiene $\hbar\omega_0/k_B = 1.96769\,\mathrm{nK}$ y $a_{\mathrm{ho}}(1) = 1.6842\,\mu\mathrm{m}$. Esta frecuencia fue elegida intencionalmente para que, a $N=1000$ y $\alpha=1$, la temperatura crítica coincida con la de la caja ($\sim 18.5\,\mathrm{nK}$).

---

## 2. Derivación paso a paso de la teoría del límite termodinámico y tamaño finito

Como ambos sistemas poseen una densidad de estados de ley de potencia $\rho(e) = A_\gamma e^{\gamma - 1}$, con
$$A_{3/2} = \frac{\pi}{4\,\varepsilon_1^{3/2}} \quad (\text{caja}), \qquad A_3 = \frac{1}{2\,(\hbar\omega)^3} \quad (\text{armónico}),$$
es posible deducir toda la termodinámica de referencia de forma unificada en función de $\gamma \in \{3/2, 3\}$.

### 2.1. Funciones polilogarítmicas de Bose $g_s(z)$ y su evaluación numérica

Definimos para $0 \le z \le 1$ y $s > 0$:
$$g_s(z) \equiv \sum_{k=1}^{\infty} \frac{z^k}{k^s}, \qquad g_s(1) = \zeta(s) \;\; (s > 1).$$
Partiendo de la definición de la función Gamma $\Gamma(s) k^{-s} = \int_0^\infty u^{s-1} e^{-k u}\,du$, e intercambiando suma e integral:
$$\int_0^\infty \frac{u^{s-1}}{z^{-1}e^u - 1}\,du = \int_0^\infty u^{s-1} \sum_{k=1}^\infty z^k e^{-ku}\,du = \Gamma(s)\,g_s(z).$$
Nótese además la identidad diferencial fundamental:
$$z\,\frac{d g_s(z)}{dz} = \sum_{k=1}^\infty \frac{k z^k}{k^s} = g_{s-1}(z).$$

En [`g_bose(s, z)`](../bec_caja3d.py#L383-L399), cuando $z < 0.5$ la serie converge en menos de 120 términos; para $0.5 \le z < 1$ (especialmente cerca de $z \to 1^-$ cuando $s=1/2$, donde $1/(e^u-z)$ es cuasi-singular en $u=0$), la sustitución $u = v^2$ ($du = 2v\,dv$) transforma el integrando en:
$$g_s(z) = \frac{2}{\Gamma(s)} \int_0^\infty \frac{v^{2s-1} z}{e^{v^2} - z}\,dv.$$
Para $s = 1/2$, $v^{2s-1} = v^0 = 1$, eliminando la singularidad integrable $u^{-1/2}$ del origen; además, se pasa a `scipy.integrate.quad` el punto de quiebre `sqrt(1 - z)` para resolver con precisión de $10^{-11}$ la región $v^2 \sim 1 - z$.

---

### 2.2. Temperatura crítica $T_c^\infty$ y fracción condensada $N_0/N$

Separando $N_0$ y sustituyendo la suma excitada por su integral:
$$N - N_0 = \int_0^\infty A_\gamma e^{\gamma - 1} \frac{de}{z^{-1} e^{\beta e} - 1} \stackrel{u=\beta e}{=} A_\gamma (k_B T)^\gamma \Gamma(\gamma)\,g_\gamma(z).$$
El máximo número de partículas excitadas ocurre en $z = 1$ ($\mu \to \varepsilon_0^-$):
$$N_{\mathrm{ex}}^{\max}(T) = A_\gamma \Gamma(\gamma)\zeta(\gamma)(k_B T)^\gamma.$$
La temperatura crítica del límite termodinámico $T_c^\infty$ se define por $N_{\mathrm{ex}}^{\max}(T_c^\infty) = N$:
$$A_\gamma \Gamma(\gamma)\zeta(\gamma)(k_B T_c^\infty)^\gamma = N.$$
Sustituyendo explícitamente $\Gamma(3/2) = \frac{\sqrt{\pi}}{2}$ y $\Gamma(3) = 2$:
- **Caja 3D** ($\gamma = 3/2$):
  $$\frac{\pi}{4}\frac{\sqrt{\pi}}{2} \zeta(3/2) \left(\frac{k_B T_c^\infty}{\varepsilon_1}\right)^{3/2} = N \implies \tau_c^{\mathrm{caja}}(N) = \frac{4}{\pi}\left(\frac{N}{\zeta(3/2)}\right)^{2/3},$$
  que en variables dimensionales con $n = N/V$ reproduce exactamente la Ec. (4) del PDF:
  $$T_c^\infty = \frac{2\pi\hbar^2}{m k_B}\left[\frac{n}{\zeta(3/2)}\right]^{2/3}.$$
- **Potencial armónico 3D** ($\gamma = 3$):
  $$\frac{1}{2}\cdot 2\,\zeta(3)\left(\frac{k_B T_c^\infty}{\hbar\omega}\right)^3 = N \implies \tau_c^{\mathrm{arm}}(N) = \left(\frac{N}{\zeta(3)}\right)^{1/3} \iff k_B T_c^\infty = \hbar\omega\left(\frac{N}{\zeta(3)}\right)^{1/3}.$$

Introduciendo la temperatura reducida $t \equiv T/T_c^\infty$, la ecuación de número total se reescribe como:
$$\frac{N - N_0}{N} = t^\gamma \frac{g_\gamma(z)}{\zeta(\gamma)}.$$
- Para **$t \le 1$**, el sistema se encuentra saturado con $z = 1$ ($\mu = \varepsilon_0$), luego $N_{\mathrm{ex}}/N = t^\gamma$ y la fracción condensada es:
  $$\frac{N_0}{N} = 1 - t^\gamma = \begin{cases} 1 - (T/T_c^\infty)^{3/2}, & \text{caja 3D}, \\ 1 - (T/T_c^\infty)^3, & \text{armónico 3D}. \end{cases}$$
- Para **$t > 1$**, $N_0/N = 0$ en el límite termodinámico y la fugacidad $z(t) \in (0, 1)$ se determina resolviendo $g_\gamma(z) = \zeta(\gamma)\,t^{-\gamma}$ (`z_de_t`), lo que da $(\mu - \varepsilon_0)/(k_B T_c^\infty) = t \ln z < 0$.

---

### 2.3. Energía interna, entropía y por qué $C_V$ tiene una cúspide en la caja y un salto en la trampa

La energía interna sobre el fundamental es:
$$U = \int_0^\infty A_\gamma e^{\gamma} \frac{de}{z^{-1}e^{\beta e} - 1} = A_\gamma \Gamma(\gamma+1)(k_B T)^{\gamma+1} g_{\gamma+1}(z) = \gamma\,N k_B T_c^\infty\,t^{\gamma+1} \frac{g_{\gamma+1}(z)}{\zeta(\gamma)}.$$
Como $\Omega = -k_B T \int_0^\infty (-A_\gamma e^{\gamma-1}) \ln(1 - z e^{-\beta e})\,de$ integrando por partes da $\Omega = -U/\gamma$ (en la caja, $\Omega = -\frac{2}{3}U = -PV$; en la trampa, $\Omega = -\frac{1}{3}U$), la energía libre de Helmholtz es $F = \Omega + \mu N$ y la entropía $S = (U - \Omega - (\mu - \varepsilon_0)N)/T$ resulta:
$$\frac{S}{N k_B} = \begin{cases}
(\gamma+1)\dfrac{\zeta(\gamma+1)}{\zeta(\gamma)} t^\gamma, & t \le 1, \\[8pt]
(\gamma+1)\dfrac{g_{\gamma+1}(z)}{g_\gamma(z)} - \ln z, & t > 1.
\end{cases}$$
En $t = 1$:
- Caja ($\gamma=3/2$): $S(T_c)/Nk_B = \frac{5}{2}\frac{\zeta(5/2)}{\zeta(3/2)} \approx 1.2838$.
- Armónico ($\gamma=3$): $S(T_c)/Nk_B = 4\frac{\zeta(4)}{\zeta(3)} \approx 3.6016$ (casi el triple de entropía por partícula, debido al almacenamiento de energía térmica en los grados espaciales del potencial armónico).

Para calcular la **capacidad calorífica a confinamiento fijo** ($L$ o $\omega$ fijos, es decir $\alpha$ fijo), $C = \frac{1}{k_B T_c^\infty}\left(\frac{\partial U}{\partial t}\right)_{\alpha, N}$:
- **Por debajo de $T_c$ ($t < 1$, $z = 1$):**
  $$\frac{C(t)}{N k_B} = \gamma(\gamma+1)\frac{\zeta(\gamma+1)}{\zeta(\gamma)} t^\gamma \implies \frac{C(1^-)}{N k_B} = \begin{cases}
  \frac{15}{4}\frac{\zeta(5/2)}{\zeta(3/2)} \approx 1.9257, & \text{caja}, \\
  12\frac{\zeta(4)}{\zeta(3)} \approx 10.8047, & \text{armónico}.
  \end{cases}$$
- **Por encima de $T_c$ ($t > 1$):** derivamos $g_\gamma(z) = \zeta(\gamma) t^{-\gamma}$ respecto a $t$ usando $z g'_\gamma(z) = g_{\gamma-1}(z)$:
  $$\frac{g_{\gamma-1}(z)}{z}\frac{dz}{dt} = -\gamma\zeta(\gamma) t^{-\gamma-1} \implies \frac{1}{z}\frac{dz}{dt} = -\gamma\frac{g_\gamma(z)}{t\,g_{\gamma-1}(z)}.$$
  Derivando $U(t, z(t))$ y usando $\zeta(\gamma) = t^\gamma g_\gamma(z)$:
  $$\frac{C(t)}{N k_B} = \gamma(\gamma+1)\frac{g_{\gamma+1}(z)}{g_\gamma(z)} - \gamma^2\frac{g_\gamma(z)}{g_{\gamma-1}(z)}.$$

Esta ecuación contiene la explicación matemática exacta de la diferencia de orden de la transición en $C(T)$:
1. En el límite clásico ($t \to \infty \implies z \to 0$), $g_s(z) = z + O(z^2)$, por lo que $g_s/g_{s-1} \to 1$ y $C/Nk_B \to \gamma(\gamma+1) - \gamma^2 = \gamma$: $3/2$ para la caja (gas monoatómico ideal) y $3$ para el oscilador 3D (teorema de equipartición / ley de Dulong–Petit, $3/2$ cinético + $3/2$ potencial).
2. Al acercarse a la transición desde arriba ($t \to 1^+ \implies z \to 1^-$):
   - **Caja ($\gamma = 3/2$):** aparece $g_{1/2}(z)$ en el denominador. Como $\sum_{k=1}^\infty k^{-1/2}$ diverge ($\sim \sqrt{\pi/(1-z)}$), se tiene $g_{1/2}(z) \to +\infty$, de modo que el término $-\frac{9}{4}\frac{g_{3/2}(z)}{g_{1/2}(z)}$ **se anula continuamente** al llegar a $T_c$: $C(1^+) = C(1^-) \approx 1.9257\,Nk_B$. No obstante, como $\sqrt{1-z} \propto (t-1)$ por encima de $T_c$, su derivada respecto a $t$ es discontinua: $C(T)$ exhibe una **cúspide (pico tipo $\lambda$)**.
   - **Potencial armónico ($\gamma = 3$):** en el denominador aparece $g_2(z)$, que converge en $z=1$ al valor finito $g_2(1) = \zeta(2) = \pi^2/6 \approx 1.64493$. Por tanto, el segundo término permanece finito en $T_c^+$ y genera un **salto discontinuo**:
     $$\frac{C(1^+)}{N k_B} = 12\frac{\zeta(4)}{\zeta(3)} - 9\frac{\zeta(3)}{\zeta(2)} \approx 10.8047 - 6.5769 = 4.2278, \qquad \frac{\Delta C}{N k_B} = 9\frac{\zeta(3)}{\zeta(2)} \approx 6.5769.$$

---

### 2.4. Correcciones de tamaño finito (signos opuestos) y condiciones de frontera

Cuando $N$ es finito, el espectro es discreto y los términos sublíderes en la suma sobre estados desplazan la temperatura crítica efectiva $T_c(N)$ —definida en [`tau_c_finito`](../bec_caja3d.py#L202-L209) por la condición de saturación $\sum_{l\ge 1} g_l / (e^{e_l/\tau_c} - 1) = N$— respecto a $T_c^\infty$.

#### A. Caja 3D con condiciones periódicas (corrimiento positivo)
Sea $\eta \equiv 4/\tau = \beta \frac{\hbar^2(2\pi)^2}{2m L^2}$. Deseamos evaluar la diferencia entre la suma reticular y la integral continua:
$$N_{\mathrm{ex}}(\tau) - \int_{\mathbb{R}^3} \frac{d^3x}{e^{\eta x^2}-1} = \sum_{\mathbf{n}\neq 0} \left(\frac{1}{e^{\eta|\mathbf{n}|^2}-1} - \frac{1}{\eta|\mathbf{n}|^2}\right) - \int_{\mathbb{R}^3} \left(\frac{1}{e^{\eta x^2}-1} - \frac{1}{\eta x^2}\right)d^3x + \lim_{R\to\infty}\frac{1}{\eta}\left(\sum_{0<|\mathbf{n}|\le R}\frac{1}{|\mathbf{n}|^2} - 4\pi R\right).$$
La función $f(\mathbf{x}) = (e^{\eta x^2}-1)^{-1} - (\eta x^2)^{-1}$ es suave ($C^\infty$) incluso en $\mathbf{x}=\mathbf{0}$ con $f(\mathbf{0}) = -1/2$. Por la fórmula de sumación de Poisson en $\mathbb{R}^3$, $\sum_{\mathbf{n}\in\mathbb{Z}^3} f(\mathbf{n}) - \int f(\mathbf{x})d^3x = O(e^{-c/\eta})$, y al restar $\mathbf{n}=0$ queda $-f(\mathbf{0}) = +1/2$. El último corchete define la continuación analítica de la suma de Epstein de la red cúbica simple: $Z_3(1) = -8.91363$ (Ziff, Uhlenbeck y Kac 1977). Por tanto:
$$N_{\mathrm{ex}}(\tau) \simeq \left(\frac{\pi\tau}{4}\right)^{3/2}\zeta(3/2) + \frac{Z_3(1)}{4}\tau + \frac{1}{2}.$$
Como $Z_3(1) < 0$, el término lineal reduce $N_{\mathrm{ex}}(\tau)$ y hace que la saturación $N_{\mathrm{ex}}(\tau_c)=N$ se alcance a una temperatura **mayor** que $T_c^\infty$. Haciendo $\tau_c/\tau_c^\infty = 1 + \delta$ y expandiendo $(1+\delta)^{3/2} \simeq 1 + \frac{3}{2}\delta$:
$$1 \simeq 1 + \frac{3}{2}\delta - \frac{|Z_3(1)|}{4}\frac{\tau_c^\infty}{N} \implies \frac{T_c(N)}{T_c^\infty} - 1 \simeq +\frac{2|Z_3(1)|}{3\pi\,\zeta(3/2)^{2/3}} N^{-1/3} \approx +0.9972\,N^{-1/3}.$$
Análogamente, por debajo de $T_c$, la fracción condensada con corrección líder $O(N^{-1/3})$ es:
$$\frac{N_0}{N} \simeq 1 - t^{3/2} + \frac{|Z_3(1)|}{4}\frac{\tau}{N}$$
(graficada en punteado en `fig04(b)` de `bec_caja3d.py`).

#### B. Caja 3D con paredes duras (Dirichlet)
Al sumar solo sobre $n_x, n_y, n_z \ge 1$ con energía $\varepsilon_{\mathbf{n}} = \varepsilon_1 (n_x^2+n_y^2+n_z^2)$ y $\eta_{\mathrm{D}} = 1/\tau$, por inclusión–exclusión la suma sobre el octante positivo se expresa en términos de sumas sobre todo $\mathbb{Z}^d$:
$$\sum_{n_x, n_y, n_z \ge 1} \varphi(|\mathbf{n}|^2) = \frac{1}{8}\left[ \sum_{\mathbf{n}\in\mathbb{Z}^3}\varphi(|\mathbf{n}|^2) - 3\sum_{\mathbf{n}\in\mathbb{Z}^2}\varphi(|\mathbf{n}|^2) + 3\sum_{n\in\mathbb{Z}}\varphi(n^2) - \varphi(0) \right].$$
Mientras el término 3D da el volumen estándar $\left(\frac{\pi\tau}{4}\right)^{3/2}\zeta(3/2)$, la resta de los tres planos de frontera ($n_i = 0$) introduce un término superficial negativo en $2D$ que diverge logarítmicamente como $\sim -\frac{3\pi}{8}\tau\ln\tau$ en $N_{\mathrm{ex}}$ (y la resta de la energía de punto cero $+3\varepsilon_1$ también suprime excitados). En consecuencia, para $N$ finito, la caja con paredes duras tiene $N_{\mathrm{ex}}$ menor y un desplazamiento positivo aún mayor:
$$\frac{T_c^{\mathrm{Dir}}(N)}{T_c^\infty} - 1 \propto +N^{-1/3}\ln N > 0,$$
lo cual explica por qué en `fig04(a)` (`bec_caja3d.py`) los puntos de Dirichlet muestran una ligera curvatura ascendente al graficarse frente a $N^{-1/3}$ y por qué en `fig05(b)` la transición de Dirichlet ocurre más a la derecha para $N=1000$ mientras ambas condiciones de frontera colapsan a la misma curva al crecer $N$ hasta $10^5$.

#### C. Potencial armónico 3D (corrimiento negativo de Grossmann–Holthaus)
En la trampa armónica, con $g_n = \frac{1}{2}n^2 + \frac{3}{2}n + 1$:
$$N_{\mathrm{ex}}(\tau) = \sum_{n=1}^\infty \frac{\frac{1}{2}n^2 + \frac{3}{2}n + 1}{e^{n/\tau}-1}.$$
Aplicando la fórmula de Euler–Maclaurin $\sum_{n=1}^\infty f(n) = \int_0^\infty f(x)\,dx - \frac{1}{2}f(0) - \frac{1}{12}f'(0) + \dots$:
- Para $f_2(x) = \frac{x^2}{2(e^{x/\tau}-1)}$: $f_2(0)=0$, integral $= \frac{1}{2}\Gamma(3)\zeta(3)\tau^3 = \zeta(3)\tau^3$.
- Para $f_1(x) = \frac{3x}{2(e^{x/\tau}-1)}$: $f_1(0)=\frac{3}{2}\tau$, integral $= \frac{3}{2}\Gamma(2)\zeta(2)\tau^2 = \frac{3}{2}\zeta(2)\tau^2$.
Por tanto:
$$N_{\mathrm{ex}}(\tau) = \zeta(3)\tau^3 + \frac{3}{2}\zeta(2)\tau^2 + O(\tau\ln\tau).$$
El término $+\frac{3}{2}\zeta(2)\tau^2 > 0$ aumenta la capacidad térmica de los estados excitados respecto al continuo, por lo que el sistema necesita enfriarse **por debajo** de $T_c^\infty$ para saturarse:
$$1 \simeq (1+\delta)^3 + \frac{3\zeta(2)}{2\zeta(3)\tau_c^\infty}(1+\delta)^2 \implies \frac{T_c(N)}{T_c^\infty} - 1 \simeq -\frac{\zeta(2)}{2\,\zeta(3)^{2/3}} N^{-1/3} \approx -0.7275\,N^{-1/3},$$
y para $t < 1$:
$$\frac{N_0}{N} \simeq 1 - t^3 - \frac{3\zeta(2)}{2\,\zeta(3)^{2/3}} N^{-1/3} t^2.$$

**Consecuencia en $T = T_c^\infty$ (`comp05(b)`):** este signo opuesto produce leyes de escala distintas exactamente sobre $T_c^\infty$:
- En la caja periódica, como $T_c^\infty < T_c(N)$, ya existe un condensado finito de orden $N^{2/3}$, de modo que $\left.\frac{N_0}{N}\right|_{T_c^\infty} \propto N^{-1/3}$ (pendiente observada: `-0.331`).
- En la trampa armónica, como $T_c^\infty > T_c(N)$, el sistema está aún en fase normal en $T_c^\infty$ con $x \sim N^{-1/3}$, de modo que $N_0 \approx 1/x \sim N^{1/3}$ y $\left.\frac{N_0}{N}\right|_{T_c^\infty} \propto N^{-2/3}$ (pendiente observada: `-0.661`).

---

## 3. Parámetro de control $\alpha$, compresión adiabática, espacio de fases e isotermas

### 3.1. Escalamiento uniforme con $\alpha$ y leyes críticas $\alpha_c(T, N)$

Al variar $\alpha$ ($L = L_0/\alpha$ en la caja, $\omega = \alpha\omega_0$ en el oscilador), todas las energías de excitación $e_l(\alpha)$ escalan con un único factor global $\Delta(\alpha)$:
$$\Delta_{\mathrm{caja}}(\alpha) = \varepsilon_1(1)\,\alpha^2, \qquad \Delta_{\mathrm{arm}}(\alpha) = \hbar\omega_0\,\alpha.$$
Como las probabilidades estadísticas en equilibrio dependen exclusivamente de $\beta e_l(\alpha) = e_l^{(0)} / \tau$, toda la termodinámica adimensional ($N_0/N$, $S/Nk_B$, $C/Nk_B$, $(\mu-\varepsilon_0)/\Delta(\alpha)$) es función de la única variable combinada $\tau$:
$$\tau_{\mathrm{caja}}(T,\alpha) = \frac{k_B T}{\alpha^2\,\varepsilon_1(1)}, \qquad \tau_{\mathrm{arm}}(T,\alpha) = \frac{k_B T}{\alpha\,\hbar\omega_0}.$$
En el código (`fig06` de ambos scripts y `comp04`), esto permite precalcular una sola tabla en $\tau$ sobre el espectro discreto e interpolar exactamente sobre todo el plano $(\alpha, T)$.

De $\tau(T, \alpha_c) = \tau_c(N)$ se siguen las leyes de escala críticas al comprimir isotérmicamente:
$$\alpha_c^{\mathrm{caja}}(T, N) = \sqrt{\frac{k_B T}{\varepsilon_1(1)\,\tau_c^{\mathrm{caja}}(N)}} \propto T^{1/2}\,N^{-1/3}, \qquad \alpha_c^{\mathrm{arm}}(T, N) = \frac{k_B T}{\hbar\omega_0\,\tau_c^{\mathrm{arm}}(N)} \propto T^{1}\,N^{-1/3}.$$
En ambos sistemas $\alpha_c \propto N^{-1/3}$, pero frente a la temperatura la caja escala como $T^{1/2}$ (por la dispersión cuadrática $E \propto L^{-2}$) y la trampa armónica linealmente como $T^1$ (por $E \propto \omega$).

### 3.2. ¿Condensa el gas por compresión adiabática?

Consideremos una compresión cuasiestática y reversible ($\alpha$ aumenta a entropía constante $S(\alpha, T) = \mathrm{cte}$). Dado que $S/N k_B$ es función monótona únicamente de $\tau$:
$$S(\tau) = \mathrm{cte} \iff \tau = \mathrm{cte} \iff \begin{cases} T \propto \alpha^2 & (\text{caja}), \\ T \propto \alpha & (\text{trampa armónica}). \end{cases}$$
Así, en el diagrama de fases $(\alpha, T)$ (`fig06(c)`), **las isentrópicas son estrictamente paralelas a la línea de transición $T_c(\alpha)$**: al comprimir adiabáticamente, el trabajo realizado calienta el gas exactamente en la misma proporción en que aumenta $T_c(\alpha)$, por lo que $T/T_c(\alpha)$ y $\langle N_0\rangle/N$ permanecen invariantes. **Una compresión adiabática parametrizada solo por $\alpha$ nunca puede cruzar la transición de condensación.**

**Contrapunto creativo (cambio adiabático de geometría en `comp04(c)`):** si en lugar de escalar $\alpha$ en un mismo potencial se deforma adiabáticamente la *forma* del confinamiento (de una caja a una trampa armónica, conservando $S/Nk_B$), dado que $S_{\mathrm{caja}}(T_c)/Nk_B \approx 1.284 < S_{\mathrm{arm}}(T_c)/Nk_B \approx 3.602$, un gas inicialmente en fase normal en la caja con $S/Nk_B = 1.5$ ($N_0/N = 0$) se convierte al deformarse reversiblemente en la trampa armónica en un condensado con $N_0/N = 1 - 1.5/3.6016 \approx 58\%$ (mecanismo de Pinkse *et al.*, PRL 78, 990).

### 3.3. Criterio unificador: densidad en el espacio de fases $\mathcal{D}$ y aproximación de densidad local (LDA)

En cualquier trampa suave ($\hbar\omega \ll k_B T$), la aproximación de densidad local (LDA) trata el gas localmente como un gas homogéneo con potencial químico efectivo $\mu_{\mathrm{loc}}(\mathbf{r}) = (\mu - \varepsilon_0) - V(\mathbf{r})$ y fugacidad local $z_{\mathrm{loc}}(\mathbf{r}) = z\,e^{-\beta V(\mathbf{r})}$, donde $z = e^{-x} = e^{\beta(\mu-\varepsilon_0)}$ y $\beta V(\mathbf{r}) = \frac{r^2}{2 a_{\mathrm{ho}}^2 \tau}$ en el potencial armónico. Integrando sobre momentos $\frac{d^3p}{(2\pi\hbar)^3}$:
$$n_{\mathrm{térm, LDA}}(\mathbf{r}) = \int \frac{d^3p}{(2\pi\hbar)^3}\frac{1}{z_{\mathrm{loc}}^{-1}(\mathbf{r}) e^{\beta p^2/(2m)} - 1} = \frac{1}{\lambda_T^3}\,g_{3/2}\!\big(z\,e^{-\beta V(\mathbf{r})}\big), \qquad \lambda_T \equiv \sqrt{\frac{2\pi\hbar^2}{m k_B T}}.$$
Evaluando en el centro de simetría $\mathbf{r} = \mathbf{0}$ ($V(\mathbf{0}) = 0$) se define la densidad térmica en el espacio de fases común a ambos modelos:
$$\mathcal{D} \equiv n_{\mathrm{térm}}(\mathbf{0})\,\lambda_T^3.$$
- **Caja uniforme:** usando $\lambda_T^2 = \frac{2\pi\hbar^2}{m k_B T} = \frac{4 L^2}{\pi\tau}$ se tiene $\lambda_T^3/V = (4/\pi\tau)^{3/2}$, luego $\mathcal{D} = (N - N_0)(4/\pi\tau)^{3/2}$.
- **Potencial armónico:** $\lambda_T^2 = \frac{2\pi}{\tau} a_{\mathrm{ho}}^2 \implies (\lambda_T/a_{\mathrm{ho}})^3 = (2\pi/\tau)^{3/2}$. En LDA, $\mathcal{D}_{\mathrm{LDA}} = g_{3/2}(z)$, que satura en $\zeta(3/2) \approx 2.61238$ para $T \le T_c$.

**Hallazgo cuántico en el origen de la trampa armónica:** al evaluar $n_{\mathrm{térm}}(\mathbf{0})\lambda_T^3$ directamente sobre las autofunciones cuánticas discretas del oscilador (`densidad_espacio_fases_centro`), observamos en `fig05(b)` y `comp03(a)` que $\mathcal{D}_{\mathrm{cuántico}}$ converge hacia $\zeta(3/2)$ mucho más lentamente que $\mathcal{D}_{\mathrm{LDA}}$ (como $N^{-1/6}$). La razón física es que todas las capas impares $n = 1, 3, 5, \dots$ poseen un **nodo** en $\mathbf{r} = \mathbf{0}$ ($S_{2m+1}(0) = 0$), por lo que la primera capa térmica que contribuye en el origen es $n = 2$ ($e_2 = 2\hbar\omega$), amputando la parte infrarroja $u \in [0, 2/\tau]$ de la integral $\frac{2}{\sqrt{\pi}}\int_0^\infty \frac{\sqrt{u}}{e^u-1}du = \zeta(3/2)$ por una cantidad de orden $\sim \int_0^{2/\tau} u^{-1/2}\,du \sim \tau^{-1/2} \propto N^{-1/6}$.

### 3.4. Isotermas mecánicas ($P$-$v$ en la caja y $\mathcal{P}$-$v_{\mathrm{arm}}$ en la trampa)

1. **Caja 3D (`fig07_isotermas_PV.png`):** Como cada energía propia escala como $\varepsilon_{\mathbf{k}} \propto L^{-2} = V^{-2/3}$, la presión termodinámica es $P = -\left(\frac{\partial \Omega}{\partial V}\right)_{T,\mu} = \frac{2}{3}\frac{U}{V}$. Multiplicando por $\lambda_T^3 / (k_B T)$:
   $$\frac{P\lambda_T^3}{k_B T} = \frac{2}{3}\frac{U/\varepsilon_1}{\tau}\left(\frac{4}{\pi\tau}\right)^{3/2} \xrightarrow{N\to\infty} g_{5/2}(z), \qquad \frac{v}{\lambda_T^3} = \frac{V/N}{\lambda_T^3} = \frac{1}{N}\left(\frac{\pi\tau}{4}\right)^{3/2} \xrightarrow{N\to\infty} \begin{cases} 1/g_{3/2}(z), & z < 1, \\ < \zeta(3/2)^{-1}, & z = 1. \end{cases}$$
   Al comprimir isotérmicamente (aumentar $\alpha \implies$ disminuir $v = L_0^3/(N\alpha^3)$) por debajo de $v_c = \lambda_T^3/\zeta(3/2)$, la presión satura en $P_c \lambda_T^3 / (k_B T) = \zeta(5/2) \approx 1.34149$, comportándose como una transición con coexistencia entre fase condensada (presión nula) y fase térmica saturada.

2. **Potencial armónico 3D (`fig07_isotermas_PV_armonico.png`):** Aunque no existe volumen geométrico $V$, el teorema del virial ($\langle T_{\mathrm{kin}}\rangle = \langle V_{\mathrm{pot}}\rangle = E_{\mathrm{tot}}/2$) y el formalismo de Sandoval-Figueroa y Romero-Rochín (Phys. Rev. E 78, 061129) definen el **volumen armónico efectivo** $\mathcal{V} \equiv \omega^{-3} \propto \alpha^{-3}$ y su **presión armónica conjugada**:
   $$\mathcal{P} \equiv -\left(\frac{\partial F}{\partial \mathcal{V}}\right)_{T, N} = \frac{\omega^4}{3}\left(\frac{\partial F}{\partial \omega}\right)_{T,N} = \frac{\omega^3 E_{\mathrm{tot}}}{3} = \frac{E_{\mathrm{tot}}}{3\mathcal{V}}.$$
   En el límite clásico ($E_{\mathrm{tot}} \to 3 N k_B T$) se recupera exactamente la ecuación del gas ideal $\mathcal{P}\mathcal{V} = N k_B T$. Definiendo $\Lambda_T \equiv \hbar/(k_B T)$ (de modo que $\mathcal{V}/\Lambda_T^3 = \tau^3$ y $v_{\mathrm{arm}}/\Lambda_T^3 = \tau^3/N$) y separando la contribución térmica $\mathcal{P}_{\mathrm{térm}} = \omega^3 U/3$ (ya que la energía de punto cero $\frac{1}{2}N\hbar\omega^4$ es $O(N^{-1/3})$ relativa a $U$ en la región de volumen finito):
   $$\frac{\mathcal{P}_{\mathrm{térm}}\Lambda_T^3}{k_B T} = \frac{U/\hbar\omega}{3\tau^4} \xrightarrow{N\to\infty} g_4(z), \qquad \frac{v_{\mathrm{arm}}}{\Lambda_T^3} = \frac{\tau^3}{N} \xrightarrow{N\to\infty} \frac{1}{g_3(z)} \;\; (v > v_c),$$
   con meseta de saturación $\zeta(4) = \pi^4/90 \approx 1.08232$ para $v_{\mathrm{arm}} < \Lambda_T^3/\zeta(3)$.

---

## 4. Arquitectura del código y derivación de cada método numérico

La estructura modular del proyecto refleja la idea física central: el motor estadístico vive en [`bec_caja3d.py`](../bec_caja3d.py) y es importado directamente por [`bec_armonico3d.py`](../bec_armonico3d.py) y [`comparativa_caja_armonico.py`](../comparativa_caja_armonico.py), cambiando únicamente las funciones generadoras del espectro `{e, g}`.

### 4.1. Generación de los espectros discretos
- **Caja 3D ([`espectro_caja`](../bec_caja3d.py#L136-L160)):** La degeneración $g(s)$ de $s = n_x^2 + n_y^2 + n_z^2$ es la convolución triple del vector indicador 1D $a(m) = \#\{n : n^2 = m\}$:
  $$g(s) = \sum_{s_1+s_2+s_3=s} a(s_1)a(s_2)a(s_3) = (a * a * a)[s].$$
  El código evalúa `(a * a * a)` mediante `scipy.signal.fftconvolve` y redondea al entero más cercano (`np.rint`), lo que permite construir hasta $33\,148$ niveles distintos ($N=10^5$, $e_{\max} \approx 55\,\tau_{\max}$) en fracciones de segundo en lugar de emplear triples bucles $O(s_{\max}^{3/2})$.
- **Potencial armónico 3D ([`espectro_armonico`](../bec_armonico3d.py#L164-L170)):** Genera el arreglo lineal $e_n = n$ y $g_n = (n+1)(n+2)/2$ hasta $\lceil e_{\max}\rceil$.

### 4.2. Método A: Gran canónico exacto (`resolver_x_gc`, `gc_barrido`, `tau_c_finito`)
- En [`resolver_x_gc`](../bec_caja3d.py#L166-L175), se parametriza $x = e^y$ y se resuelve $f(y) = \sum_{e_l \le 50\tau} \frac{g_l}{\mathrm{expm1}(e_l/\tau + e^y)} - N = 0$ con `scipy.optimize.brentq` en $y \in [-90, 40]$ (cubre desde $x \approx 10^{-39}$ hasta $10^{17}$). La función `np.expm1(u) = e^u - 1` evita la cancelación catastrófica cuando $u \ll 1$ en la fase condensada.
- Como verificación explícita de truncamiento y conservación, en `bec_armonico3d.py` se imprime el error máximo relativo de conservación $|\sum g_n\langle n_n\rangle - N|/N = 6.68\times 10^{-15}$ y la ocupación del último nivel retenido ($\sim 10^{-45}$).
- [`tau_c_finito`](../bec_caja3d.py#L202-L209) resuelve $\sum_{e_l>0} g_l / \mathrm{expm1}(e_l/\tau) - N = 0$ (criterio de saturación de estados excitados con $\mu = \varepsilon_0$).

### 4.3. Método B: Canónico exacto por recursión (`_log_Z1`, `_log_Z_rec`, `canonico_exacto`)

En el ensamble canónico, $N$ es estrictamente fijo: $Z_N(\beta) = \sum_{\sum n_l = N} \prod_l \binom{n_l+g_l-1}{n_l} e^{-\beta n_l e_l}$.

#### Derivación de la fórmula de recursión de Landsberg / Borrmann
Partimos de la relación entre la gran función de partición $\mathcal{Z}(z, \beta) = \sum_{n=0}^\infty Z_n(\beta) z^n$ (con $Z_0 = 1$) y el logaritmo de $\mathcal{Z}$ expandido en serie de Mercator:
$$\ln \mathcal{Z}(z, \beta) = -\sum_{l} g_l \ln(1 - z e^{-\beta e_l}) = \sum_{l} g_l \sum_{k=1}^{\infty} \frac{z^k}{k} e^{-k\beta e_l} = \sum_{k=1}^{\infty} \frac{z^k}{k} Z_1(k\beta),$$
donde $Z_1(k\beta) = \sum_l g_l e^{-k\beta e_l}$ es la función de partición de **una** partícula evaluada a temperatura inversa $k\beta$. Derivando $\mathcal{Z}$ respecto a $z$:
$$\frac{\partial \mathcal{Z}}{\partial z} = \mathcal{Z} \frac{\partial \ln \mathcal{Z}}{\partial z} \implies \sum_{N=1}^\infty N Z_N(\beta) z^{N-1} = \left(\sum_{m=0}^\infty Z_m(\beta) z^m\right)\left(\sum_{k=1}^\infty Z_1(k\beta) z^{k-1}\right).$$
Igualando los coeficientes de $z^{N-1}$ en ambos miembros se obtiene la relación exacta:
$$Z_N(\beta) = \frac{1}{N} \sum_{k=1}^{N} Z_1(k\beta)\,Z_{N-k}(\beta).$$

#### Estabilidad en espacio logarítmico y extracción exacta de $P(N_0)$
Como todos los sumandos son positivos, [`_log_Z_rec`](../bec_caja3d.py#L240-L248) guarda $\ln Z_n$ usando el truco *log-sum-exp* ($m = \max_k t_k$, $\ln\sum e^{t_k} = m + \ln\sum e^{t_k - m}$), eliminando todo riesgo de *overflow* o *underflow* hasta $N = 6400$.

Para extraer la distribución de ocupación del estado fundamental (con $e_0 = 0$): cualquier configuración canónica de $N$ bosones que tenga **al menos $k$ partículas** en el fundamental ($N_0 \ge k$) está en correspondencia biyectiva con una configuración cualquiera de $N - k$ bosones sobre los mismos niveles (basta añadir o quitar $k$ partículas de energía nula en el estado fundamental). Por tanto, el peso total de las configuraciones con $N_0 \ge k$ es exactamente $Z_{N-k}(\beta)$, y:
$$P(N_0 \ge k) = \frac{Z_{N-k}(\beta)}{Z_N(\beta)} = \exp(\ln Z_{N-k} - \ln Z_N) \qquad (0 \le k \le N).$$
De aquí [`canonico_exacto`](../bec_caja3d.py#L251-L261) obtiene:
- Distribución puntual: $P(N_0 = k) = P(N_0 \ge k) - P(N_0 \ge k+1)$.
- Primer momento (identidad de suma de colas): $\langle N_0 \rangle = \sum_{k=1}^N P(N_0 \ge k)$.
- Segundo momento (usando $k^2 = \sum_{j=1}^k (2j-1)$): $\langle N_0^2 \rangle = \sum_{k=1}^N (2k - 1)\,P(N_0 \ge k)$.

Y [`canonico_barrido`](../bec_caja3d.py#L264-L279) evalúa energía y capacidad calorífica usando $U = -\partial_\beta \ln Z_N = \tau^2 \partial_\tau \ln Z_N$ y $C_V/k_B = \partial_\tau U = 2\tau\,\partial_\tau \ln Z_N + \tau^2\,\partial_\tau^2 \ln Z_N$ mediante diferencias finitas centradas en $\tau(1\pm h)$ ($h = 2\times 10^{-3}$).

### 4.4. Método C: Monte Carlo canónico bosónico (`mc_canonico`, `media_error`, `cv_mc`)

El algoritmo simula directamente $N$ partículas etiquetadas por el índice de su nivel ocupado `part[r, p]` $= l_p$, manteniendo el histograma de ocupaciones `occ[r, l]` $= n_l$ en $R$ cadenas independientes en paralelo (vectorizadas sobre temperaturas o réplicas).

#### Derivación del criterio de aceptación de Metropolis–Hastings
Para **bosones indistinguibles**, todas las configuraciones con el mismo vector $\mathbf{n} = (n_0, n_1, \dots)$ tienen exactamente $\prod_l \binom{n_l + g_l - 1}{n_l}$ microestados simétricos, por lo que su peso estadístico canónico es:
$$W_{\mathrm{Bose}}(\mathbf{n}) = \prod_{l} \binom{n_l + g_l - 1}{n_l} e^{-\beta n_l e_l}.$$
En cada paso elemental del barrido ($1$ barrido $= N$ intentos):
1. Se elige uniformemente una partícula $p \in \{0,\dots,N-1\}$; su nivel actual $i$ aparece con probabilidad $n_i/N$.
2. Se propone un nivel destino $j \in \{0,\dots,L_r-1\}$ muestreado con probabilidad fija $q(j) > 0$.
La probabilidad de propuesta directa es $Q(\mathbf{n} \to \mathbf{n}') = \frac{n_i}{N} q(j)$, y la del movimiento inverso desde $\mathbf{n}' = \mathbf{n} - \mathbf{e}_i + \mathbf{e}_j$ es $Q(\mathbf{n}' \to \mathbf{n}) = \frac{n_j + 1}{N} q(i)$. Calculando el cociente de pesos para $i \neq j$:
$$\frac{W_{\mathrm{Bose}}(\mathbf{n}')}{W_{\mathrm{Bose}}(\mathbf{n})} = \frac{\binom{n_i + g_i - 2}{n_i - 1}}{\binom{n_i + g_i - 1}{n_i}} \cdot \frac{\binom{n_j + g_j}{n_j + 1}}{\binom{n_j + g_j - 1}{n_j}} e^{-\beta(e_j - e_i)} = \frac{n_i}{n_i + g_i - 1}\cdot\frac{n_j + g_j}{n_j + 1} e^{-\beta(e_j - e_i)}.$$
Al multiplicar por el cociente de propuestas $Q(\mathbf{n}' \to \mathbf{n})/Q(\mathbf{n} \to \mathbf{n}') = \frac{(n_j+1)q(i)}{n_i\,q(j)}$, los factores $n_i$ y $(n_j+1)$ **se cancelan exactamente**, obteniéndose la regla de Metropolis–Hastings implementada en [`mc_canonico`](../bec_caja3d.py#L285-L364):
$$A_{\mathrm{Bose}}(i \to j) = \min\!\left[1,\; e^{-\beta(e_j - e_i)} \frac{n_j + g_j}{n_i + g_i - 1}\,\frac{q(i)}{q(j)}\right].$$
El factor $(n_j + g_j)$ es la **estimulación bosónica**: un nivel ya ocupado atrae partículas proporcionalmente a su ocupación.

Para **partículas distinguibles (Maxwell–Boltzmann)**, la multiplicidad es $W_{\mathrm{MB}}(\mathbf{n}) = \frac{N!}{\prod_l n_l!}\prod_l g_l^{n_l} e^{-\beta n_l e_l}$, cuyo cociente es $\frac{n_i}{n_j+1}\frac{g_j}{g_i}e^{-\beta(e_j-e_i)}$, dando:
$$A_{\mathrm{MB}}(i \to j) = \min\!\left[1,\; e^{-\beta(e_j - e_i)} \frac{g_j}{g_i}\,\frac{q(i)}{q(j)}\right].$$
En este caso desaparece la estimulación bosónica y la simulación confirma en `fig02(a)` que las partículas distinguibles no presentan transición de fase en $T_c$ (solo pueblan $n_0$ cuando $k_B T$ cae por debajo de la brecha discreta $\Delta\varepsilon_1$, i.e. $T \to 0$).

#### Esquemas de propuesta $q(j)$, errores y capacidad calorífica
- **`propuesta="termica"`** (simulaciones en equilibrio): $q(0) = 0.25$ y $q(j > 0) = 0.75\,\frac{g_j e^{-\beta e_j}}{\sum_{l=1}^{L_r-1} g_l e^{-\beta e_l}}$. Esta distribución de importancia cancela los factores de Boltzmann y degeneraciones entre estados excitados (haciendo el muestreo de partículas MB libre de rechazos entre niveles excitados y elevando la tasa de aceptación de bosones del $\sim 9\%$ uniforme a **42 %** en la caja y **50 %** en la trampa armónica), lo que permite extraer con alta precisión $P(N_0)$ y $C_V/k_B = \mathrm{Var}(E)/\tau^2$ ([`cv_mc`](../bec_caja3d.py#L373-L377), teorema de fluctuación–disipación). Las barras de error se estiman dividiendo las mediciones en 20 bloques consecutivos (`media_error`) para absorber autocorrelaciones temporales.
- **`propuesta="uniforme"`** ($q(j) = 1/L_r$, usada en `fig08` para rampas dinámicas de $\alpha(t)$): la tasa de aceptación finita permite estudiar el retraso respecto al equilibrio y la histéresis entre compresión y expansión lenta (`2000` barridos/tramo) frente a rápida (`60` barridos/tramo).

### 4.5. Reconstrucción espacial exacta en la trampa armónica (`bases_ho_1d`, `densidad_radial_ho`)

Las autofunciones normalizadas 1D del oscilador armónico $\phi_k(u) = (\pi^{1/2} 2^k k!)^{-1/2} H_k(u) e^{-u^2/2}$ ($u = x/a_{\mathrm{ho}}$) no deben evaluarse mediante factoriales $2^k k!$ porque desbordan la aritmética IEEE-754 para $k \gtrsim 170$. Por ello [`bases_ho_1d`](../bec_armonico3d.py#L176-L187) usa la recurrencia estable de tres términos de los polinomios de Hermite ortonormales:
$$\phi_0(u) = \pi^{-1/4} e^{-u^2/2}, \qquad \phi_1(u) = \sqrt{2}\,u\,\phi_0(u), \qquad \phi_k(u) = \sqrt{\frac{2}{k}}\,u\,\phi_{k-1}(u) - \sqrt{\frac{k-1}{k}}\,\phi_{k-2}(u),$$
cuya precisión numérica en $k = 200$ se verificó en $2.22\times 10^{-16}$.

Como el hamiltoniano del oscilador isotrópico es invariante bajo $SO(3)$, el proyector sobre la capa $n = n_x+n_y+n_z$ es estrictamente esféricamente simétrico:
$$S_n(r) \equiv a_{\mathrm{ho}}^3 \sum_{n_x+n_y+n_z=n} |\psi_{n_x,n_y,n_z}(\mathbf{r})|^2 = S_n(r, 0, 0) = \sum_{k=0}^{n} |\phi_k(r/a_{\mathrm{ho}})|^2 \sum_{n_y+n_z = n-k} |\phi_{n_y}(0)|^2 |\phi_{n_z}(0)|^2.$$
Para $m$ impar, $\phi_m(0) = 0$; para $m = 2p$ par, $|\phi_{2p}(0)|^2 = \frac{1}{\sqrt{\pi}}\binom{2p}{p}4^{-p}$. Usando la serie generatriz binomial $\sum_{p=0}^\infty \binom{2p}{p} 4^{-p} t^p = (1-t)^{-1/2}$, su autoconvolución tiene función generatriz $(1-t)^{-1/2}(1-t)^{-1/2} = (1-t)^{-1} = \sum_{m=0}^\infty t^m$, lo que demuestra la identidad exacta para todo $m \ge 0$:
$$\sum_{p+q = m} \binom{2p}{p}4^{-p} \binom{2q}{q}4^{-q} = 1 \implies \sum_{n_y+n_z = 2m} |\phi_{n_y}(0)|^2 |\phi_{n_z}(0)|^2 = \frac{1}{\pi}.$$
Por consiguiente, la densidad de capa se simplifica sin triples bucles a:
$$S_n(u) = \frac{1}{\pi} \sum_{\substack{0 \le k \le n \\ k \equiv n \pmod 2}} |\phi_k(u)|^2.$$
Reordenando la suma doble sobre $n$ y $k$ en [`densidad_radial_ho`](../bec_armonico3d.py#L190-L216):
$$n_{\mathrm{térm}}(u)\,a_{\mathrm{ho}}^3 = \sum_{n=1}^{n_{\max}} \langle n_n \rangle S_n(u) = \frac{1}{\pi} \sum_{k=0}^{n_{\max}} |\phi_k(u)|^2 \left(\sum_{\substack{n \ge \max(1, k) \\ n \equiv k \pmod 2}}^{n_{\max}} \langle n_n \rangle\right),$$
evaluado mediante dos sumas acumuladas inversas por paridad (`peso[0::2]` y `peso[1::2]`) y un único producto matricial `(peso @ phi**2)/pi`. En $u = 0$ (`densidad_espacio_fases_centro`), solo sobreviven $k = 2p$ con $|\phi_{2p}(0)|^2 = \frac{2p-1}{2p}|\phi_{2p-2}(0)|^2$.

---

## 5. Pregunta propia: derivación completa de las fluctuaciones del condensado

**Pregunta formulada:** *¿Cómo dependen de la geometría del confinamiento las fluctuaciones del número de partículas en el condensado, $\langle \delta N_0^2\rangle = \langle N_0^2\rangle - \langle N_0\rangle^2$, por debajo de $T_c$?*

### 5.1. Catástrofe gran canónica vs. aproximación canónica del demonio de Maxwell

1. **En el ensamble gran canónico**, el modo fundamental es un oscilador bosónico independiente con distribución geométrica $P_{\mathrm{GC}}(N_0) = (1 - e^{-x})e^{-x N_0}$, cuya media es $\langle N_0\rangle = (e^x - 1)^{-1}$ y su varianza exacta:
   $$\langle \delta N_0^2\rangle_{\mathrm{GC}} = \langle N_0\rangle(\langle N_0\rangle + 1) \sim N_0^2 \propto N^2 \qquad (T < T_c).$$
   Las fluctuaciones relativas $\Delta N_0/\langle N_0\rangle \to 1$ no desaparecen ni siquiera en el límite termodinámico ("catástrofe gran canónica"), porque el gran canónico intercambia partículas libremente con un reservorio.

2. **En el ensamble canónico real** ($N = N_0 + N_{\mathrm{ex}}$ fijo), el condensado no intercambia partículas con el exterior sino únicamente con la nube térmica excitada: $\delta N_0 = -\delta N_{\mathrm{ex}} = -\sum_{l \ge 1} \delta n_l$. Para $T$ suficientemente por debajo de $T_c$ ($\langle N_0\rangle \gg 1$), el condensado actúa como reservorio efectivo a $\mu \approx \varepsilon_0$ para los modos excitados (aproximación conocida como *demonio de Maxwell* de Politzer 1996 / Navez *et al.* 1997 / Grossmann & Holthaus 1997), de modo que estos fluctúan casi independientemente con varianza bosónica $\langle\delta n_{\alpha}^2\rangle = \bar{n}_\alpha(\bar{n}_\alpha + 1)$:
   $$\langle \delta N_0^2\rangle_{\mathrm{can}} \approx \sum_{l \ge 1} g_l\,\bar{n}_l(\bar{n}_l + 1) = \sum_{l \ge 1} g_l \frac{e^{\beta e_l}}{(e^{\beta e_l} - 1)^2}, \qquad \bar{n}_l = \frac{1}{e^{\beta e_l}-1}$$
   (función [`fluct_demonio`](../bec_caja3d.py#L212-L217)). A baja energía ($u = \beta e_l \ll 1$), $\frac{e^u}{(e^u-1)^2} \sim \frac{1}{u^2}$. Aquí radica la bifurcación física entre los dos modelos:

### 5.2. Caja cúbica 3D: divergencia infrarroja y fluctuaciones anómalas ($\propto N^{4/3}$)

Si se intentase reemplazar la suma por la integral continua con $\rho_{\mathrm{caja}}(e) \propto e^{1/2}$, el integrando en el origen se comportaría como $e^{1/2} \cdot e^{-2} = e^{-3/2}$, cuya integral **diverge en el infrarrojo** ($e \to 0$). Esto significa que las fluctuaciones no provienen de la escala térmica $k_B T$, sino que están dominadas por los **modos discretos de menor energía**.

Para la caja periódica con $\eta = 4/\tau$, sumamos y restamos la singularidad $1/(\eta^2 |\mathbf{n}|^4)$:
$$\sum_{\mathbf{n}\neq 0} \frac{e^{\eta|\mathbf{n}|^2}}{(e^{\eta|\mathbf{n}|^2}-1)^2} = \frac{1}{\eta^2}\sum_{\mathbf{n}\neq 0}\frac{1}{|\mathbf{n}|^4} + \sum_{\mathbf{n}\neq 0}\left[\frac{e^{\eta|\mathbf{n}|^2}}{(e^{\eta|\mathbf{n}|^2}-1)^2} - \frac{1}{\eta^2|\mathbf{n}|^4}\right].$$
- **Término líder:** $\sum_{\mathbf{n}\neq 0} |\mathbf{n}|^{-4} \equiv Z_3(2)$ converge absolutamente (el código calcula $Z_3(2) = 16.53232$ sumando la red exacta hasta $S_{\max}=40\,000$ más la cola continua $4\pi/\sqrt{S_{\max}}$). Como $\tau = t\,\frac{4}{\pi}\left(\frac{N}{\zeta(3/2)}\right)^{2/3}$:
  $$\frac{Z_3(2)}{16}\tau^2 = \frac{Z_3(2)}{\pi^2\,\zeta(3/2)^{4/3}}\,t^2\,N^{4/3} \approx 0.46589\,t^2\,N^{4/3}.$$
- **Término sublíder exacto:** la diferencia entre corchetes es regular en $\mathbf{x}=0$ (donde vale $-1/12$) y puede aproximarse por su integral en $\mathbb{R}^3$. Haciendo $y = \sqrt{\eta}x$ y $u = y^2$:
  $$\int_{\mathbb{R}^3}\left[\frac{e^{\eta x^2}}{(e^{\eta x^2}-1)^2} - \frac{1}{\eta^2 x^4}\right]d^3x = 2\pi\eta^{-3/2}\int_0^\infty \left[\frac{e^u}{(e^u-1)^2} - \frac{1}{u^2}\right]u^{1/2}\,du.$$
  Integrando por partes con $\frac{d}{du}\left(\frac{1}{u}-\frac{1}{e^u-1}\right) = \frac{e^u}{(e^u-1)^2}-\frac{1}{u^2}$:
  $$2\pi\eta^{-3/2}\cdot \frac{1}{2}\int_0^\infty \left(\frac{1}{e^u-1} - \frac{1}{u}\right)u^{-1/2}\,du = \pi\eta^{-3/2}\Gamma(1/2)\zeta(1/2) = \zeta(1/2)\left(\frac{\pi\tau}{4}\right)^{3/2}.$$
  Como $\zeta(1/2) \approx -1.46035 < 0$, este término de orden $O(N^1)$ es **negativo**, por lo que $\langle \delta N_0^2\rangle/N^{4/3}$ converge hacia $0.4659\,t^2$ (`0.1165` para $t=0.5$) **desde abajo** (`fig10(b)` de `bec_caja3d.py`).

Así, el condensado en una caja 3D presenta **fluctuaciones anómalas** $\Delta N_0 \propto N^{2/3} \gg N^{1/2}$ (aunque $\Delta N_0/N \propto N^{-1/3} \to 0$).

### 5.3. Potencial armónico 3D: regularización infrarroja y fluctuaciones normales ($\propto N$)

En el oscilador armónico 3D, $g_n = \frac{1}{2}n^2 + \frac{3}{2}n + 1$, y el término cuadrático $\rho_{\mathrm{arm}}(e) \propto e^2$ **cancela la singularidad** $e^{-2}$ en el origen ($e^2 \cdot e^{-2} = 1$):
1. **Término $\frac{1}{2}n^2$ (líder):** converge en el infrarrojo y puede integrarse por partes con $\frac{e^u}{(e^u-1)^2}du = -d\frac{1}{e^u-1}$:
   $$\frac{\tau^3}{2}\int_0^\infty \frac{u^2 e^u}{(e^u-1)^2}\,du = \tau^3 \int_0^\infty \frac{u}{e^u-1}\,du = \zeta(2)\,\tau^3 = \frac{\zeta(2)}{\zeta(3)}\,t^3\,N \approx 1.36837\,t^3\,N.$$
   A $t=0.5$, el coeficiente asintótico es $\frac{\zeta(2)}{\zeta(3)}(0.5)^3 = 0.17105$. El confinamiento armónico restaura **fluctuaciones normales** $\langle \delta N_0^2\rangle \propto N^1$ ($\Delta N_0 \propto N^{1/2}$).
2. **Términos sublíderes $\frac{3}{2}n + 1$:**
   - Para $\frac{3}{2}\sum_{n=1}^\infty \frac{n e^{n/\tau}}{(e^{n/\tau}-1)^2}$, restando y sumando $\frac{\tau^2}{n}e^{-n/\tau}$ (cuya suma es $-\tau^2\ln(1-e^{-1/\tau}) \simeq \tau^2\ln\tau$) y evaluando $\int_0^\infty \left(\frac{u e^u}{(e^u-1)^2}-\frac{e^{-u}}{u}\right)du = 1 + \gamma_E$, se obtiene $\frac{3}{2}\tau^2(\ln\tau + 1 + \gamma_E)$.
   - Para el término $+1$, $\sum_{n=1}^\infty \frac{e^{n/\tau}}{(e^{n/\tau}-1)^2} \simeq \zeta(2)\tau^2$.
   Sumando ambos, las correcciones finitas satisfacen:
   $$\frac{\langle \delta N_0^2\rangle_{\mathrm{arm}}}{N} \simeq \frac{\zeta(2)}{\zeta(3)}t^3 + \left[\frac{3}{2}\ln\tau + \frac{3}{2}(1+\gamma_E) + \zeta(2)\right]\frac{\tau^2}{N} = 1.3684\,t^3 + O(N^{-1/3}\ln N) > 1.3684\,t^3.$$
   Esto explica por qué en `fig10(b)` de `bec_armonico3d.py`, a diferencia de la caja, $\langle \delta N_0^2\rangle/N$ converge **desde arriba** hacia `0.1711` y por qué la pendiente log-log finita entre $N=800$ y $6400$ es `0.903`, subiendo a `0.933` en $N\le 10^5$ rumbo al límite asintótico `1.000`.

---

## 6. Síntesis de resultados observados y guía de figuras

### 6.1. Métricas verificadas en las corridas completas
(Ejecuciones reproducibles con `--semilla 20261116`.)

| Magnitud / Chequeo | Caja 3D (`bec_caja3d.py`, `168.6 s`) | Potencial armónico 3D (`bec_armonico3d.py`, `92.7 s`) | Comparativa (`comparativa_caja_armonico.py`, `45.4 s`) |
|---|---|---|---|
| **Escala base ($\alpha=1$)** | $\varepsilon_1/k_B = 0.2754\,\mathrm{nK}$ ($L_0=10\,\mu\mathrm{m}$) | $\hbar\omega_0/k_B = 1.9677\,\mathrm{nK}$ ($\nu_0=41\,\mathrm{Hz}$) | $T_c^\infty(1000)=18.489\,\mathrm{nK}$ vs $18.506\,\mathrm{nK}$ |
| **Conservación / truncamiento** | Suma $33\,148$ niveles ($N=10^5$) | $\max\|\sum g_n n_n - N\|/N = 6.68\times 10^{-15}$; último nivel $1.9\times 10^{-46}$ | — |
| **MC ($N=500$) vs Canónico exacto** | Aceptación `0.42`; $\|\Delta N_0\|/\sigma$: mediana `0.39`, máx `1.74` | Aceptación `0.50`; $\|\Delta N_0\|/\sigma$: mediana `0.67`, máx `2.60` | Concordancia en todo $T$ ($N=400$) |
| **Exponente térmico ($N=50000$)** | — | — | Ajuste $\gamma = 1.537$ (teo. $1.500$) vs $\gamma = 2.832$ (teo. $3.000$) |
| **Capacidad calorífica en $T_c$** | Cúspide continua: `1.931` ($N=50000$) vs `1.926` teo. | Salto discontinuo: pico `9.912` ($N=50000$) hacia `10.805 -> 4.228` | Clásico: $3/2$ vs $3.000$ |
| **Corrimiento $T_c(N)/T_c^\infty-1$ [$N^{-1/3}$]** | Periódica `+1.032` (`+1.049` en `comp05`) vs `+0.997` teo.; Dirichlet `+2.916` | `-0.745` vs `-0.728` teo. | Signos opuestos confirmados ($N=10^2\to 10^6$) |
| **Fluctuaciones $\langle \delta N_0^2\rangle\propto N^\beta$ ($t=0.5$)** | Periódica `1.384` ($N\le 6400$) / `1.355` ($10^5$) $\to 4/3$ | `0.903` ($N\le 6400$) / `0.933` ($10^5$) $\to 1.000$ | Anómalas ($N^{4/3}$) vs Normales ($N^1$) |

### 6.2. Inventario de figuras y qué pregunta del proyecto responde cada una

- **Pregunta 1 (distribución de ocupaciones al bajar $T$):** `fig01_ocupaciones.png` en ambos sistemas y `fig05_perfiles_espaciales.png` (armónico). Muestra la desviación respecto a la exponencial clásica al aproximarse $\mu \to \varepsilon_0^-$ y la aparición de una distribución espacial bimodal debajo de $T_c$.
- **Pregunta 2 (evolución de $N_0/N$ con $T$):** `fig02_fraccion_condensada_mu.png` y `comp01_densidad_estados_y_fraccion.png`. Incluye bosones (GC, canónico exacto y MC) frente a partículas distinguibles MB (que no condensan en $T_c$).
- **Pregunta 3 (identificación de $T_c$):** `fig02`, `fig03_capacidad_calorifica.png`, `comp02_calor_especifico_y_entropia.png` y `comp03_espacio_fases_y_saturacion_N.png`. Se identifica $T_c$ tanto en el quiebre de $N_0/N$ y $\mu \to \varepsilon_0^-$, como en la cúspide/salto de $C_V$ y en la saturación $\mathcal{D} = \zeta(3/2)$.
- **Pregunta 4 (dependencia con $N$, densidad y $\alpha$):** `fig06_parametro_alpha.png`, `fig07` (isotermas $P$-$v$ y $\mathcal{P}$-$v_{\mathrm{arm}}$), `fig08_rampas_alpha_mc.png`, `comp03(b)` (condensación a $T$ fija aumentando $N$, saturación de $N_{\mathrm{ex}}$ en $N_c$) y `comp04_parametro_alpha_comparativa.png` ($\alpha_c$ y compresión adiabática).
- **Pregunta 5 (diferencias con el límite termodinámico y entre geometrías):** `fig04_tamano_finito.png`, `fig05_condiciones_frontera.png` (caja) y `comp05_convergencia_tamano_finito.png`. Evidencian el redondeo de la transición para $N$ finito, los corrimientos opuestos de $T_c(N)$ y las leyes de convergencia en $T_c^\infty$.
- **Pregunta propia (fluctuaciones del condensado):** `fig09_fluctuaciones.png`, `fig10_pregunta_propia_fluctuaciones.png` y `comp06_pregunta_propia_fluctuaciones.png`. Demuestran la diferencia entre $P(N_0)$ canónica (campana estrecha) y gran canónica (exponencial ancha), así como el escalamiento anómalo $N^{4/3}$ de la caja frente al normal $N^1$ de la trampa armónica.
