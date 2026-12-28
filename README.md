# statistical-physics-simulations

Simulaciones computacionales en Python desarrolladas para el curso de **Física Estadística (0302470)**, Instituto de Física – Universidad de Antioquia.

**Autores:** Jose Manuel Camacho y Juan Esteban Garcés.

---

## Proyectos incluidos

| Bloque | Tema | Métodos numéricos | Documentación detallada |
|---|---|---|---|
| **[miniproyecto1_discos_rigidos/](miniproyecto1_discos_rigidos/)** | Muestreo y simulación de un sistema de discos rígidos 2D | Muestreo directo por rechazo, Cadenas de Markov (MCMC) y Dinámica Molecular por Eventos | [README del Miniproyecto 1](miniproyecto1_discos_rigidos/README.md) |
| **[miniproyecto2_bec/](miniproyecto2_bec/)** | Condensación de Bose–Einstein (BEC) en $^{87}\mathrm{Rb}$: Caja cúbica 3D vs. Potencial armónico 3D | Gran canónico exacto, canónico exacto por recursión y Monte Carlo bosónico sobre espectro discreto | [README del Miniproyecto 2](miniproyecto2_bec/README.md) |

---

## Estructura del repositorio

```text
statistical-physics-simulations/
├── miniproyecto1_discos_rigidos/
│   ├── Miniproyecto1.ipynb            # Muestreo directo, MCMC y dinámica molecular por eventos
│   └── README.md
├── miniproyecto2_bec/
│   ├── bec_caja3d.py                  # Simulación BEC en caja cúbica 3D
│   ├── bec_armonico3d.py              # Simulación BEC en trampa armónica 3D
│   ├── comparativa_caja_armonico.py   # Comparativa completa entre ambas geometrías
│   ├── Miniproyecto2.ipynb            # Notebook de análisis e informe
│   ├── Miniproyecto2_Nov2026.pdf      # Reporte compilado
│   ├── docs/
│   │   └── teoria_y_simulacion.md     # Desarrollo teórico y algorítmico completo
│   ├── resultados/                    # 26 figuras PNG y metadatos JSON por geometría
│   └── README.md
├── requirements.txt
├── .gitignore
├── LICENSE                            # Licencia MIT
└── README.md
```

---

## Requisitos e instalación

- **Python:** $\ge 3.10$ (probado en Python 3.13)
- **Dependencias obligatorias:** `numpy`, `scipy`, `matplotlib`.
- **Dependencia opcional:** `jupyter` (para abrir y ejecutar los notebooks `.ipynb`).

En Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

En Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Ejecución rápida

### Miniproyecto 2 — Condensación de Bose–Einstein 3D

Ejecutar desde `miniproyecto2_bec/` (modo `--rapido` toma ~15–30 s por script):

```bash
cd miniproyecto2_bec
python bec_caja3d.py --rapido
python bec_armonico3d.py --rapido
python comparativa_caja_armonico.py --rapido
```

*(Sin `--rapido` ejecuta la estadística completa y regenera las figuras PNG, tablas CSV locales y JSON en `resultados/`).*

### Miniproyecto 1 — Discos rígidos 2D

```bash
jupyter notebook miniproyecto1_discos_rigidos/Miniproyecto1.ipynb
```

---

## Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta [LICENSE](LICENSE) para más detalles.
