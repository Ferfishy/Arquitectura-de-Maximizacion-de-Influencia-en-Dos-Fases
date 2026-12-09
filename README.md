# Maximización de Influencia en Redes Sociales con Restricciones Dinámicas: Arquitectura de Dos Fases

Repositorio oficial del **Proyecto de Título** para optar al título profesional de **Ingeniero en Informática** — Escuela de Ingeniería Informática, **Pontificia Universidad Católica de Valparaíso (PUCV)** (Diciembre 2026).

- **Autor:** Fernando Ariel Figueroa Olivares
- **Profesor Guía:** Sr. Ignacio Araya Z.
- **Profesor Correferente:** Sr. Marcelo Becerra R.

Este software implementa una arquitectura híbrida (**Redes Neuronales de Grafos + Optimización Dinámica Vectorizada**) para resolver el problema de **Maximización de Influencia Sostenida** bajo restricciones operativas de presupuesto ($B$) y horizonte temporal ($D$) sobre redes complejas de gran escala.

![Arquitectura de Dos Fases](results/figures/arquitectura_dos_fases.png)

---

## Descripción de la Arquitectura

El problema de Maximización de Influencia es $\text{NP-Hard}$. Evaluar la ganancia marginal dinámica de todos los nodos de una red mediante simulaciones de Monte Carlo resulta computacionalmente prohibitivo a medida que el grafo crece. Esta arquitectura desacopla el problema en **dos fases complementarias**:

1. **Fase 1 — Filtrado Inductivo mediante GraphSAGE (`fase1_gnn.py`):**
   - Implementa una Red Neuronal de Grafos basada en dos capas `SAGEConv` (*PyTorch Geometric*) con normalización *z-score* local por grafo sobre tres características estructurales por nodo: **Grado**, **Costo de activación $c(u)$** y **Centralidad PageRank**.
   - Estima el alcance individual esperado de cada nodo en una única pasada hacia adelante ($0{,}7\text{ s}$ a $1{,}2\text{ s}$ en redes medianas y $1{,}4\text{ s}$ a $5{,}0\text{ s}$ en redes masivas) y reduce el conjunto de candidatos de $V$ a un subconjunto élite $V'$ de tamaño $k' \ll |V|$.
   - Se incluyen dos conjuntos de pesos preentrenados:
     - `modelo_gnn_strict.pth`: entrenado bajo **partición estricta sin fuga de datos (*Zero-Leakage Out-of-Domain*)** exclusivamente sobre `{Deezer Europe, soc-Epinions1, Slashdot0811}` y validado sobre 4 redes completamente no vistas de familias disjuntas.
     - `modelo_gnn.pth`: modelo multigrafo entrenado sobre las 7 redes etiquetadas.

2. **Fase 2 — Selección Dinámica Adaptativa con Modelo SIS Vectorizado (`phase2_sis.py`):**
   - Opera únicamente sobre los $k'$ candidatos de $V'$, pero **simulando la propagación sobre el grafo completo $G$** (preservando la invariante topológica).
   - Modela la difusión reversible mediante un proceso epidemiológico **Susceptible–Infeccioso–Susceptible (SIS)** con tasa de infección $\beta$ y recuperación $\delta$, vectorizado mediante álgebra lineal dispersa (`scipy.sparse.csr_matrix`).
   - En cada paso $t \in \{0, \dots, D-1\}$, selecciona el nodo factible $u \in V' \setminus S$ que maximiza la razón ganancia marginal dinámica sobre costo:
     $$\text{ratio}(u, t) = \frac{\Delta(u \mid X_t, D - t)}{c(u)} \quad \text{sujeto a} \quad \sum_{s \in S} c(s) \le B$$

---

## Estructura del Repositorio

```text
├── datasets/                        # Colocar aquí las redes de entrada (.txt / .csv de SNAP)
├── graph_utils.py                   # Carga unificada de grafos, pesos Weighted Cascade y costos
├── generador_dataset.py             # Generación de Ground Truth (modelo IC) para entrenamiento
├── entrenamiento_gnn.py             # Entrenamiento multigrafo de la red GraphSAGE
├── modelo_gnn_strict.pth            # Pesos GNN protocolo estricto Zero-Leakage (3 redes train)
├── modelo_gnn.pth                   # Pesos GNN multigrafo (7 redes train)
├── fase1_gnn.py                     # Fase 1: inferencia rápida GNN y selección Top-k'
├── phase1_celf.py                   # Fase 1 (legado): heurística voraz clásica CELF (IC)
├── phase2_sis.py                    # Fase 2: selección dinámica SIS vectorizada y métrica IS(S)
├── main.py                          # Ejecución del pipeline principal (Fase 1 + Fase 2)
├── experiments.py                   # Comparativa Dos-Fases vs. Baseline y curvas de escalabilidad
├── requirements.txt                 # Dependencias de Python
├── exps/                            # Scripts reproducibles de todos los experimentos del informe
│   ├── ground_truth/                # Etiquetas IC precalculadas (dataset_*.csv) para reentrenar
│   ├── train_strict_and_check.py    # Entrenamiento Zero-Leakage + Spearman OOD en 4 redes no vistas
│   ├── run_benchmark_part1.py       # Benchmark multi-semilla (n=5): GNN vs Grado, PR, GLIE y CELF
│   ├── run_benchmark_part2.py       # Análisis ruido MC=10 vs MC=50 y filtro de exclusión c(u)>1
│   ├── run_large_main.py            # Evaluación en 4 redes masivas (hasta 77,360 nodos)
│   ├── run_constraints_sensitivity.py # Sensibilidad ante recortes del 50% en B y D
│   └── eval_gnn_metrics.py          # Métricas MSE/RMSE/MAE/Spearman por grafo y zero-shot
└── results/                         # Resultados experimentales y figuras del informe
    ├── logs/                        # Salidas completas (.txt) de cada batería experimental
    └── figures/                     # Gráficos de escalabilidad, benchmarks y diagrama de arquitectura
```

---

## Datasets Soportados

Las redes provienen del repositorio público [Stanford SNAP](https://snap.stanford.edu/data/) (no se incluyen los archivos crudos por tamaño; descárgalos y ubícalos en `datasets/`):

| Dataset | Archivo en `datasets/` | Topología | Nodos ($|V|$) | Aristas Dirigidas ($|E|$) | Rol (Zero-Leakage) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Deezer Europe** | `deezer_europe_edges.csv` | Red Musical de Amistad | 28,281 | 185,504 | Entrenamiento |
| **soc-Epinions1** | `soc-Epinions1.txt` | Red de Confianza Masiva | 75,879 | 811,480 | Entrenamiento |
| **Slashdot0811** | `Slashdot0811.txt` | Foro Tecnológico Masivo | 77,360 | 1,015,667 | Entrenamiento |
| **Facebook SNAP** | `facebook_combined.txt` | Red Social Comunitaria | 4,039 | 176,468 | Test No Visto |
| **Wiki-Vote SNAP** | `Wiki-Vote.txt` | Red de Votación / Autoridad | 7,115 | 201,524 | Test No Visto |
| **Twitch Francia** | `twitch/FR/musae_FR_edges.csv` | Red de Streaming | 6,549 | 225,332 | Test No Visto |
| **Email-Enron** | `Email-Enron.txt` | Red Corporativa | 36,692 | 367,662 | Test No Visto |
| **Twitch PTBR** | `musae_PTBR_edges.csv` | Red de Streaming | 1,912 | 62,598 | Entrenamiento (7-grafos) |

---

## Resumen de Resultados Principales

Los registros completos se encuentran en [`results/logs/`](results/logs/) y las gráficas en [`results/figures/`](results/figures/).

### 1. Benchmark Multi-Semilla Out-of-Domain ($n = 5$ semillas, $B=50, D=8, k'=20$)

Extracto de [`results/logs/resultados_experimentos_adicionales_parte1.txt`](results/logs/resultados_experimentos_adicionales_parte1.txt):

| Red No Vista | Dos-Fases GNN-Strict `IS(S)` | Top-20 Grado + SIS | Top-20 PageRank + SIS | CELF/TBCELF (IC) | GLIE-Ratio (sin F2) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Facebook SNAP** | **1697.86 ± 11.84** (5.0s) | 1725.66 ± 104.97 | 1288.09 ± 141.50 | 1579.09 ± 131.62 (9.2s) | 1566.70 ± 11.71 |
| **Wiki-Vote SNAP** | **2457.53 ± 7.58** (7.5s) | 2453.06 ± 6.80 | 2296.45 ± 20.72 | 2306.66 ± 36.71 (87.9s) | 2435.88 ± 5.41 |
| **Twitch Francia** | **3238.38 ± 7.15** (8.3s) | 3244.96 ± 10.38 | 2879.35 ± 102.40 | 3111.10 ± 36.76 (87.8s) | 3248.34 ± 2.29 |
| **Email-Enron** | **5857.51 ± 62.34** (24.9s) | 5935.84 ± 54.01 | 5269.55 ± 127.86 | *Inviable* | 1204.51 ± 315.55 |

- Correlación de rango de Spearman **$\rho(\text{GNN}, \text{SIS})$ de hasta 0.94** en redes completamente no vistas.
- Supera a **CELF/TBCELF** (+4.1% a +7.5% en influencia, hasta **11.7x** más rápido), a **PageRank** (+7.0% a +31.8%) y al filtro de exclusión $c(u)>1$ (+7.1% a +13.7%, hasta **51x** más rápido).
- Iguala en promedio al filtro por grado con casi **9x menor desviación estándar** en Facebook SNAP y resuelve grafos de hasta **77,360 nodos** en menos de **65 segundos**, reteniendo **93.7% a 100.7%** de la influencia ante recortes del 50% en presupuesto ($B=25$) o plazo ($D=4$).

![Transferencia Inductiva Zero-Leakage](results/figures/fig_spearman_ood.png)

![Benchmark Externo Out-of-Domain](results/figures/fig_benchmark_externo.png)

![Gran Escala y Sensibilidad](results/figures/fig_gran_escala_sensibilidad.png)

---

## Instalación

Requiere **Python 3.10+**:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

*(Si usas GPU con CUDA, instala `torch` y `torch-geometric` siguiendo las instrucciones oficiales para tu versión de CUDA).*

---

## Reproducción de Experimentos

### 1. Pipeline Principal (`main.py`)
Ejecuta la Fase 1 (GNN) + Fase 2 (SIS dinámico vectorizado) sobre el grafo configurado en `main.py`:

```bash
python3 main.py
```

### 2. Comparativa Dos-Fases vs. Baseline y Escalabilidad (`experiments.py`)
Compara la arquitectura frente al Baseline sin filtro y genera las curvas de escalabilidad:

```bash
python3 experiments.py
```

### 3. Batería Completa de Experimentos del Informe (`exps/`)

```bash
# 1) Entrenar GNN estricta (Zero-Leakage) y evaluar correlación de Spearman OOD
python3 exps/train_strict_and_check.py

# 2) Benchmark multi-semilla (n=5) vs Grado, PageRank, GLIE y CELF/TBCELF
python3 exps/run_benchmark_part1.py

# 3) Análisis de ruido Monte Carlo (MC=10 vs MC=50) y filtro de exclusión c(u) > 1
python3 exps/run_benchmark_part2.py

# 4) Ejecución en grafos de gran escala (Deezer, Email-Enron, soc-Epinions1, Slashdot0811)
python3 exps/run_large_main.py

# 5) Pruebas de sensibilidad de presupuesto (B=25) y plazo (D=4)
python3 exps/run_constraints_sensitivity.py

# 6) Métricas de regresión (MSE/RMSE/MAE/Spearman) por grafo para modelo_gnn.pth
python3 exps/eval_gnn_metrics.py
```
