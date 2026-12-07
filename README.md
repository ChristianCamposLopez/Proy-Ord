# Recomendación Interpretable de Cultivos (ANFIS + PyGAD)

Sistema híbrido de **Computación Flexible** que integra **Redes Neuronales**, **Sistemas Difusos (Takagi-Sugeno-Kang)** y **Algoritmos Genéticos (`pygad`)** para recomendar el cultivo agrícola óptimo entre **22 especies** a partir de **7 variables edafoclimáticas** en sus unidades físicas reales (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`), combinando alta precisión predictiva con reglas agronómicas legibles (`SI ... ENTONCES ...`).

---

## Estructura del Repositorio

- `src/`: Implementación modular en PyTorch (CPU) y PyGAD:
  - `data_loader.py` — Partición estratificada `60/20/20` (`Train` 1,320 / `Val` 440 / `Test` 440), universos $U$ y escalado exclusivo para MLP.
  - `mlp_standalone.py` — Red neuronal `CropMLP` + explicabilidad *post-hoc* con `SHAP`.
  - `fis_sugeno.py` — Sistemas difusos puros A (`66`), B (`110`) y C (`154` reglas) por clustering por clase.
  - `kmeans_rules.py` — K-Means por cultivo: exporta los 110 centroides y genera las figuras de los 22 cultivos (dispersión + tabla 5×7) más dos vistas generales: la proyección K-Means y la matriz de reglas.
  - `anfis_pytorch.py` — Red neuro-difusa `ANFISNetwork` vectorizada en espacio logarítmico.
  - `ga_optimizer.py` — Optimizador evolutivo `pygad` de 3 bloques, reparación monotónica y poda de reglas.
  - `explainability.py` — Curvas de convergencia, MFs antes/después, extracción de reglas y Frente de Pareto.
- `docs/`: Documentación pedagógica y técnica (ver índice abajo).
- `data/`: Dataset original (`Crop_recommendation.csv`) y particiones fijas (`train.csv`, `val.csv`, `test.csv`).
- `results/` y `figures/`: Métricas (`.csv`, `.json`), reglas extraídas (`.txt`), SHAP, matrices de confusión y gráficas. Las figuras se separan por entrega: `figures/avance1/` y `figures/avance2/`.
- `01_entrega1_EDA_modelos_base.ipynb`: Libreta completada de la Fase 1 (EDA, universos $U$ y baselines).

---

## Comparativa de Métricas Obtenidas (`Test`)

| Modelo | Granularidad | Reglas Activas | Accuracy Test | Macro F1 Test | Parámetros (TP) | Inferencia (ms/muestra) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Árbol de Decisión (Baseline) | N/A | 34 hojas | 0.9864 | 0.9862 | - | 0.0004 |
| Random Forest (Baseline) | N/A | - | 0.9977 | 0.9977 | - | 0.1985 |
| MLP Standalone (`CropMLP`) | N/A | N/A | 0.9591 | 0.9587 | 3,318 | 0.000383 |
| FIS Puro (A) | 3 términos | 66 | 0.6705 | 0.6372 | 0 | 0.003403 |
| FIS Puro (B) | 5 términos | 110 | 0.9227 | 0.9214 | 0 | 0.007127 |
| FIS Puro (C) | 7 términos | 154 | 0.9455 | 0.9442 | 0 | 0.011157 |
| ANFIS sin GA (A) | 3 términos | 66 | 0.9045 | 0.9018 | 11,658 | 0.001052 |
| ANFIS sin GA (B) | 5 términos | 110 | **0.9841** | **0.9840** | 19,430 | 0.001076 |
| ANFIS sin GA (C) | 7 términos | 154 | 0.9682 | 0.9682 | 27,202 | 0.002062 |
| ANFIS + PyGAD (B, libreta Avance 2) | 5 términos | **43 / 110 (-60.9%)** | 0.9705 | 0.9703 | 7,638 | 0.00133 |
| ANFIS + PyGAD (B, `--quick`) | 5 términos | **45 / 110 (-59.1%)** | 0.9614 | 0.9615 | 7,990 | 0.000794 |
| ANFIS + PyGAD (A/B/C, 5 seeds) | 3 / 5 / 7 | Pendiente (Bloque 4) | Pendiente | Pendiente | Pendiente | Pendiente |

---

## Guía Rápida con `uv` (CPU)

```bash
# 1. Instalar / sincronizar entorno ligero CPU desde pyproject.toml
uv sync

# 2. Verificar partición de datos y ejecutar prueba rápida de PyGAD (~111 s)
uv run python -m src.data_loader
uv run python -m src.ga_optimizer --quick
```

## Ejecución completa del Avance 2 (Fase 2 — 3 y 4 de diciembre de 2026)

El Avance 2 requiere demostrar los tres pilares de forma independiente y los resultados preliminares comparativos. Ejecute los comandos en orden desde la raíz del proyecto:

```bash
# 0. Sincronizar entorno
uv sync

# 1. Verificar partición de datos (Train 1320 / Val 440 / Test 440, 22 clases)
uv run python -m src.data_loader

# 2. Red Neuronal — MLP standalone (30 épocas + SHAP)
uv run python -m src.mlp_standalone
# Genera: results/mlp_metrics.json, results/mlp_shap_importance.csv,
#         figures/avance1/mlp_loss_curve.png, figures/avance1/mlp_confusion_matrix.png,
#         figures/avance1/mlp_shap_summary.png

# 3. Sistema Difuso — FIS Puro (sistemas A, B, C sin entrenamiento)
uv run python -m src.fis_sugeno
# Genera: results/fis_metrics.json, figures/avance1/fis_cm_sys_A.png, ..._B.png, ..._C.png

# 3b. Origen de las reglas — K-Means de los 22 cultivos
uv run python -m src.kmeans_rules
# Genera: results/avance2_fis_centroids_B.csv,
#         figures/avance2/avance2_fis_kmeans_<cultivo>.png (22) y
#         figures/avance2/avance2_fis_kmeans_all_crops.png

# 4. Sistema Híbrido sin GA — ANFIS (30 épocas, Adam)
uv run python -m src.anfis_pytorch
# Genera: results/anfis_no_ga_metrics.json, figures/avance1/anfis_loss_sys_*.png,
#         figures/avance1/anfis_cm_sys_*.png

# 5. Algoritmo Genético — PyGAD (modo rápido: Sistema B, 1 semilla, ~111 s)
uv run python -m src.ga_optimizer --quick
# Genera: results/ga_results_B_quick.json, results/ga_summary_B_quick.json,
#         results/extracted_rules_sys_B_seed_10_w_0.75_0.15_0.10_quick.txt,
#         figures/avance1/ga_convergence_*.png, figures/avance1/ga_mfs_*.png,
#         figures/avance1/ga_cm_*.png

# 6. Explicabilidad y Frente de Pareto (agrega todos los resultados guardados)
uv run python -m src.explainability
# Genera: figures/avance1/pareto_front.png
```

### Modo completo (para Bloque 4 / entrega final)

Para ejecutar las 5 semillas (`10 20 30 40 50`) en los 3 sistemas (A, B, C) con barrido de pesos de Pareto:

```bash
uv run python -m src.ga_optimizer \
  --systems A B C \
  --seeds 10 20 30 40 50 \
  --pop 30 \
  --gen 50 \
  --pareto-weights 0.75,0.15,0.10
```

Esto genera archivos `ga_results_*.json`, `ga_results_*.csv`, `ga_summary_*.json` en `results/` y las gráficas correspondientes en `figures/avance1/`.

### Requisitos del Avance 2 (según requerimientos.md)

- [x] Red Neuronal: arquitectura, hiperparámetros, entrenamiento, resultados (MLP standalone).
- [x] Sistema Difuso: variables lingüísticas, funciones de membresía, base de reglas, ejemplos de inferencia (FIS Puro A, B, C).
- [x] Algoritmo Genético: cromosoma de 3 bloques, función de aptitud multiobjetivo, operadores genéticos, justificación de qué se optimiza (PyGAD).
- [x] Interpretabilidad preliminar: reglas difusas extraídas, gráficas de MFs antes/después, SHAP del MLP.
- [x] Resultados preliminares comparativos: métricas en Test para modelo base, MLP, FIS, ANFIS sin GA, ANFIS + PyGAD (modo rápido).
- [ ] Evidencia Fase 2: código funcional, experimentos, gráficas de entrenamiento, evolución del fitness, evidencia de interpretabilidad (pendiente corridas completas de 5 semillas).

---

## Índice de Documentación (`docs/`)

0. [00 — Registro de Resultados del Avance 2](docs/00_registro_avance2.md)
1. [01 — Introducción al Aprendizaje Automático y las Redes Neuronales](docs/01_introduccion_ml_y_redes_neuronales.md)
2. [02 — Introducción a la Lógica Difusa y ANFIS](docs/02_introduccion_logica_difusa_y_anfis.md)
3. [03 — Introducción a los Algoritmos Genéticos](docs/03_introduccion_algoritmos_geneticos.md)
4. [04 — Glosario de Hiperparámetros](docs/04_glosario_hiperparametros.md)
5. [05 — Glosario de Parámetros y Variables del Sistema](docs/05_glosario_parametros.md)
6. [06 — Glosario de Funciones y Módulos (`src/`)](docs/06_glosario_funciones.md)
7. [07 — Flujo del Código, Pipeline y Comandos Manuales](docs/07_flujo_del_codigo.md)
8. [08 — Diccionario de Analogías Cotidianas](docs/08_diccionario_analogias.md)
9. [09 — Metodología y Procedimiento](docs/09_metodologia_y_procedimiento.md)
10. [10 — Análisis Crítico y Síntesis](docs/10_analisis_critico_y_sintesis.md)
11. [11 — Hallazgos y Auditoría del Avance 2](docs/11_hallazgos_auditoria_avance2.md)
12. [12 — Decisión técnica: por qué no se usa `scikit-fuzzy`](docs/12_decision_skfuzzy_vs_pytorch.md)
13. [13 — Origen de las reglas difusas: K-Means paso a paso](docs/13_origen_reglas_kmeans.md)
