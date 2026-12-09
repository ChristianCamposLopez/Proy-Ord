# Recomendación Interpretable de Cultivos (ANFIS + PyGAD)

Sistema híbrido de **Computación Flexible** que integra **Redes Neuronales**, **Sistemas Difusos (Takagi-Sugeno-Kang)** y **Algoritmos Genéticos (`pygad`)** para recomendar el cultivo agrícola óptimo entre **22 especies** a partir de **7 variables edafoclimáticas** en sus unidades físicas reales (`N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`), combinando alta precisión predictiva con reglas agronómicas legibles (`SI ... ENTONCES ...`).

---

## Estructura del Repositorio

- `src/`: Implementación modular en PyTorch (CPU) y PyGAD:
  - `data_loader.py` — Partición estratificada `60/20/20` (`Train` 1,320 / `Val` 440 / `Test` 440), K-Fold estratificado (`FoldSplit`), universos $U$ y escalado exclusivo para MLP.
  - `mlp_standalone.py` — Red neuronal `CropMLP` + explicabilidad *post-hoc* con `SHAP`.
  - `fis_sugeno.py` — Sistemas difusos puros A (`66`), B (`110`) y C (`154` reglas) por clustering por clase.
  - `kmeans_rules.py` — K-Means por cultivo: exporta los 110 centroides y genera las figuras de los 22 cultivos (dispersión + tabla 5×7) más dos vistas generales: la proyección K-Means y la matriz de reglas.
  - `anfis_pytorch.py` — Red neuro-difusa `ANFISNetwork` vectorizada en espacio logarítmico.
  - `ga_optimizer.py` — Optimizador evolutivo `pygad` de 3 bloques, reparación monotónica y poda de reglas.
  - `explainability.py` — Curvas de convergencia, MFs antes/después, extracción de reglas y Frente de Pareto.
  - `coverage.py` — Cobertura por cultivo: reglas activas por clase, clases sin cubrir y reparación con prioridad de clúster.
  - `final_experiments.py` — K-Fold estratificado, GA sobre ANN/FIS/ANFIS A/B/C, barrido Pareto y tests de Wilcoxon/Friedman.
  - `final_figures.py` — Las cuatro figuras de la entrega final en lenguaje llano: precisión por modelo, coste de simplificar, mapa de cobertura por cultivo y convergencia del GA.
  - `run_final_experiments.py` — Orquestador CLI con modos `fast`, `standard` y `full`, checkpoints reanudables y tablas `final_*`.
- `docs/`: Documentación pedagógica y técnica (ver índice abajo).
- `data/`: Dataset original (`Crop_recommendation.csv`) y particiones fijas (`train.csv`, `val.csv`, `test.csv`).
- `results/` y `figures/`: Métricas (`.csv`, `.json`), reglas extraídas (`.txt`), SHAP, matrices de confusión y gráficas. Las figuras se separan por entrega: `figures/avance1/` y `figures/avance2/`.
- `01_entrega1_EDA_modelos_base.ipynb`: Libreta completada de la Fase 1 (EDA, universos $U$ y baselines).
- `02_avance2_mlp_fis_anfis.ipynb`: Libreta autocontenida del Avance 2 (MLP, FIS, ANFIS y PyGAD).
- `03_entrega_final_kfold_multiseed.ipynb`: Libreta de la entrega final (K-Fold, multi-semilla, Pareto y tests estadísticos). Importa los módulos de `src/`.
- `Proyecto_Final_Computacion_Flexible.ipynb`: **Libreta unificada de entrega**. Reúne las tres etapas en un solo recorrido reproducible (Parte I: EDA y modelos base; Parte II: MLP, FIS, ANFIS y primer GA; Parte III: cobertura, K-Fold, Pareto y tests). Ejecutada con 0 errores: 84 celdas (45 de código) y 43 figuras.

---

## Comparativa de Métricas Obtenidas (`Test`)

> Esta tabla usa el protocolo anterior de una sola partición 60/20/20. La sección del Bloque 4 repite la comparación con K-Fold de 5 folds; por eso los valores cambian ligeramente. Son protocolos distintos, no correcciones.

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

### Resultados del Bloque 4 (K-Fold estratificado, 5 folds, semilla 10)

Media ± desviación sobre los 5 folds. El Test de cada fold se evaluó una sola vez, después de elegir el modelo en Validation.

#### ¿Qué significa "cobertura por cultivo"?

Cada cultivo tiene sus propias reglas difusas. El GA puede apagar reglas para simplificar el modelo, pero si apaga **todas** las de un cultivo, ese cultivo se queda sin ninguna regla que lo explique: decimos que está *sin cobertura*.

En el Avance 2, el mejor cromosoma conservó 43 de 110 reglas y dejó `rice`, `jute` y `pomegranate` con cero reglas. La reparación reactiva una regla por cultivo vacío:

| Cultivo | Reglas antes | Reglas después | F1 antes | F1 después |
| :--- | :---: | :---: | :---: | :---: |
| `rice` (arroz) | 0 | 1 | 0.8000 | **0.9744** |
| `jute` (yute) | 0 | 1 | 0.7097 | **0.9756** |
| `pomegranate` (granada) | 0 | 1 | 1.0000 | 1.0000 |

`pomegranate` ya acertaba gracias a reglas de otros cultivos, así que su F1 no cambia; la mejora visible está en `rice` y `jute`. El Macro F1 global sube de 0.9720 a 0.9771 y `uncovered_classes` pasa de 3 a 0.

| Modelo | Granularidad | Reglas activas | Accuracy Test | Macro F1 Test | Parámetros | Inferencia (ms/muestra) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Árbol de Decisión | N/A | 34 hojas | 0.9813 ± 0.0049 | **0.9812 ± 0.0049** | 34 | 0.0003 |
| MLP Base | N/A | N/A | 0.9546 ± 0.0109 | 0.9542 ± 0.0110 | 3,318 | 0.0004 |
| GA+ANN | N/A | N/A | 0.9809 ± 0.0040 | 0.9809 ± 0.0040 | 4,867 ± 2,138 | 0.0006 |
| FIS Puro (A) | 3 términos | 66 | 0.6964 ± 0.0108 | 0.6635 ± 0.0116 | 1,494 estructurales | 0.0030 |
| FIS Puro (B) | 5 términos | 110 | 0.9341 ± 0.0048 | 0.9331 ± 0.0050 | 2,490 estructurales | 0.0044 |
| FIS Puro (C) | 7 términos | 154 | 0.9445 ± 0.0060 | 0.9442 ± 0.0061 | 3,486 estructurales | 0.0066 |
| ANFIS sin GA (B) | 5 términos | 110 | 0.9641 ± 0.0104 | 0.9638 ± 0.0106 | 19,430 | 0.0015 |
| ANFIS sin GA (C) | 7 términos | 154 | 0.9705 ± 0.0032 | 0.9703 ± 0.0035 | 27,202 | 0.0017 |
| GA+FIS (A) | 3 términos | 33.0 ± 1.5 | 0.6114 ± 0.0182 | 0.5700 ± 0.0235 | 768 ± 34 | 0.0013 |
| GA+FIS (B) | 5 términos | 69.0 ± 8.2 | 0.8418 ± 0.0159 | 0.8368 ± 0.0165 | 1,588 ± 180 | 0.0029 |
| GA+FIS (C) | 7 términos | 71.2 ± 18.3 | 0.8682 ± 0.0357 | 0.8634 ± 0.0381 | 1,664 ± 402 | 0.0032 |
| GA+ANFIS (A) | 3 términos | 28.8 ± 2.3 | 0.9659 ± 0.0078 | 0.9655 ± 0.0080 | 5,111 ± 407 | 0.0008 |
| GA+ANFIS (B) | 5 términos | 44.2 ± 4.6 | 0.9627 ± 0.0081 | 0.9625 ± 0.0078 | 7,849 ± 813 | 0.0010 |
| GA+ANFIS (C) | 7 términos | 71.4 ± 9.2 | 0.9509 ± 0.0135 | 0.9506 ± 0.0139 | 12,664 ± 1,615 | 0.0012 |

> El presupuesto oficial (`--mode full`: 5 semillas, `pop=30`, `gen=50`) está implementado y disponible; la tabla corresponde al modo `standard` (5 folds, 1 semilla, `pop/gen=15`) que ejecuta el cuaderno `03` para ser reproducible en un portátil. Los tests de Wilcoxon con 5 pares no alcanzan significancia (p = 0.0625); Friedman sí detecta diferencias globales (p = 0.000383).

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

### Bloque 4 — Entrega final (K-Fold, multi-semilla y Pareto)

El bloque 4 se ejecuta con un único orquestador que guarda checkpoints y produce las tablas y figuras finales:

```bash
# Validación rápida (2 folds, 1 semilla, presupuesto mínimo)
uv run python run_final_experiments.py --mode fast --folds 2 --tag smoke

# Presupuesto del cuaderno reproducible (5 folds, 1 semilla, pop/gen 15)
uv run python run_final_experiments.py --mode standard --tag final_standard

# Presupuesto oficial del plan (5 folds, 5 semillas, pop=30, gen=50)
uv run python run_final_experiments.py --mode full --tag full
```

Cada modelo se guarda en `results/final_runs_<tag>.json`; si el proceso se interrumpe, el mismo comando reanuda desde el último modelo completado (`--force` reinicia desde cero).

Salidas principales:

- `results/final_kfold_results_by_fold.csv` — métricas por fold y semilla.
- `results/final_summary_mean_std.csv` — resumen $\mu \pm \sigma$.
- `results/final_class_coverage_report.csv` — reglas activas y F1 por cultivo.
- `results/final_pareto_front.csv` — barrido de pesos y puntos no dominados.
- `results/final_statistical_tests.csv` — Wilcoxon pareado y Friedman global.
- `figures/final/final_kfold_boxplot_f1.png`
- `figures/final/final_pareto_front_ABC.png`
- `figures/final/final_class_coverage_rice_jute.png`
- `figures/final/final_ga_convergence_multiseed.png`

El modo heredado `uv run python -m src.ga_optimizer --systems A B C --seeds 10 20 30 40 50 --pop 30 --gen 50` sigue disponible para reproducir la corrida del Avance 2.

### Requisitos del Avance 2 (según requerimientos.md)

- [x] Red Neuronal: arquitectura, hiperparámetros, entrenamiento, resultados (MLP standalone).
- [x] Sistema Difuso: variables lingüísticas, funciones de membresía, base de reglas, ejemplos de inferencia (FIS Puro A, B, C).
- [x] Algoritmo Genético: cromosoma de 3 bloques, función de aptitud multiobjetivo, operadores genéticos, justificación de qué se optimiza (PyGAD).
- [x] Interpretabilidad preliminar: reglas difusas extraídas, gráficas de MFs antes/después, SHAP del MLP.
- [x] Resultados preliminares comparativos: métricas en Test para modelo base, MLP, FIS, ANFIS sin GA, ANFIS + PyGAD (modo rápido).
- [ ] Evidencia Fase 2: código funcional, experimentos, gráficas de entrenamiento, evolución del fitness, evidencia de interpretabilidad (pendiente corridas completas de 5 semillas).

### Requisitos del Bloque 4 (entrega final)

- [x] Cobertura por cultivo: penalización `-5.0 * uncovered_classes` y reparación con `enforce_full_class_coverage=True` (`uncovered` 3 → 0; `rice` F1 0.8000 → 0.9744, `jute` 0.7097 → 0.9756).
- [x] K-Fold estratificado 60/20/20 (1,320/440/440) con el Test de cada fold aislado.
- [x] GA sobre ANN (8 genes), FIS puro (`14·M + R` genes) y ANFIS A/B/C (111/183/255 genes).
- [x] Barrido Pareto con los cuatro juegos de pesos y tests de Wilcoxon/Friedman.
- [x] Cuaderno `03_entrega_final_kfold_multiseed.ipynb` ejecutado con 0 errores y `nbformat.validate` limpio.
- [x] Modo `full` implementado (`pop=30`, `gen=50`, semillas `10, 20, 30, 40, 50`) y reanudable por checkpoint.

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
14. [14 — Entrega Final: K-Fold Estratificado, Cobertura Garantizada y Auditoría Post-hoc](docs/14_entrega_final_kfold_auditoria.md)
