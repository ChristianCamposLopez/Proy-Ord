# HANDOFF.md — Ficha Operativa

## 1. Progreso por Hitos

- [x] **Fase 1 (26–27 Nov):** EDA, universos $U$ y baselines (DT 34 hojas `F1=0.9862`, RF `F1=0.9977`).
- [x] **Bloque 1:** `src/data_loader.py` (60/20/20) y `src/mlp_standalone.py` (30 épocas + SHAP).
- [x] **Bloque 2:** `src/fis_sugeno.py` (A=66, B=110, C=154) y `src/anfis_pytorch.py` (ANFIS sin GA).
- [x] **Bloque 3 (Avance 2):** `src/ga_optimizer.py`, `src/explainability.py`, PyGAD sobre Sistema B (pop=15, gen=15, 6 épocas rápidas + 30 finales) y documentación en `docs/`.
- [x] **Entregables Avance 2 (1 Dic):** Cuaderno autocontenido ejecutado con **0 errores**, 16 celdas de código, 53 figuras y 12 artefactos en `results/`. **Avance 2: 100% terminado.**
- [x] **Bloque 4 (Meta Final — 9/10 Dic):** Pipeline K-Fold, multi-semilla y Pareto implementado; cuaderno `03` ejecutado con 0 errores en modo `standard` (5 folds, 1 semilla). El modo `full` (5 semillas, `pop=30`, `gen=50`) queda listo para la corrida oficial.
- [x] **Libreta unificada de entrega:** `Proyecto_Final_Computacion_Flexible.ipynb` reúne las tres libretas (Partes I, II y III) en un solo recorrido reproducible. Ejecutada con **0 errores**, 84 celdas (45 de código) y 43 figuras.

## 2. Métricas Actuales (Test)

| Modelo | Reglas Activas | Accuracy Test | Macro F1 Test | TP | Cómo se obtuvo |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Regresión Logística | - | 0.9705 | 0.9703 | - | baseline_metrics.csv |
| Árbol de Decisión | 34 hojas | 0.9864 | 0.9862 | - | baseline_metrics.csv |
| Random Forest | - | 0.9977 | 0.9977 | - | baseline_metrics.csv |
| k-NN (k=5) | - | 0.9659 | 0.9658 | - | baseline_metrics.csv |
| SVM (RBF) | - | 0.9841 | 0.9840 | - | baseline_metrics.csv |
| **MLP Standalone** | N/A | 0.9591 | 0.9587 | 3,318 | `02_avance2_mlp_fis_anfis.ipynb` + `results/avance2_mlp_metrics.json` |
| **MLP Optimizada (ANN-3)** | N/A | 0.9864 | 0.9863 | 12,534 | Selección por Validation; Test 1 sola vez + `results/avance2_mlp_tuning.csv` |
| FIS Puro (A) | 66 | 0.6705 | 0.6372 | 0 | `results/avance2_fis_metrics.csv` |
| FIS Puro (B) | 110 | 0.9227 | 0.9214 | 0 | `results/avance2_fis_metrics.csv` |
| FIS Puro (C) | 154 | 0.9455 | 0.9442 | 0 | `results/avance2_fis_metrics.csv` |
| ANFIS sin GA (A) | 66 | 0.9045 | 0.9018 | 11,658 | `results/avance2_anfis_metrics.csv` |
| ANFIS sin GA (B) | 110 | 0.9841 | 0.9840 | 19,430 | `results/avance2_anfis_metrics.csv` |
| ANFIS sin GA (C) | 154 | 0.9682 | 0.9682 | 27,202 | `results/avance2_anfis_metrics.csv` |
| **ANFIS + PyGAD (B)** | **43 / 110** | **0.9705** | **0.9703** | **7,638** | `results/avance2_ga_metrics.json` (ga_state reutilizado) |

> **Nota sobre las 7 ANN:** la tabla oficial `results/avance2_mlp_tuning.csv` deja Test vacío para las variantes no seleccionadas. `results/avance2_mlp_tuning_exploratorio.csv` contiene un Test descriptivo para las siete, calculado después de la selección y **no usado para elegir**. La selección oficial fue por Validation (ANN-3).

## 3. Checklist de Entregables Avance 2

### Entregable 1 — Red neuronal (ANN)

| Requisito | Estado | Evidencia |
| :--- | :--- | :--- |
| Arquitectura implementada | [x] | `CropMLP` y `FlexibleANN` en notebook (celdas 5 y 7) |
| Hiperparámetros | [x] | `train_mlp(lr=1e-3, batch_size=32, epochs=30)` + tabla de 7 ANN en `results/avance2_mlp_tuning.csv` |
| Estrategia de entrenamiento | [x] | 30 épocas, Adam, ReduceLROnPlateau sobre val_loss, selección solo por Validation, Test 1 sola vez |
| Resultados obtenidos | [x] | MLP Base `F1=0.9587`; ANN-3 `F1=0.9863` en Test; `results/avance2_mlp_metrics.json`, `avance2_mlp_tuning.csv`, `avance2_consolidado.csv` |

### Entregable 2 — Sistema difuso

| Requisito | Estado | Evidencia |
| :--- | :--- | :--- |
| Variables lingüísticas | [x] | Tabla Markdown en notebook (celda 8): 7 variables, unidades, rangos `UNIVERSES`, etiquetas A/B/C |
| Funciones de membresía | [x] | Gaussianas uniformes iniciales; `PureSugenoFIS.predict_scores` con log-space; figuras `avance2_fis_mfs_sys_{A,B,C}.png` (7 variables en el Sistema B) |
| Reglas difusas | [x] | 66/110/154 reglas por K-Means por cultivo; `results/avance2_extracted_rules_B.txt` con 43 reglas activas legibles |
| Ejemplos de inferencia | [x] | 2 muestras de Test (alta confianza + caso frontera), con grados de pertenencia, 5 reglas top y vector de 22 logits (celda 11) |

### Entregable 3 — Algoritmo genético

| Requisito | Estado | Evidencia |
| :--- | :--- | :--- |
| Representación cromosómica | [x] | 183 genes: 3 hiperparámetros + 70 membresías + 110 máscaras; `ChromosomeCodec` |
| Función de aptitud | [x] | `0.75·F1_val + 0.15·ahorro_reglas + 0.10·ahorro_params − 100·P_invalid`; fitness solo en Validation |
| Operadores genéticos | [x] | Torneo K=3, elitismo 2, cruce uniforme, mutación adaptativa 25→5%, reparación monótona |
| Parámetros evolutivos | [x] | pop=15, gen=15, seed=42, 6 épocas rápidas, 30 finales, pesos 0.75/0.15/0.10 |

### Entregable 4 — Interpretabilidad

| Requisito | Estado | Evidencia |
| :--- | :--- | :--- |
| Importancia de variables | [x] | SHAP `DeepExplainer` MLP; `results/avance2_mlp_shap_importance.csv` + `avance2_mlp_shap.png` |
| Reglas difusas | [x] | `results/avance2_extracted_rules_B.txt` (reglas activas por cultivo) |
| Visualizaciones | [x] | 53 figuras `avance2_*.png` (MFs, K-Means de los 22 cultivos con dispersión + tabla, dos vistas generales: K-Means y reglas, curvas, CM, convergencia, comparativa, comparativa vs base, costo computacional) |
| Métodos de explicación seleccionados | [x] | Párrafo 6.1: SHAP post-hoc para ANN vs. reglas/MFs intrínsecas para FIS/ANFIS |

### Entregable 5 — Resultados preliminares

| Requisito | Estado | Evidencia |
| :--- | :--- | :--- |
| Comparación 4 familias | [x] | `results/avance2_consolidado.csv` con modelos base, ANN, FIS, ANFIS, ANFIS+PyGAD |
| Código funcional | [x] | Notebook ejecutado: EXIT=0, 0 errores, 0 celdas sin salida, `nbformat.validate` limpio |
| Experimentos preliminares | [x] | 7 ANN entrenadas + 5 modelos base + 3 FIS + 3 ANFIS + 1 PyGAD |
| Gráficas de entrenamiento | [x] | `avance2_mlp_curvas.png`, `avance2_mlp_learning_curves.png`, `avance2_ann_best_learning_curves.png`, `avance2_ann_accuracy_vs_params.png`, `avance2_ann_tuning.png`, `avance2_anfis_learning_curves.png` |
| Gráficas de evolución fitness | [x] | `avance2_ga_convergence.png` (mejor y medio por generación) |
| Evidencia de interpretabilidad | [x] | SHAP, reglas extraídas, MFs antes/después |

## 4. Artefactos Generados en `results/` (prefijo `avance2_`)

| Archivo | Contenido |
| :--- | :--- |
| `avance2_mlp_tuning.csv` | Tabla oficial de las 7 ANN (Val Macro F1, neuronas, kernel denso, parámetros, memoria, tiempo e inferencia; Test solo para la seleccionada) |
| `avance2_mlp_tuning_exploratorio.csv` | Tabla exploratoria con Test para las 7 ANN (no se usa para seleccionar) |
| `avance2_mlp_metrics.json` | Métricas MLP Base |
| `avance2_mlp_shap_importance.csv` | Importancia SHAP MLP |
| `avance2_fis_metrics.csv` | Métricas FIS Puro A/B/C |
| `avance2_anfis_metrics.csv` | Métricas ANFIS sin GA A/B/C |
| `avance2_ga_metrics.json` | Métricas PyGAD (43/110 reglas, F1 Test 0.9703) |
| `avance2_ga_state.npz` | Mejor cromosoma persistido (reutilizable sin repetir búsqueda) |
| `avance2_consolidado.csv` | Tabla comparativa final en Test |
| `avance2_extracted_rules_B.txt` | Reglas difusas legibles por cultivo (43 activas) |
| `avance2_auditoria_sobreajuste.csv` | F1 Train vs Val y brecha por sistema |

## 5. Figuras Generadas en `figures/avance2/` (prefijo `avance2_*`, 53 en total)

- **Redes neuronales (9):** `avance2_mlp_cm.png`, `avance2_mlp_curvas.png`, `avance2_mlp_learning_curves.png`, `avance2_mlp_shap.png`, `avance2_ann_best_learning_curves.png`, `avance2_ann_tuning.png`, `avance2_ann_optimizada_cm.png`, `avance2_ann_accuracy_vs_params.png`, `avance2_ann_vs_base.png`.
- **Difuso y ANFIS (39):** `avance2_fis_mfs_sys_{A,B,C}.png`, `avance2_fis_cm_sys_{A,B,C}.png`, `avance2_fis_kmeans_<cultivo>.png` (22 archivos con dispersión K-Means + tabla), `avance2_fis_kmeans_all_crops.png`, `avance2_fis_kmeans_rules_all_crops.png`, `avance2_fis_rule_base.png`, `avance2_fis_rule_terms.png`, `avance2_anfis_mfs_{A,B,C}.png`, `avance2_anfis_cm_sys_{A,B,C}.png`, `avance2_anfis_learning_curves.png`.
- **Genético y comparativa (4):** `avance2_ga_convergence.png`, `avance2_ga_mfs.png`, `avance2_pareto_reglas_f1.png`, `avance2_comparativa_consolidada.png`.
- **Auditoría (1):** `avance2_auditoria.png`.

## 6. Documentación y Referencias

- Especificación base (NO modificar): `CONTEXT.md`
- Decisión `scikit-fuzzy` vs. PyTorch/NumPy: `docs/12_decision_skfuzzy_vs_pytorch.md`
- Guías técnicas y pedagógicas: `docs/01_*.md` a `docs/12_*.md` (índice en `README.md`)
- Ejecución: `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 02_avance2_mlp_fis_anfis.ipynb` y `... 03_entrega_final_kfold_multiseed.ipynb`

## 7. Acción pendiente (opcional): corrida oficial `full`

El pipeline y el cuaderno ya están cerrados con el modo `standard`. Para la corrida oficial de la especificación:

1. Ejecutar `uv run python run_final_experiments.py --mode full --tag full` (5 semillas, `pop=30`, `gen=50`). El checkpoint reanuda si se interrumpe.
2. Para incrustar esa corrida en el cuaderno, cambiar `tag="final_standard"` por `tag="full"` en la celda del pipeline y volver a ejecutar `03_entrega_final_kfold_multiseed.ipynb`.

---

## 8. Bloque 4 — Entrega final (K-Fold y multi-semilla)

### 8.1 Módulos nuevos

| Archivo | Función |
| :--- | :--- |
| `src/coverage.py` | Reglas activas por cultivo, clases sin cubrir y reparación de cobertura |
| `src/final_experiments.py` | K-Fold estratificado, GA+ANN, GA+FIS, GA+ANFIS A/B/C, Pareto, tests y tablas |
| `src/final_figures.py` | Boxplot K-Fold, Pareto A/B/C, cobertura rice/jute y convergencia multi-semilla |
| `run_final_experiments.py` | CLI `--mode fast|standard|full`, checkpoints y reanudación |
| `03_entrega_final_kfold_multiseed.ipynb` | Cuaderno reproducible que orquesta `src/` |

### 8.2 Protocolo

- `StratifiedKFold(n_splits=5)`: 1,320 Train interno / 440 Validation / 440 Test por fold.
- Escalador y K-Means solo en Train interno; Test del fold una sola vez.
- Cobertura: `fitness -= 5.0 * uncovered_classes` y reparación `enforce_full_class_coverage=True`.
- Genomas: ANN 8 genes; FIS `14·M + R`; ANFIS A/B/C 111/183/255 genes.
- Presupuesto oficial: `pop=30`, `gen=50`, semillas `[10, 20, 30, 40, 50]` (`--mode full`).
- Presupuesto del cuaderno: `standard` (5 folds, 1 semilla, pop/gen 15).

### 8.3 Comandos

```bash
uv run python run_final_experiments.py --mode standard --tag final_standard
uv run python run_final_experiments.py --mode full --tag full
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 03_entrega_final_kfold_multiseed.ipynb
```

### 8.4 Artefactos

- `results/final_kfold_results_by_fold.csv`
- `results/final_summary_mean_std.csv` (incluye `best_f1_seed`, `compression_ratio`, `rule_retention_pct`, `memory_mb`, `uncovered_classes`)
- `results/final_comparacion_directa_base_vs_ga.csv`
- `results/final_class_coverage_report.csv`
- `results/final_pareto_front.csv`
- `results/final_statistical_tests.csv`
- `results/final_best_chromosomes.json`
- `results/final_rule_ablation_report.csv`
- `results/final_anexo_reglas_optimizadas_ABC.txt`
- `results/final_runs_<tag>.json`
- `figures/final/final_kfold_boxplot_f1.png`
- `figures/final/final_f1_vs_params_log.png`
- `figures/final/final_learning_curves_base_vs_ga.png`
- `figures/final/final_pareto_front_ABC.png`
- `figures/final/final_class_coverage_rice_jute.png`
- `figures/final/final_rule_pruning_heatmap_22xK.png` (matriz unificada 22 cultivos × K prototipos)
- `figures/final/final_mfs_asymmetric_reconfig_ABC.png`
- `figures/final/final_multimetric_tradeoff_ABC.png`
- `figures/final/final_rule_ablation_importance.png`
- `figures/final/final_ga_convergence_multiseed.png`

### 8.5 Resultados (modo `standard`: 5 folds, 1 semilla, pop/gen 15)

| Modelo | Reglas activas | Macro F1 Test (μ ± σ) | Parámetros |
| :--- | :---: | :---: | :---: |
| Árbol de Decisión | 34 | 0.9812 ± 0.0049 | 34 |
| MLP Base | - | 0.9542 ± 0.0110 | 3,318 |
| GA+ANN | - | 0.9809 ± 0.0040 | 4,867 ± 2,138 |
| FIS Puro (B) | 110 | 0.9331 ± 0.0050 | 2,490 |
| ANFIS sin GA (B) | 110 | 0.9638 ± 0.0106 | 19,430 |
| GA+FIS (B) | 69.0 ± 8.2 | 0.8368 ± 0.0165 | 1,588 ± 180 |
| GA+ANFIS (A) | 28.8 ± 2.3 | 0.9655 ± 0.0080 | 5,111 ± 407 |
| GA+ANFIS (B) | 44.2 ± 4.6 | 0.9625 ± 0.0078 | 7,849 ± 813 |
| GA+ANFIS (C) | 71.4 ± 9.2 | 0.9506 ± 0.0139 | 12,664 ± 1,615 |

**Cobertura (qué significa).** Cada cultivo tiene sus propias reglas. El GA puede apagar reglas, pero si apaga todas las de un cultivo, ese cultivo se queda sin ninguna regla que lo explique: está *sin cobertura*. En el Avance 2 quedaron 43/110 reglas activas y 3 cultivos sin ninguna: `rice`, `jute` y `pomegranate`. Tras reparar: `uncovered = 0`, Macro F1 0.9720 → 0.9771, `rice` 0.8000 → 0.9744 y `jute` 0.7097 → 0.9756. `pomegranate` ya acertaba por reglas de otros cultivos, así que su F1 no cambia; se reactivan las reglas 41, 97 y 104.

**Ablación Leave-One-Rule-Out (Sistema B, `seed=10, fold=1`):** 44 reglas activas evaluadas en `Validation` → 13 Críticas ($\Delta F1 \ge 0.01$), 16 Moderadas ($0.001 \le \Delta F1 < 0.01$) y 15 Marginales/Redundantes ($\Delta F1 < 0.001$).

**Pareto:** los 12 puntos (3 sistemas × 4 pesos) mantienen `uncovered = 0`; el peso por defecto `0.75/0.15/0.10` es no dominado en A y B.

**Tests:** Wilcoxon pareado con 5 bloques → p = 0.0625 (no significativo, mínimo posible con 5 pares); Friedman global → p = 0.000383 (significativo). El modo `full` con 5 semillas aumenta la potencia.

**Cuadernos ejecutados (0 errores, `nbformat.validate` limpio):**
- `03_entrega_final_kfold_multiseed.ipynb` (24 celdas) y `Proyecto_Final_Computacion_Flexible.ipynb` (87 celdas), ambos con selector `RUN_MODE = "standard"` listo para cambiar a `"full"`.

**Artefactos:** 9 archivos en `results/final_*`, `figures/final/final_*.png` (10 figuras unificadas).
