# 00. Registro de Resultados — Avance 2 (Fase 2)

Este documento registra los resultados obtenidos en el Avance 2 (3 y 4 de diciembre de 2026), tal como se especifican en `requerimientos.md` y `HANDOFF.md`. Sirve como evidencia de que los tres pilares (Red Neuronal, Sistema Difuso, Algoritmo Genético) están implementados y evaluados de forma independiente.

---

## 1. Estado de implementación

| Pilar | Archivo en `src/` | Estado | Resultado clave (Test) |
|-------|------------------|--------|------------------------|
| Red Neuronal | `src/mlp_standalone.py` | Implementado | Accuracy 0.9591, Macro F1 0.9587, 3,318 TP |
| Sistema Difuso | `src/fis_sugeno.py` | Implementado | Sistema B: Accuracy 0.9227, Macro F1 0.9214, 110 reglas, 0 TP |
| Sistema Híbrido sin GA | `src/anfis_pytorch.py` | Implementado | Sistema B: Accuracy 0.9841, Macro F1 0.9840, 110 reglas, 19,430 TP |
| Algoritmo Genético | `src/ga_optimizer.py` | Implementado | Sistema B (libreta): 43 reglas activas de 110 (-60.91%), Macro F1 0.9703, 7,638 TP. Modo `--quick`: 45 reglas, 0.9615, 7,990 TP |
| Explicabilidad | `src/explainability.py` | Implementado | Reglas extraídas, MFs antes/después, Frente de Pareto |

**Decisión de arquitectura del motor difuso:** se mantiene la implementación en PyTorch/NumPy y `scikit-fuzzy` **no** se incorpora como dependencia. Los motivos (ausencia de Takagi-Sugeno multiclase, incompatibilidad con `autograd`, riesgo de underflow, costo dentro de PyGAD y mantenibilidad frente a `src/`) están documentados en `docs/12_decision_skfuzzy_vs_pytorch.md`.

---

## 2. Métricas consolidadas en Test

| Modelo | Reglas Activas | Accuracy Test | Macro F1 Test | Parámetros | Inferencia (ms/muestra) |
|--------|--------------|--------------|--------------|------------|-------------------------|
| Árbol de Decisión (Baseline) | 34 hojas | 0.9864 | 0.9862 | - | 0.0004 |
| Random Forest (Baseline) | - | 0.9977 | 0.9977 | - | 0.1985 |
| MLP Standalone | N/A | 0.9591 | 0.9587 | 3,318 | 0.000383 |
| FIS Puro (A) | 66 | 0.6705 | 0.6372 | 0 | 0.003403 |
| FIS Puro (B) | 110 | 0.9227 | 0.9214 | 0 | 0.007127 |
| FIS Puro (C) | 154 | 0.9455 | 0.9442 | 0 | 0.011157 |
| ANFIS sin GA (A) | 66 | 0.9045 | 0.9018 | 11,658 | 0.001052 |
| ANFIS sin GA (B) | 110 | 0.9841 | 0.9840 | 19,430 | 0.001076 |
| ANFIS sin GA (C) | 154 | 0.9682 | 0.9682 | 27,202 | 0.002062 |
| ANFIS + PyGAD (B, libreta Avance 2) | 43 / 110 | 0.9705 | 0.9703 | 7,638 | 0.00133 |
| ANFIS + PyGAD (B, --quick) | 45 / 110 | 0.9614 | 0.9615 | 7,990 | 0.000794 |

---

## 3. Archivos generados en el Avance 2

### Carpeta `results/`

| Archivo | Descripción | Generado por |
|---------|-------------|--------------|
| `mlp_metrics.json` | Métricas del MLP (Accuracy, F1, parámetros, tiempos) | `src.mlp_standalone` |
| `mlp_shap_importance.csv` | Importancia SHAP por variable (MLP) | `src.mlp_standalone` |
| `fis_metrics.csv` / `fis_metrics.json` | Métricas FIS Puro A, B, C | `src.fis_sugeno` |
| `anfis_no_ga_metrics.csv` / `anfis_no_ga_metrics.json` | Métricas ANFIS sin GA A, B, C | `src.anfis_pytorch` |
| `ga_results_B_quick.json` / `ga_results_B_quick.csv` | Resultado GA modo rápido (Sistema B, seed 10) | `src.ga_optimizer` |
| `ga_summary_B_quick.json` | Resumen GA modo rápido | `src.ga_optimizer` |
| `extracted_rules_sys_B_seed_10_w_0.75_0.15_0.10_quick.txt` | Reglas difusas legibles extraídas | `src.explainability` (vía `src.ga_optimizer`) |
| `baseline_metrics.csv` | Métricas modelos base (Fase 1) | Notebook Fase 1 |
| `baseline_permutation_importance.csv` | Importancia por permutación (Fase 1) | Notebook Fase 1 |
| `estadisticas_descriptivas.csv` | Estadísticas descriptivas del dataset | Notebook Fase 1 |

> Los 12 artefactos con prefijo `avance2_` (tabla de las 7 ANN, métricas MLP/FIS/ANFIS/GA, centroides K-Means, reglas extraídas y estado del GA) están catalogados en `docs/07_flujo_del_codigo.md`.

### Carpeta `figures/avance1/`

| Archivo | Descripción | Generado por |
|---------|-------------|--------------|
| `mlp_loss_curve.png` | Curva de pérdida MLP (Train/Val) | `src.mlp_standalone` |
| `mlp_confusion_matrix.png` | Matriz de confusión MLP Test | `src.mlp_standalone` |
| `mlp_shap_summary.png` | Importancia global SHAP MLP | `src.mlp_standalone` |
| `fis_cm_sys_{A,B,C}.png` | Matriz de confusión FIS Puro | `src.fis_sugeno` |
| `anfis_loss_sys_{A,B,C}.png` | Curva de pérdida ANFIS sin GA | `src.anfis_pytorch` |
| `anfis_cm_sys_{A,B,C}.png` | Matriz de confusión ANFIS sin GA | `src.anfis_pytorch` |
| `ga_convergence_*.png` | Curva de convergencia PyGAD | `src.explainability` |
| `ga_mfs_*.png` | MFs antes vs después de PyGAD | `src.explainability` |
| `ga_cm_*.png` | Matriz de confusión ANFIS + PyGAD | `src.explainability` |

### Carpeta `figures/avance2/`

| Archivo | Descripción | Generado por |
|---------|-------------|--------------|
| `avance2_fis_kmeans_<cultivo>.png` | Dispersión PCA de K-Means (parcelas + centroides ★) y tabla 5×7 de términos (22 archivos, uno por cultivo) | `02_avance2_mlp_fis_anfis.ipynb` (sección 3.0) |
| `avance2_fis_kmeans_all_crops.png` | Vista general: proyección K-Means de los 22 cultivos | `02_avance2_mlp_fis_anfis.ipynb` (sección 3.0) |
| `avance2_fis_kmeans_rules_all_crops.png` | Vista general: matriz de términos (reglas) de los 22 cultivos | `02_avance2_mlp_fis_anfis.ipynb` (sección 3.0) |
| `avance2_fis_rule_base.png` | Base completa de 110 reglas del Sistema B | `02_avance2_mlp_fis_anfis.ipynb` (sección 3.0) |
| `avance2_fis_rule_terms.png` | Frecuencia de términos por variable | `02_avance2_mlp_fis_anfis.ipynb` (sección 3.0) |

> El catálogo completo de las 53 figuras del Avance 2 está en `docs/07_flujo_del_codigo.md`.

---

## 4. Requisitos del Avance 2 cumplidos (según `requerimientos.md`)

| Requerimiento | Estado | Evidencia |
|---------------|--------|-----------|
| Red Neuronal: arquitectura, hiperparámetros, entrenamiento, resultados | Cumplido | `src/mlp_standalone.py`, `results/mlp_metrics.json` |
| Sistema Difuso: variables lingüísticas, funciones de membresía, base de reglas, ejemplos de inferencia | Cumplido | `src/fis_sugeno.py`, `results/fis_metrics.json` |
| Algoritmo Genético: cromosoma, función de aptitud, operadores genéticos, justificación | Cumplido | `src/ga_optimizer.py`, `results/ga_results_B_quick.json` |
| Interpretabilidad preliminar: importancia de variables, reglas difusas, visualizaciones | Cumplido | `results/mlp_shap_importance.csv`, `results/extracted_rules_*.txt` |
| Resultados preliminares comparativos: contraste de métricas | Cumplido | Tabla en sección 2 de este documento |
| Evidencia Fase 2: código funcional, experimentos, gráficas, evolución del fitness | Cumplido | `src/`, `results/`, `figures/avance1/`, `figures/avance2/` |

---

## 5. Pendiente para Bloque 4 (entrega final — 9 y 10 de diciembre de 2026)

- [ ] Ejecutar corridas completas de 5 semillas (`10 20 30 40 50`) en sistemas A, B, C.
- [ ] Barrido de pesos de Pareto para construir el frente completo.
- [ ] Consolidar tablas μ ± σ en `results/`.
- [ ] Construir el `.ipynb` final ejecutable.
- [ ] Regenerar el frente de Pareto con `uv run python -m src.explainability`.

---

## 6. Cómo reproducir el Avance 2

Desde la raíz del proyecto (`/home/m4r10/Documents/Proy-Ord`):

```bash
# 0. Sincronizar entorno
uv sync

# 1. Verificar partición de datos
uv run python -m src.data_loader

# 2. Ejecutar todos los módulos del Avance 2
uv run python -m src.mlp_standalone
uv run python -m src.fis_sugeno
uv run python -m src.anfis_pytorch
uv run python -m src.ga_optimizer --quick
uv run python -m src.explainability
```

Todos los resultados se guardan automáticamente en `results/`, `figures/avance1/` y `figures/avance2/`. No se requiere intervención manual.

---

Este registro da cumplimiento a la evidencia requerida para el Avance 2 según `requerimientos.md` (Fase 2, sección "Evidencia Fase 2").
