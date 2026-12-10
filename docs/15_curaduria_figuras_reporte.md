# 15. Curaduría de figuras para el Reporte Técnico Final

Este documento selecciona, con rutas verificadas y métricas reales, las figuras que deben
aparecer en el **Reporte Técnico Final**. No es un inventario exhaustivo: es una lista de
curaduría pensada para que otro agente redacte el reporte sin tener que volver a explorar
`figures/`.

**Regla de oro:** toda cifra citada aquí proviene de `results/final_*.csv|json`. Ninguna es
estimada.

---

## 1. Inventario real de partida

| Carpeta | PNG | Peso | Uso recomendado |
|---|---|---|---|
| `figures/avance1/` | 24 | 2.21 MB | EDA y modelos base + legado (`fis_*`, `anfis_*`, `ga_*`) |
| `figures/avance2/` | 53 | 9.42 MB | 22 K-Means individuales, MFs, ANN, ANFIS, Pareto preliminar |
| `figures/final/` | 20 | 7.47 MB | Resultados definitivos + auditoría de explicabilidad |
| `figures/por_cultivo/<cultivo>/` | 66 | — | Auditoría local, **no** va al reporte |
| **Total** | **163** | **19.1 MB** | |

De las `20` figuras en `figures/final/`, **15 son canónicas** (las produce
`src/final_experiments.py` vía el diccionario `artifacts["paths"]` y las consume la libreta
unificada). Las otras `5` son remanentes superseded (ver §4).

La libreta `Proyecto_Final_Computacion_Flexible.ipynb` renderiza **54 imágenes** en outputs;
el reporte no debe duplicarlas todas.

---

## 2. Selección curada (figuras que sí van al reporte)

### Prioridad 1 — núcleo argumental (8 figuras)

| # | Ruta | Qué muestra | Métrica real (caption) | Sección |
|---|---|---|---|---|
| F1 | `figures/avance1/eda_correlacion.png` | Matriz de correlación de las 7 variables | `P–K r = 0.74`; resto < 0.30 | 2.1 / EDA |
| F2 | `figures/avance1/eda_perfil_cultivos.png` | Perfil medio por cultivo (normalizado) | 22 cultivos, 7 variables; base natural de las reglas | 2.1 / EDA |
| F3 | `figures/avance2/avance2_fis_kmeans_all_crops.png` | 22 paneles: centroides K-Means → MFs (5×5) | A=3, B=5, C=7 prototipos → 66/110/154 reglas | 2.3 |
| F4 | `figures/final/final_mfs_asymmetric_reconfig_ABC.png` | Reconfiguración asimétrica de MFs A/B/C tras GA | A: 66→28.8 reglas; B: 110→44.2; C: 154→71.4 | 2.3 / 3.8 |
| F5 | `figures/final/final_kfold_boxplot_f1.png` | Boxplot Macro F1 por modelo, K-Fold 5 | DT `0.9812 ± 0.0049`; GA+ANN `0.9809 ± 0.0040`; GA+ANFIS A/B/C `0.9655/0.9625/0.9506` | 3.1 |
| F6 | `figures/final/final_class_coverage_rice_jute.png` | Estudio de caso de cobertura por cultivo | `rice 0.8000 → 0.9744`; `jute 0.7097 → 0.9756`; `uncovered 3 → 0` | 3.1 / 3.10 |
| F7 | `figures/final/final_multimetric_tradeoff_ABC.png` | Compromiso Accuracy/F1/reglas/parámetros/latencia | Macro F1 `0.9720 → 0.9771` al garantizar cobertura | 3.1 |
| F8 | `figures/final/final_pareto_front_ABC.png` | Frente de Pareto por sistema (4 pesos) | A: 37/29/24 reglas; B: 103/46; C: 83 reglas con `F1 0.9608` | 3.11 |

### Prioridad 2 — eficiencia, poda y evolución (5 figuras)

| # | Ruta | Qué muestra | Métrica real | Sección |
|---|---|---|---|---|
| F9 | `figures/final/final_f1_vs_params_log.png` | Macro F1 vs. parámetros entrenables (log10) | DT 34 params / 0.9812 vs GA+ANFIS C 12 664 params / 0.9506 | 3.10 |
| F10 | `figures/final/final_rule_pruning_heatmap_22xK.png` | Poda de reglas 22 cultivos × K prototipos (mapa unificado, sin 22 paneles) | Retención global por sistema A/B/C | 3.10 |
| F11 | `figures/final/final_rule_ablation_importance.png` | Ablación leave-one-rule-out | Reglas "Críticas" caen `ΔF1 ≈ 0.030` (p. ej. banana); resto `ΔF1 = 0.0000` (redundantes) | 3.10 |
| F12 | `figures/final/final_ga_convergence_multiseed.png` | Convergencia del GA (mejor fitness por generación) | Estabiliza en el valor anotado por la figura | 3.13 |
| F13 | `figures/final/final_learning_curves_base_vs_ga.png` | Curvas de aprendizaje base vs PyGAD | MLP Base `0.9542` vs GA+ANN `0.9809` (`ΔF1 = +0.0267`) | 3.13 |

### Prioridad 3 — explicabilidad y auditoría (5 figuras)

| # | Ruta | Qué muestra | Métrica real | Sección |
|---|---|---|---|---|
| F14 | `figures/final/final_comparativa_permutation_importance.png` | Importancia relativa de variables por familia | Ranking 7 variables, 3 familias | 3.13 / 4 |
| F15 | `figures/final/final_anfis_pygad_confusion_matrix.png` | Matriz de confusión 22×22 (GA+ANFIS B) | Aciertos en diagonal; pares confundidos en `results/final_pares_confundidos_test.csv` | 3.8 / 3.13 |
| F16 | `figures/final/final_aciertos_por_cultivo_fis_vs_anfis.png` | Recall por cultivo: FIS vs ANFIS vs GA+ANFIS | 22 cultivos; `pomegranate 1.0000` en las tres | 3.13 |
| F17 | `figures/final/final_falsas_alarmas_por_cultivo.png` | FP y precisión por cultivo (FIS B / ANFIS B / GA+ANFIS B) | Top FP: `maize→cotton (3)`, `rice↔jute (2+2)` | 3.13 |
| F18 | `figures/final/final_umbrales_comparativos_top_variables.png` | Umbrales lingüísticos físicos sin GA vs con GA | Sistema B, top variables | 3.8 |

### Prioridad 4 — contexto histórico (opcionales, 2 figuras)

| # | Ruta | Qué muestra | Sección |
|---|---|---|---|
| F19 | `figures/avance2/avance2_comparativa_consolidada.png` | Comparativa consolidada del Avance 2 (partición fija) | 3.2 |
| F20 | `figures/avance1/baseline_f1.png` | Macro F1 de los 5 modelos base | 3.4 |

---

## 3. Secuencia narrativa recomendada (10 figuras)

1. `eda_correlacion.png` — el problema tiene estructura (`P–K = 0.74`).
2. `eda_perfil_cultivos.png` — cada cultivo tiene una huella edafoclimática → las reglas son posibles.
3. `avance2_fis_kmeans_all_crops.png` — cómo nacen las MFs y las reglas (K-Means por cultivo).
4. `final_kfold_boxplot_f1.png` — **resultado central**: DT y GA+ANN empatan arriba.
5. `final_class_coverage_rice_jute.png` — el GA con cobertura rescata `rice` y `jute`.
6. `final_multimetric_tradeoff_ABC.png` — el costo en reglas/parámetros/latencia.
7. `final_pareto_front_ABC.png` — no hay dominancia: la elección es un compromiso.
8. `final_rule_pruning_heatmap_22xK.png` — la poda es selectiva, no uniforme.
9. `final_rule_ablation_importance.png` — unas pocas reglas sostienen el F1.
10. `final_anfis_pygad_confusion_matrix.png` — los errores restantes son pares agronómicamente vecinos.

`F11`/`F12` (convergencia y curvas) van a anexo o 3.13, no al hilo principal.

---

## 4. Descartadas, redundantes o solo-auditoría

| Figura | Motivo |
|---|---|
| `avance2/avance2_fis_kmeans_<cultivo>.png` (22) | Auditables una a una; saturan. Reemplazadas por `avance2_fis_kmeans_all_crops.png` (F3). |
| `figures/por_cultivo/<cultivo>/*.png` (66) | Material local de auditoría. No renderizar en la libreta ni en el reporte. |
| `avance2/avance2_fis_kmeans_rules_all_crops.png` | Útil en la libreta como respaldo; en el reporte F3 ya lo cubre. |
| `final/final_aciertos_cultivo.png` | Versión previa de F16 (sin desglose FIS vs ANFIS). |
| `final/final_confusion_matrix.png` | Versión previa de F15 (sin etiquetas de cultivo completas). |
| `final/final_falsas_alarmas.png` | Versión previa de F17. |
| `final/final_permutation_importance.png` | Versión de una sola familia; F14 es comparativa. |
| `final/final_umbrales_comparativos.png` | Versión completa pesada (1.97 MB); F18 es el recorte "top variables". |
| `avance1/fis_cm_sys_*`, `anfis_cm_sys_*`, `anfis_loss_sys_*`, `ga_cm_sys_B_*`, `ga_convergence_sys_B_*`, `ga_mfs_sys_B_*` | Legado del Avance 1, superado por las figuras finales K-Fold. |
| `avance1/mlp_confusion_matrix.png`, `mlp_loss_curve.png`, `mlp_shap_summary.png`, `pareto_front.png` | Legado; el MLP se reporta con `baseline_f1.png` y F13. |
| `avance2/avance2_fis_cm_sys_*`, `avance2_anfis_cm_sys_*`, `avance2_mlp_cm.png` | 3 matrices de confusión 22×22 del Avance 2; F15 es la definitiva. |
| `avance2/avance2_ann_tuning.png`, `ann_accuracy_vs_params.png`, `ann_best_learning_curves.png` | Detalle de búsqueda de arquitectura; va a anexo si se pide. |

Las 5 figuras remanentes de `figures/final/` (`final_aciertos_cultivo`, `final_confusion_matrix`,
`final_falsas_alarmas`, `final_permutation_importance`, `final_umbrales_comparativos`) **no están
referenciadas en ningún `.py` ni en la libreta**: son residuos de iteraciones previas y no deben citarse.

---

## 5. Bloqueos detectados en `Reporte Tecnico Final.md` (corregir antes de publicar)

1. **19 rutas de imagen rotas.** El reporte cita `figures/avance2_*.png` en la raíz, pero los
   archivos viven en `figures/avance2/avance2_*.png`. Además `figures/avance2_fis_mfs_B_7variables.png`
   no existe; el equivalente real es `figures/avance2/avance2_fis_mfs_sys_B.png`.
   Verificación: `51` rutas citadas, solo `32` existen.
2. **Secciones duplicadas.** `3.6 Sistema Difuso Puro` aparece dos veces (líneas 377 y 391) y
   `3.10`–`3.13` aparecen dos veces (443–512 y 514–571). Falta `3.5`.
3. **Modo de ejecución.** Los artefactos vigentes son `standard`
   (`results/final_runs_final_standard.json`): `n_splits=5`, `seeds=[10]`, `pop=15/gen=15`,
   `pop_ann=12/gen_ann=10` → `5` corridas por modelo. El texto del reporte afirma
   `5 semillas × 5 folds = 25 corridas`, `pop=30`, `gen=50` (modo `full`), que **no** es lo que
   respalda las cifras actuales.
4. **Consecuencia de (3) en los captions.** `final_ga_convergence_multiseed.png` y el subtítulo
   "una línea por semilla" asumen varias semillas; con `seeds=[10]` hay una sola. Renombrar el
   caption a "convergencia del GA (semilla 10)" o ejecutar `RUN_MODE="full"` antes de publicar.
5. **Peso.** `final_umbrales_comparativos_top_variables.png` pesa 1.88 MB y mide 4170×3039;
   conviene exportarla a ~1600 px de ancho para el reporte.

---

## 6. Referencias rápidas para el agente redactor

- Tabla maestra: `results/final_summary_mean_std.csv` (columnas `*_mean`, `*_std`, `Accuracy_mu_sigma`).
- Cobertura por cultivo: `results/final_class_coverage_report.csv`.
- Comparativa base vs GA: `results/final_comparacion_directa_base_vs_ga.csv`.
- Tests: `results/final_statistical_tests.csv` (Wilcoxon `p=0.0625` en 6 de 7 pares; Friedman `p=0.000383`).
- Pareto: `results/final_pareto_front.csv`.
- Ablación: `results/final_rule_ablation_report.csv` (`impact_category`, `delta_f1`).
- Pares confundidos: `results/final_pares_confundidos_test.csv`.
- Reglas optimizadas legibles: `results/final_anexo_reglas_optimizadas_ABC.txt`.
