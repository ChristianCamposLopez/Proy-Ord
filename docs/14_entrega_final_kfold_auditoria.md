# 14. Entrega Final: K-Fold Estratificado, Cobertura Garantizada y Auditoría Post-hoc

Este documento cierra la documentación técnica y pedagógica de `docs/` para la **Entrega Final (Bloque 4)** del proyecto **"Sistema Híbrido Neuro-Difuso Evolutivo para la Recomendación Interpretable de Cultivos"**. Sigue la misma terminología y estilo accesible de `docs/01` a `docs/13` y verifica que todos los requerimientos de las Fases 1, 2 y 3 queden cubiertos en la libreta unificada `Proyecto_Final_Computacion_Flexible.ipynb`.

---

## 1. Alineación con la terminología oficial del proyecto

Para mantener coherencia con `docs/02_introduccion_logica_difusa_y_anfis.md`, `docs/09_metodologia_y_procedimiento.md` y `CONTEXT.md`:

| Término oficial | Significado en el proyecto | Qué se evita |
|---|---|---|
| **Inferencia Takagi-Sugeno / agregación ponderada** | Cada regla aporta puntajes numéricos por cultivo ponderados por $\bar{w}_r$ y convertidos a probabilidades con `Softmax`. | *Desfuzzificación* (propia de Mamdani, no de Sugeno). |
| **Universos físicos fijos ($U$)** | Rangos agronómicos reales (`kg/ha`, `°C`, `%`, `pH`, `mm`) que nunca cambian durante la evolución. | Escalamiento dinámico o variables en $[0, 1]$ dentro del FIS/ANFIS. |
| **Cromosoma de 3 bloques (`GA+ANFIS`)** | $3$ hiperparámetros (`lr`, `batch_size`, `weight_decay`) $+$ $14\cdot M$ parámetros de MFs ($c_{ij}, \sigma_{ij}$) $+$ $R$ bits de poda $m_r \in \{0,1\}$ (A $= 111$, B $= 183$, C $= 255$ genes). | Describir el bloque de hiperparámetros como 7 genes. |
| **Compuerta de fidelidad histórica** | Verificación automática (`assert np.isclose(...)`) de que los modelos reconstruidos desde cromosomas persistidos reproducen `Accuracy` y `Macro F1` históricos en `X_test_fold` antes de auditar. | Auditar modelos reentrenados sin verificar que coinciden con la tabla maestra. |
| **Ordenamiento lingüístico *post-hoc*** | Para `ANFIS sin GA B` (donde `Adam` no impone orden en $c_k$), se ordenan los pares $(c_k, \sigma_k)$ por $c_k$ ascendente **solo en la capa de reporte** para asignar *Muy Bajo → Muy Alto* sin mutar los pesos del modelo. | Reordenar tensores dentro del modelo ya entrenado. |

---

## 2. Cómo cumple `Proyecto_Final_Computacion_Flexible.ipynb` las tres etapas

La libreta unificada integra las tres entregas en un flujo ejecutable de principio a fin (`0 errores`):

1. **Parte I — Entrega 1 (EDA y Modelos Base):**
   - Planteamiento del problema, objetivo general, objetivos específicos, justificación e hipótesis `H1`.
   - Revisión bibliográfica (8 referencias base) y descripción del dataset (`2,200` parcelas, `22` cultivos balanceados, `0` faltantes, `0` duplicados).
   - Validación de rangos observados frente a los universos físicos $U$, histogramas, correlaciones (`P–K`, $r=0.74$), perfiles por cultivo y análisis de atípicos reales.
   - Preprocesamiento justificado (`60/20/20`, `MinMaxScaler` solo para modelos sensibles a la escala).
   - 5 modelos base (Regresión Logística, Árbol de Decisión de 34 hojas, Random Forest, k-NN, SVM) con validación cruzada, matriz de confusión y *Permutation Importance*.
2. **Parte II — Avance 2 (Pilares independientes sobre partición fija):**
   - **Red Neuronal:** `CropMLP` base (`F1 = 0.9587`, `Acc = 0.9591`) + 6 variantes (`ANN-1` a `ANN-6`, ganadora `ANN-3` seleccionada solo en Validation con `F1 = 0.9863`, `Acc = 0.9864` en Test) + explicabilidad *post-hoc* con `SHAP DeepExplainer`.
   - **Sistema Difuso Puro (`PureSugenoFIS`):** granularidades A (`66`), B (`110`) y C (`154` reglas) obtenidas con K-Means por cultivo (documentado en `docs/13_origen_reglas_kmeans.md`), visualización de MFs y ejemplos de inferencia paso a paso.
   - **ANFIS sin GA (`ANFISNetwork`):** 5 capas diferenciables en PyTorch en espacio logarítmico (`Sistema B`: `F1 = 0.9840`, `Acc = 0.9841`).
   - **PyGAD preliminar:** poda del Sistema B a `43 / 110` reglas (`-60.91%`, `F1 = 0.9703`, `Acc = 0.9705`) + auditoría anti-fuga y de sobreajuste.
3. **Parte III — Entrega Final (Bloque 4 + Módulos 1–5 de Auditoría):**
   - **Tarea 1 (Cobertura por cultivo):** penalización $-\lambda_{\text{cov}} \cdot U_{\text{uncovered}}$ ($\lambda_{\text{cov}} = 5.0$) y reparación estricta `enforce_full_class_coverage=True` en `src/coverage.py` y `src/ga_optimizer.py`. Resuelve la pérdida de reglas en `rice` (`F1: 0.8000 → 0.9744`), `jute` (`0.7097 → 0.9756`) y `pomegranate` (`1.0000`), llevando `uncovered_classes` de `3` a `0` y elevando el Macro F1 global de `0.9720` a `0.9771`.
   - **Tarea 2 (K-Fold estratificado anti-fuga):** `StratifiedKFold(n_splits=5)` sobre las `2,200` parcelas con *inner split* (`1,320` Train / `440` Val / `440` Test por fold). Escaladores, K-Means, entrenamiento, `PyGAD` y ablación ven únicamente Train/Val; Test se consulta una vez por modelo.
   - **Tarea 3 (GA sobre las 3 familias):** `GA+ANN` (8 genes), `GA+FIS` ($14M+R$ genes sin gradiente) y `GA+ANFIS` en sistemas A ($111$), B ($183$) y C ($255$ genes), con caché de aptitud (`fitness_cache`), `gc.collect()` y exportación de cromosomas decodificados (`results/final_best_chromosomes.json`).
   - **Tarea 4 (Frente de Pareto y pruebas estadísticas):** barrido de pesos `(0.90,0.05,0.05)`, `(0.75,0.15,0.10)`, `(0.60,0.25,0.15)`, `(0.50,0.35,0.15)` frente a la cota del Árbol de Decisión (`34` hojas), más pruebas pareadas de Wilcoxon y prueba global de Friedman (`results/final_statistical_tests.csv`).
   - **Tarea 5 (Ablación *Leave-One-Rule-Out* y viabilidad):** supresión regla por regla estrictamente en Validation (`results/final_rule_ablation_report.csv`, `results/final_anexo_reglas_optimizadas_ABC.txt`), latencia en `ms/muestra` y memoria en `MB`.
   - **Módulos 1–5 de extensión (`src/master_table.py`, `src/final_audit.py`, `src/final_figures.py`, `src/final_crop_figures.py`):**
     1. **Tabla Maestra aditiva** con `Accuracy` verificada, `Macro F1`, `Reglas_Activas`, `Reduccion_Reglas_%`, `Parametros`, `uncovered_classes`, `Tiempo_Inferencia_ms`, `Memoria (MB)` y `Mejor (Semilla)`.
     2. **Permutation Importance comparativo** (`20` repeticiones) sobre los 5 modelos representativos (`Random Forest`, `GA+ANN`, `FIS Puro B`, `ANFIS sin GA B`, `GA+ANFIS B`).
     3. **Auditoría por cultivo**, pares confundidos y 2 casos de inferencia auditados (alta confianza y caso frontera, con membresías, top reglas disparadas y logits).
     4. **Umbrales lingüísticos físicos** ($c_k$, $\sigma_k$, intervalo $\mu \ge 0.5$ y cruces $x^*_{k,k+1}$) con ordenamiento *post-hoc* para `ANFIS sin GA B`.
     5. **Matriz de confusión $22 \times 22$** de `GA+ANFIS B` y análisis de falsas alarmas ($FP_c$, $FPR_c$, $\text{Precision}_c$).
     - Las `66` figuras individuales por cultivo se guardan en `figures/por_cultivo/<cultivo>/` (no se incrustan en los notebooks); en las libretas solo se muestran las `15` figuras unificadas de `figures/final/`.

---

## 3. Tabla Maestra de Resultados (5-Fold, modo `standard` con 30 épocas finales)

Todos los modelos neuronales y neuro-difusos del modo `standard` se entrenan durante **30 épocas completas** (`epochs_baseline=30`, `epochs_ann_final=30`, `epochs_anfis_final=30`) con `5` folds estratificados (`seed=10`):

| Familia | Sistema | Accuracy Test ($\mu \pm \sigma$) | Macro F1 Test ($\mu \pm \sigma$) | Reglas Activas | Reducción Reglas (%) | Parámetros (TP) | Sin cobertura | Inferencia (ms) | Memoria (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Decision Tree | — | 0.9813 ± 0.0049 | 0.9812 ± 0.0049 | 34.0 | 0.0 % | 34 | — | 0.0003 | 0.0052 |
| MLP Base | — | 0.9546 ± 0.0109 | 0.9542 ± 0.0110 | — | N/A | 3,318 | — | 0.0004 | 0.0152 |
| **GA+ANN** | — | **0.9809 ± 0.0040** | **0.9809 ± 0.0040** | — | N/A | 4,866.8 | — | 0.0006 | 0.0278 |
| FIS Puro | A | 0.6964 ± 0.0108 | 0.6635 ± 0.0116 | 66.0 | 0.0 % | 1,494 | 0 | 0.0030 | 1.2249 |
| FIS Puro | B | 0.9341 ± 0.0048 | 0.9331 ± 0.0050 | 110.0 | 0.0 % | 2,490 | 0 | 0.0044 | 2.0168 |
| FIS Puro | C | 0.9445 ± 0.0060 | 0.9442 ± 0.0061 | 154.0 | 0.0 % | 3,486 | 0 | 0.0066 | 2.8088 |
| GA+FIS | A | 0.6114 ± 0.0182 | 0.5700 ± 0.0235 | 33.0 | 50.0 % | 768.0 | 0 | 0.0013 | 0.6662 |
| GA+FIS | B | 0.8418 ± 0.0159 | 0.8368 ± 0.0165 | 69.0 | 37.3 % | 1,588.0 | 0 | 0.0029 | 0.8996 |
| GA+FIS | C | 0.8682 ± 0.0357 | 0.8634 ± 0.0381 | 71.2 | 53.8 % | 1,664.4 | 0 | 0.0032 | 1.3360 |
| ANFIS sin GA | A | 0.9186 ± 0.0129 | 0.9170 ± 0.0132 | 66.0 | 0.0 % | 11,658 | 0 | 0.0012 | 0.0506 |
| ANFIS sin GA | B | 0.9641 ± 0.0104 | 0.9638 ± 0.0106 | 110.0 | 0.0 % | 19,430 | 0 | 0.0015 | 0.0831 |
| ANFIS sin GA | C | 0.9705 ± 0.0032 | 0.9703 ± 0.0035 | 154.0 | 0.0 % | 27,202 | 0 | 0.0017 | 0.1156 |
| **GA+ANFIS** | **A** | **0.9659 ± 0.0078** | **0.9655 ± 0.0080** | **28.8** | **56.4 %** | **5,110.8** | **0** | **0.0008** | **0.0507** |
| **GA+ANFIS** | **B** | **0.9627 ± 0.0081** | **0.9625 ± 0.0078** | **44.2** | **59.8 %** | **7,849.2** | **0** | **0.0010** | **0.0831** |
| **GA+ANFIS** | **C** | 0.9509 ± 0.0135 | 0.9506 ± 0.0139 | 71.4 | 53.6 % | 12,664.4 | 0 | 0.0012 | 0.1156 |

**Hallazgo clave sobre `H1`:** en el Sistema B, `GA+ANFIS` reduce `59.82 %` las reglas activas (`110 → 44.2`) y `59.6 %` los parámetros (`19,430 → 7,849`) con una pérdida media de apenas `-0.14 pp` en Accuracy (`0.9641 → 0.9627`) y `-0.13 pp` en Macro F1 (`0.9638 → 0.9625`), con **0 clases sin cobertura** en todos los folds. En el Sistema A incluso **mejora** `+4.73 pp` en Accuracy (`0.9186 → 0.9659`) usando solo `28.8` reglas (menos que las `34` hojas del Árbol de Decisión).

---

## 4. Cómo ejecutar la corrida oficial `--mode full` (5 semillas, `pop=30`, `gen=50`)

El modo `standard` ya usa **30 épocas finales**, `5` folds y `1` semilla (`10`), con presupuesto evolutivo `pop=15, gen=15`. El modo oficial **`--mode full`** amplía a `5` semillas (`10, 20, 30, 40, 50`), `pop=30` individuos y `gen=50` generaciones (manteniendo `6` épocas rápidas por individuo y `30` épocas finales por ganador), con un tiempo estimado en CPU de **8 a 12 horas**.

El orquestador guarda cada modelo completado en `results/final_runs_full.json`, por lo que puede interrumpirse y reanudarse sin perder progreso:

```bash
# Corrida oficial completa (5 semillas x 5 folds, pop=30, gen=50, 30 épocas finales)
uv run python run_final_experiments.py --mode full --tag full

# Variante intermedia opcional (ej. 30 individuos x 30 generaciones en 5 semillas):
uv run python run_final_experiments.py --mode full --tag full --gen-anfis 30 --gen-fis 30 --gen-ann 30 --gen-pareto 30
```

Una vez concluida la corrida en terminal, basta cambiar `RUN_MODE = "full"` en `03_entrega_final_kfold_multiseed.ipynb` y `Proyecto_Final_Computacion_Flexible.ipynb` y reejecutar las libretas para actualizar todas las tablas, pruebas estadísticas (con `25` pares por modelo para Wilcoxon/Friedman) y gráficas unificadas.
