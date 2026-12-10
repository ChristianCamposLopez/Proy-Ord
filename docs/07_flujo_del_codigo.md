# 07. Flujo del Código, Pipeline y Comandos Manuales

Este documento muestra el pipeline completo de extremo a extremo, el flujo detallado por bloques, el mapa de dependencias entre archivos, los archivos generados en disco y la guía de ejecución manual con `uv`.

No se asume conocimiento previo.

---

## 1. Diagrama completo del pipeline (Entrada → Proceso → Salida)

Los datos viajan desde el archivo original hasta los resultados finales siguiendo esta ruta:

```text
  [data/Crop_recommendation.csv — 2,200 parcelas reales]
                            │
                            ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ ESTACION 1: data_loader.py                                  │
  │ - Lee el CSV y divide 60/20/20 (Train/Val/Test, SEED=42)   │
  │ - Opcional: escala con MinMaxScaler solo para MLP           │
  │ - FIS y ANFIS usan unidades físicas reales                  │
  └─────────────────────────────────────────────────────────────┘
                            │
        ┌───────────────────┴───────────────────┐
        ▼                                       ▼
  ESTACION 2                              ESTACION 3
  Modelos base                             Traductor difuso inicial
  (mlp_standalone.py)                      (fis_sugeno.py + kmeans_rules.py)
  - CropMLP (7→64→32→22)                   - K-Means por cultivo
  - 30 épocas + SHAP                       - 66 / 110 / 154 reglas
  - Test: F1 0.9587                        - Test: F1 0.6372 / 0.9214 / 0.9442
        │                                       │
        │                                       ▼
        │                              ESTACION 4
        │                              Cerebro híbrido (anfis_pytorch.py)
        │                              - ANFISNetwork 5 capas
        │                              - Entrenamiento Adam 30 épocas
        │                              - Test: F1 0.9018 / 0.9840 / 0.9682
        │                                       │
        │                                       ▼
        │                              ESTACION 5
        │                              Poda evolutiva (ga_optimizer.py)
        │                              - PyGAD, 3 bloques de cromosoma
        │                              - Fitness en Validation (no Test)
        │                              - 6 épocas rápido, 30 épocas final
        │                              - Test: ~0.9615 (modo rápido de src/ con 45 reglas); en la libreta final (Avance 2): 43 reglas de 110, F1 0.9703
        │                                       │
        │                                       ▼
        │                              ESTACION 6
        │                              Explicabilidad (explainability.py)
        │                              - Curvas de convergencia
        │                              - MFs antes/despues
        │                              - Reglas legibles en texto
        │                              - Frente de Pareto
        │                                       │
        └───────────────────────┬───────────────┘
                                ▼
                      ESTACION 7 (Avance 2 consolidado)
                      02_avance2_mlp_fis_anfis.ipynb (libreta autocontenida)
                      - Embebe todo el código de src/ sin imports de src.*
                      - Ejecuta MLP, FIS Puro, ANFIS sin GA y PyGAD de principio a fin
                      - Incluye Sección 5 (GA), Sección 6 (tabla) y Sección 7 (auditoría)
                      - Guarda resultados en results/avance2_*.csv y json
                      - Guarda 53 figuras en figures/avance2/avance2_*.png
                                │
                                ▼
                      [results/ + figures/avance1/ + figures/avance2/]
                      Métricas JSON/CSV, reglas TXT, gráficas PNG
```

---

## 2. Flujo detallado etapa por etapa

### Fase 1: EDA y modelos base (ya completada)

- **Archivo:** `01_entrega1_EDA_modelos_base.ipynb`
- **Contenido:** Análisis exploratorio de datos, universos U, modelos base (Árbol de Decisión 34 hojas F1=0.9862, Random Forest F1=0.9977).
- **Estado:** Completa.

### Bloque 1: `data_loader.py` + MLP + SHAP

1. Ejecutar `src/data_loader.py` para verificar particiones (1,320 / 440 / 440, 22 clases).
2. Ejecutar `src/mlp_standalone.py`:
   - Entrena CropMLP 30 épocas con Adam lr=0.001, batch=32.
   - Evalúa en Test: Accuracy 0.9591, Macro F1 0.9587, 3,318 parámetros.
   - Genera `results/mlp_metrics.json`, `figures/avance1/mlp_loss_curve.png`, `figures/avance1/mlp_confusion_matrix.png`, `results/mlp_shap_importance.csv`, `figures/avance1/mlp_shap_summary.png`.
3. SHAP identifica P, N y humidity como las 3 variables más importantes.

### Bloque 2: FIS Puro + ANFIS sin GA

1. Ejecutar `src/fis_sugeno.py`:
   - Construye sistemas A (66 reglas), B (110 reglas), C (154 reglas) con K-Means por cultivo sobre Train.
   - Evalúa en Test sin entrenamiento.
   - Genera `results/fis_metrics.json`, `figures/avance1/fis_cm_sys_{A,B,C}.png`.
   - En la libreta, la sección 3.0 genera una figura por cultivo para los 22 cultivos (`avance2_fis_kmeans_<cultivo>.png`) y dos vistas generales (`avance2_fis_kmeans_all_crops.png` con la proyección K-Means y `avance2_fis_kmeans_rules_all_crops.png` con la matriz de términos); cada figura individual combina la dispersión PCA de K-Means con la tabla de términos. Además genera `avance2_fis_rule_base.png` y `avance2_fis_rule_terms.png`, y exporta `results/avance2_fis_centroids_B.csv` con los 110 centroides y sus reglas.
2. Ejecutar `src/anfis_pytorch.py`:
   - Entrena ANFIS 30 épocas con Adam lr=0.01.
   - Evalúa en Test. Mejor resultado: Sistema B con F1 0.9840, 110 reglas, 19,430 parámetros.
   - Genera `results/anfis_no_ga_metrics.json`, `figures/avance1/anfis_loss_sys_{A,B,C}.png`, `figures/avance1/anfis_cm_sys_{A,B,C}.png`.

### Bloque 3: PyGAD + reentrenamiento + evaluación en Test

1. Ejecutar `src/ga_optimizer.py`:
   - Modo rápido: `uv run python -m src.ga_optimizer --quick`
     - Sistema B, 1 semilla (10), pop=15, gen=15.
     - Resultado: 45 reglas activas de 110 (reducción 59.09%), F1 0.9615, 7,990 parámetros, 110.78 s. En la libreta final (Avance 2): 43 reglas de 110, F1 0.9703, 7,638 parámetros.
   - Modo completo: 5 semillas {10,20,30,40,50}, pop=30, gen=50, barrido de pesos Pareto.
   - Cada individuo se entrena 6 épocas rápidas en Train, fitness en Validation.
   - Mejor cromosoma se reentrena 30 épocas completas y se evalúa una sola vez en Test.
   - Genera `results/ga_results_*.json`, `results/ga_summary_*.json`, `figures/avance1/ga_convergence_*.png`, `figures/avance1/ga_mfs_*.png`, `figures/avance1/ga_cm_*.png`, `results/extracted_rules_*.txt`.

### Bloque 4: Barrido de 5 semillas, Frente de Pareto y .ipynb final

1. Ejecutar `src/explainability.py`:
   - `uv run python -m src.explainability`
   - Agrega todos los resultados y genera `figures/avance1/pareto_front.png`.
2. Construir el notebook final `.ipynb` ejecutable con todos los resultados consolidados (μ ± σ).

---

## 3. Mapa de dependencias entre archivos

```
data_loader.py
  └── (sin dependencias internas de src/) → usado por todos los demás

mlp_standalone.py
  └── data_loader.py (FEATURE_COLS, PROJECT_ROOT, load_data)

fis_sugeno.py
  └── data_loader.py (FEATURE_COLS, PROJECT_ROOT, SEED, UNIVERSES, load_data)

kmeans_rules.py
  ├── data_loader.py (FEATURE_COLS, PROJECT_ROOT, SEED)
  └── fis_sugeno.py (cluster_crop_centroids)

anfis_pytorch.py
  ├── data_loader.py (FEATURE_COLS, PROJECT_ROOT, SEED, load_data)
  └── fis_sugeno.py (SYSTEM_CONFIGS, build_uniform_mfs, generate_rules_by_clustering, get_universe_bounds)

ga_optimizer.py
  ├── anfis_pytorch.py (ANFISNetwork, train_anfis)
  ├── data_loader.py (FEATURE_COLS, PROJECT_ROOT, load_data)
  ├── explainability.py (build_pareto_from_results, extract_readable_rules, plot_ga_convergence, plot_mfs_before_after)
  └── fis_sugeno.py (SYSTEM_CONFIGS, build_uniform_mfs, generate_rules_by_clustering, get_universe_bounds)

explainability.py
  ├── data_loader.py (FEATURE_COLS, PROJECT_ROOT, UNIVERSES)
  └── fis_sugeno.py (SYSTEM_CONFIGS)

__init__.py
  └── (vacío, solo hace a src un paquete importable)
```

**Flujo de dependencias principal:**
```
data_loader.py → fis_sugeno.py → anfis_pytorch.py → ga_optimizer.py → explainability.py
                                   └─────────────────────────────────→ explainability.py
mlp_standalone.py ────────────────────────────────────────────────→ (independiente, usa solo data_loader)
```

---

## 4. Archivos generados en disco

### Carpeta `results/`

| Archivo | Generado por | Contenido |
|---------|--------------|-----------|
| `mlp_metrics.json` | `mlp_standalone.py` | Métricas del MLP (Accuracy, F1, parámetros, tiempos) |
| `mlp_shap_importance.csv` | `mlp_standalone.py` | Importancia SHAP por variable |
| `fis_metrics.csv` / `fis_metrics.json` | `fis_sugeno.py` | Métricas FIS Puro A, B, C |
| `anfis_no_ga_metrics.csv` / `anfis_no_ga_metrics.json` | `anfis_pytorch.py` | Métricas ANFIS sin GA A, B, C |
| `ga_results_*.json` / `ga_results_*.csv` | `ga_optimizer.py` | Resultados detallados por corrida GA |
| `ga_summary_*.json` | `ga_optimizer.py` | Resumen μ ± σ agrupado por sistema y pesos |
| `extracted_rules_*.txt` | `ga_optimizer.py` → `explainability.py` | Reglas difusas legibles por cultivo |
| `baseline_metrics.csv` | Fase 1 (notebook) | Métricas modelos base |
| `baseline_cv.csv` | Fase 1 (notebook) | Validación cruzada base |
| `baseline_permutation_importance.csv` | Fase 1 (notebook) | Importancia por permutación |
| `estadisticas_descriptivas.csv` | Fase 1 (notebook) | Estadísticas del dataset |
| `avance2_mlp_metrics.json` | `02_avance2_mlp_fis_anfis.ipynb` | Métricas del MLP en la libreta autocontenida |
| `avance2_mlp_shap_importance.csv` | `02_avance2_mlp_fis_anfis.ipynb` | Importancia SHAP por variable en la libreta |
| `avance2_mlp_tuning.csv` | `02_avance2_mlp_fis_anfis.ipynb` | Comparativa oficial de 7 ANN; Test solo para la variante seleccionada por Validation |
| `avance2_mlp_tuning_exploratorio.csv` | `02_avance2_mlp_fis_anfis.ipynb` | Test descriptivo de las 7 ANN (no se usa para seleccionar) |
| `avance2_fis_metrics.csv` | `02_avance2_mlp_fis_anfis.ipynb` | Métricas FIS Puro A, B, C en la libreta |
| `avance2_fis_centroids_B.csv` | `02_avance2_mlp_fis_anfis.ipynb` | 110 centroides K-Means del Sistema B con valores físicos, términos y regla completa |
| `avance2_anfis_metrics.csv` | `02_avance2_mlp_fis_anfis.ipynb` | Métricas ANFIS sin GA A, B, C en la libreta |
| `avance2_ga_metrics.json` | `02_avance2_mlp_fis_anfis.ipynb` | Métricas de la corrida PyGAD y del reentrenamiento final |
| `avance2_ga_state.npz` | `02_avance2_mlp_fis_anfis.ipynb` | Mejor cromosoma persistido para reutilizar PyGAD sin repetir la búsqueda |
| `avance2_consolidado.csv` | `02_avance2_mlp_fis_anfis.ipynb` | Tabla comparativa consolidada de todos los modelos |
| `avance2_auditoria_sobreajuste.csv` | `02_avance2_mlp_fis_anfis.ipynb` | F1 Train vs Validation y brecha por sistema A, B, C |

### Carpeta `figures/avance1/` (Avance 1)

| Archivo | Generado por | Contenido |
|---------|--------------|-----------|
| `mlp_loss_curve.png` | `mlp_standalone.py` | Curva de pérdida Train/Val (30 épocas) |
| `mlp_confusion_matrix.png` | `mlp_standalone.py` | Matriz de confusión Test MLP |
| `mlp_shap_summary.png` | `mlp_standalone.py` | Importancia global SHAP MLP |
| `fis_cm_sys_{A,B,C}.png` | `fis_sugeno.py` | Matriz de confusión FIS Puro |
| `anfis_loss_sys_{A,B,C}.png` | `anfis_pytorch.py` | Curva de pérdida ANFIS sin GA |
| `anfis_cm_sys_{A,B,C}.png` | `anfis_pytorch.py` | Matriz de confusión ANFIS sin GA |
| `ga_convergence_*.png` | `ga_optimizer.py` → `explainability.py` | Curva de convergencia PyGAD |
| `ga_mfs_*.png` | `ga_optimizer.py` → `explainability.py` | MFs antes vs después de GA |
| `ga_cm_*.png` | `ga_optimizer.py` | Matriz de confusión ANFIS + PyGAD |
| `pareto_front.png` | `explainability.py` | Frente de Pareto (F1 vs Reglas activas) |
| `baseline_confusion_rf.png`, `baseline_f1.png`, `baseline_perm_importance.png` | Fase 1 | Gráficas modelos base |
| `eda_*.png` | Fase 1 | Gráficas EDA |

### Carpeta `figures/avance2/` (Avance 2)

| Archivo | Generado por | Contenido |
|---------|--------------|-----------|
| `avance2_mlp_curvas.png` | `02_avance2_mlp_fis_anfis.ipynb` | Pérdida y Macro F1 del MLP por época (Train sin dropout vs Validation) |
| `avance2_mlp_learning_curves.png` | `02_avance2_mlp_fis_anfis.ipynb` | Curvas de aprendizaje MLP Base: pérdida, accuracy y Macro F1 (Train sin dropout vs Validation) |
| `avance2_mlp_cm.png` | `02_avance2_mlp_fis_anfis.ipynb` | Matriz de confusión Test MLP |
| `avance2_mlp_shap.png` | `02_avance2_mlp_fis_anfis.ipynb` | Importancia global SHAP MLP |
| `avance2_ann_tuning.png` | `02_avance2_mlp_fis_anfis.ipynb` | Curvas de Validation y desempeño de las 7 ANN |
| `avance2_ann_best_learning_curves.png` | `02_avance2_mlp_fis_anfis.ipynb` | Curvas de aprendizaje de ANN-3 (Train sin dropout vs Validation) |
| `avance2_ann_accuracy_vs_params.png` | `02_avance2_mlp_fis_anfis.ipynb` | Accuracy/F1 vs parámetros y F1 vs tiempo de entrenamiento |
| `avance2_ann_vs_base.png` | `02_avance2_mlp_fis_anfis.ipynb` | Mejora de cada variante frente a la MLP Base (puntos porcentuales) y costo en parámetros |
| `avance2_ann_optimizada_cm.png` | `02_avance2_mlp_fis_anfis.ipynb` | Matriz de confusión Test de la MLP Optimizada |
| `avance2_fis_mfs_sys_{A,B,C}.png` | `02_avance2_mlp_fis_anfis.ipynb` | Funciones de membresía iniciales FIS Puro |
| `avance2_fis_cm_sys_{A,B,C}.png` | `02_avance2_mlp_fis_anfis.ipynb` | Matriz de confusión Test FIS Puro |
| `avance2_fis_kmeans_<cultivo>.png` | `02_avance2_mlp_fis_anfis.ipynb` | Dispersión PCA de K-Means (parcelas + centroides ★) y tabla 5×7 de términos (22 archivos, uno por cultivo) |
| `avance2_fis_kmeans_all_crops.png` | `02_avance2_mlp_fis_anfis.ipynb` | Vista general: proyección K-Means de los 22 cultivos en una sola imagen |
| `avance2_fis_kmeans_rules_all_crops.png` | `02_avance2_mlp_fis_anfis.ipynb` | Vista general: matriz de términos (reglas) de los 22 cultivos |
| `avance2_fis_rule_base.png` | `02_avance2_mlp_fis_anfis.ipynb` | Base completa de 110 reglas del Sistema B |
| `avance2_fis_rule_terms.png` | `02_avance2_mlp_fis_anfis.ipynb` | Frecuencia de términos lingüísticos por variable |
| `avance2_anfis_mfs_{A,B,C}.png` | `02_avance2_mlp_fis_anfis.ipynb` | MFs antes y después de Adam (ANFIS) |
| `avance2_anfis_cm_sys_{A,B,C}.png` | `02_avance2_mlp_fis_anfis.ipynb` | Matriz de confusión Test ANFIS sin GA |
| `avance2_anfis_learning_curves.png` | `02_avance2_mlp_fis_anfis.ipynb` | Pérdida y F1 de ANFIS por época (A, B, C) |
| `avance2_ga_convergence.png` | `02_avance2_mlp_fis_anfis.ipynb` | Mejor fitness y fitness medio por generación (PyGAD) |
| `avance2_ga_mfs.png` | `02_avance2_mlp_fis_anfis.ipynb` | Campanas antes vs después de PyGAD (Sistema B) |
| `avance2_comparativa_consolidada.png` | `02_avance2_mlp_fis_anfis.ipynb` | Barra comparativa de F1, Accuracy, Reglas y Parámetros |
| `avance2_auditoria.png` | `02_avance2_mlp_fis_anfis.ipynb` | Recall por cultivo y F1 de Validación por época |

### Carpeta `data/`

| Archivo | Descripción |
|---------|-------------|
| `Crop_recommendation.csv` | Dataset original 2,200 registros |
| `train.csv` | Partición Train (1,320) |
| `val.csv` | Partición Validation (440) |
| `test.csv` | Partición Test (440) |

---

## 5. Guía de ejecución y reanudación manual con `uv`

Todos los comandos se ejecutan desde la raíz del proyecto (`/home/m4r10/Documents/Proy-Ord`).

### Paso 0: Instalar o sincronizar el entorno

```bash
uv sync
```

### Paso 1: Verificar partición de datos

```bash
uv run python -m src.data_loader
```

Salida esperada: formas (1320, 7), (440, 7), (440, 7), 22 clases, y "data_loader.py self-test PASSED."

### Paso 2: Ejecutar línea de base MLP

```bash
uv run python -m src.mlp_standalone
```

Genera métricas y gráficas del MLP en `results/` y `figures/avance1/`.

### Paso 3: Ejecutar FIS Puro

```bash
uv run python -m src.fis_sugeno
```

Genera métricas y matrices de confusión para sistemas A, B y C.

### Paso 3b: Regenerar el origen de las reglas (K-Means por cultivo)

```bash
uv run python -m src.kmeans_rules
```

Exporta `results/avance2_fis_centroids_B.csv` y genera las 22 figuras de los cultivos (dispersión K-Means + tabla de términos) más las dos vistas generales (K-Means y reglas) en `figures/avance2/`.

### Paso 4: Ejecutar ANFIS sin GA

```bash
uv run python -m src.anfis_pytorch
```

Entrena y evalúa ANFIS para los 3 sistemas.

### Paso 5: Ejecutar optimizador genético

**Modo rápido (prueba de humo, ~111 s):**

```bash
uv run python -m src.ga_optimizer --quick
```

**Modo completo (5 semillas, 3 sistemas, barrido de Pareto):**

```bash
uv run python -m src.ga_optimizer --systems A B C --seeds 10 20 30 40 50 --pop 30 --gen 50 --pareto-weights 0.75,0.15,0.10
```

### Paso 6: Regenerar Frente de Pareto y gráficas XAI

```bash
uv run python -m src.explainability
```

Agrega todos los resultados guardados y genera `figures/avance1/pareto_front.png`.

---

## 6. Reglas críticas de aislamiento de Test

1. **Test nunca se usa durante el entrenamiento.** Solo se usa una vez al final, con el mejor modelo ya definido.
2. **El fitness de PyGAD se calcula exclusivamente en Validation.** Nunca en Test.
3. **El escalador MinMaxScaler se ajusta solo sobre Train.** Se aplica a Validation y Test sin recalcular.
4. **La extracción de reglas legibles usa Validation como referencia.** Nunca Test (para evitar fuga de datos).

**Pregunta de reflexión:** ¿Qué pasaría si se usara Test para elegir el mejor peso del fitness en el barrido de Pareto? El resultado sería optimista y no se generalizaría a parcelas nuevas.

---

## 7. Ejecución y validación de la libreta autocontenida del Avance 2

La libreta `02_avance2_mlp_fis_anfis.ipynb` está en la raíz del proyecto y es autocontenida: embebe las definiciones de `load_data`, `CropMLP`, `PureSugenoFIS`, `ANFISNetwork`, `build_uniform_mfs`, `cluster_crop_centroids`, `generate_rules_by_clustering`, `extract_crop_centroids`, `train_anfis` y todas las funciones de gráfica, sin importar nada de `src.*`.

### Paso 7.1: Ejecutar la libreta completa desde terminal

```bash
uv run jupyter nbconvert --to notebook --execute --inplace 02_avance2_mlp_fis_anfis.ipynb
```

**Entrada:** la libreta con celdas de código sin ejecutar y los datos en `data/`.
**Proceso:** nbconvert ejecuta cada celda de arriba a abajo, carga o genera las particiones 60/20/20, entrena la MLP Base y seis variantes ANN (selección solo por Validation), construye y evalúa los FIS Puro A/B/C, entrena los ANFIS sin GA A/B/C 30 épocas cada uno, ejecuta PyGAD sobre el Sistema B (15 individuos, 15 generaciones, fitness solo en Validation) o reutiliza `results/avance2_ga_state.npz` si ya existe, reentrena el mejor cromosoma 30 épocas, ejecuta la auditoría de integridad (Sección 7) y genera todas las figuras.
**Salida:** la misma libreta con salidas y figuras embebidas, más los archivos `results/avance2_*.csv`, `results/avance2_*.json`, `results/avance2_ga_state.npz`, `results/avance2_extracted_rules_B.txt` y 53 figuras en `figures/avance2/avance2_*.png`.

### Paso 7.2: Verificar que todas las celdas corrieron sin errores

Después de ejecutar, abrir la libreta y confirmar que:
- Ninguna celda tiene etiqueta de error rojo.
- Los contadores de ejecución (`[1]`, `[2]`, ...) aparecen en orden en las celdas de código.
- Hay 53 figuras en `figures/avance2/` con el prefijo `avance2_`.
- Hay 12 archivos en `results/` con el prefijo `avance2_` (incluye la tabla exploratoria `avance2_mlp_tuning_exploratorio.csv` y la tabla de centroides `avance2_fis_centroids_B.csv`).

### Paso 7.3: Requisitos de reproducción

- **SEED fijo:** 42 para particiones y entrenamientos.
- **Partición fija:** 60/20/20 estratificada, archivos `train.csv`, `val.csv`, `test.csv` en `data/`.
- **No imports de `src.*`:** la libreta es autocontenida.
- **Test aislado:** nunca se usa durante el entrenamiento ni la auditoría, solo al final para reportar.

---

## 8. Pipeline de la entrega final (Bloque 4)

El Bloque 4 no reutiliza el `60/20/20` fijo del Avance 2: aplica un K-Fold
estratificado externo de 5 folds. En cada fold, el 80 % de desarrollo se parte
otra vez 75/25, de modo que el modelo ve `1,320` parcelas de Train interno,
`440` de Validation y `440` de Test que no toca hasta el final.

### 8.0 Qué es la cobertura por cultivo

Cada cultivo aporta sus propias reglas difusas. El GA apaga reglas para reducir
complejidad; la cobertura exige que cada uno de los 22 cultivos conserve al menos
una regla activa. `uncovered_classes` cuenta los cultivos que se quedaron a cero.
El fitness resta `5.0 * uncovered_classes` y `repair_full_class_coverage` reactiva
la regla de mayor prioridad de cada cultivo vacío. Sin esa garantía el modelo puede
seguir acertando por reglas de otros cultivos, pero deja de tener una explicación
propia para la clase afectada.

### 8.1 Orquestador y modos

| Modo | Folds | Semillas | GA+ANN (pop/gen) | GA+FIS (pop/gen) | GA+ANFIS (pop/gen) | Uso |
|---|---|---|---|---|---|---|
| `fast` | 5 | 1 | 8/8 | 12/10 | 6/6 | prueba de humo |
| `standard` | 5 | 1 | 12/10 | 15/15 | 15/15 | cuaderno `03` |
| `full` | 5 | 5 | 30/50 | 30/50 | 30/50 | presupuesto oficial |

```bash
uv run python run_final_experiments.py --mode standard --tag final_standard
uv run python run_final_experiments.py --mode full --tag full
```

Los tres modos comparten el mismo protocolo; solo cambia el presupuesto
evolutivo. El checkpoint `results/final_runs_<tag>.json` permite reanudar sin
repetir modelos ya completados.

### 8.2 Mapa de dependencias nuevas

```text
coverage.py
  └── (sin dependencias internas)

final_experiments.py
  ├── data_loader.py (FoldSplit, make_stratified_folds)
  ├── coverage.py (active_rules_per_class, repair_full_class_coverage, uncovered_classes)
  ├── fis_sugeno.py (SYSTEM_CONFIGS, PureSugenoFIS, build_uniform_mfs, generate_rules_with_weights)
  ├── ga_optimizer.py (ChromosomeCodec, build_ga_anfis_model, repair_monotonic_centers)
  ├── mlp_standalone.py (FlexibleANN, CropMLP, train_classifier, predict_classifier)
  ├── anfis_pytorch.py (ANFISNetwork, train_anfis)
  └── final_figures.py (las cuatro figuras)

final_figures.py
  └── matplotlib + pandas (sin dependencias de src/)

run_final_experiments.py
  └── final_experiments.py (CLI, presets y checkpoints)
```

### 8.3 Artefactos de la entrega final

| Archivo | Contenido |
|---|---|
| `results/final_kfold_results_by_fold.csv` | Una fila por modelo, fold y semilla |
| `results/final_summary_mean_std.csv` | Media ± desviación por familia y sistema |
| `results/final_class_coverage_report.csv` | Reglas activas y F1 por cultivo |
| `results/final_pareto_front.csv` | Pesos, reglas activas, F1 de Validation/Test y marca de punto no dominado |
| `results/final_statistical_tests.csv` | Wilcoxon pareado y Friedman global |
| `results/final_runs_<tag>.json` | Checkpoint completo con historiales de fitness |
| `figures/final/final_kfold_boxplot_f1.png` | Distribución de Macro F1 por fold y semilla |
| `figures/final/final_pareto_front_ABC.png` | Frente de Pareto y cota del árbol de 34 hojas |
| `figures/final/final_class_coverage_rice_jute.png` | Cobertura antes/después y F1 de rice/jute |
| `figures/final/final_ga_convergence_multiseed.png` | Convergencia media ± 1 desviación |

### 8.4 Reglas de aislamiento que añade el Bloque 4

1. `assert_no_leakage` verifica en cada fold que Train, Validation y Test son disjuntos.
2. El `MinMaxScaler` y el K-Means de reglas se ajustan solo con Train interno.
3. El fitness de todos los GA se calcula solo en Validation.
4. El Test del fold se evalúa una única vez, después de reentrenar al mejor cromosoma.
5. El barrido Pareto se compara en Validation; el Test solo se reporta.

### 8.5 Cuaderno de la entrega final

```bash
uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 03_entrega_final_kfold_multiseed.ipynb
```

El cuaderno `03` importa los módulos de `src/` (a diferencia del `02`, que es
autocontenido), reutiliza el checkpoint `results/final_runs_final_standard.json`
y presenta las cuatro tareas con sus tablas y figuras.

---

El siguiente documento (`08_diccionario_analogias.md`) traduce cada concepto técnico a situaciones cotidianas. La decisión de mantener PyTorch/NumPy y no migrar a `scikit-fuzzy` se documenta en `docs/12_decision_skfuzzy_vs_pytorch.md`.
