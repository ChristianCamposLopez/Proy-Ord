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
  (mlp_standalone.py)                      (fis_sugeno.py)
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
        │                              - Test: F1 ~0.9615 (sistema B, --quick)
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
                      [results/ y figures/]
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
   - Genera `results/mlp_metrics.json`, `figures/mlp_loss_curve.png`, `figures/mlp_confusion_matrix.png`, `results/mlp_shap_importance.csv`, `figures/mlp_shap_summary.png`.
3. SHAP identifica P, N y humidity como las 3 variables más importantes.

### Bloque 2: FIS Puro + ANFIS sin GA

1. Ejecutar `src/fis_sugeno.py`:
   - Construye sistemas A (66 reglas), B (110 reglas), C (154 reglas).
   - Evalúa en Test sin entrenamiento.
   - Genera `results/fis_metrics.json`, `figures/fis_cm_sys_{A,B,C}.png`.
2. Ejecutar `src/anfis_pytorch.py`:
   - Entrena ANFIS 30 épocas con Adam lr=0.01.
   - Evalúa en Test. Mejor resultado: Sistema B con F1 0.9840, 110 reglas, 19,430 parámetros.
   - Genera `results/anfis_no_ga_metrics.json`, `figures/anfis_loss_sys_{A,B,C}.png`, `figures/anfis_cm_sys_{A,B,C}.png`.

### Bloque 3: PyGAD + reentrenamiento + evaluación en Test

1. Ejecutar `src/ga_optimizer.py`:
   - Modo rápido: `uv run python -m src.ga_optimizer --quick`
     - Sistema B, 1 semilla (10), pop=15, gen=15.
     - Resultado: 45 reglas activas de 110 (reducción 59.09%), F1 0.9615, 7,990 parámetros, 110.78 s.
   - Modo completo: 5 semillas {10,20,30,40,50}, pop=30, gen=50, barrido de pesos Pareto.
   - Cada individuo se entrena 6 épocas rápidas en Train, fitness en Validation.
   - Mejor cromosoma se reentrena 30 épocas completas y se evalúa una sola vez en Test.
   - Genera `results/ga_results_*.json`, `results/ga_summary_*.json`, `figures/ga_convergence_*.png`, `figures/ga_mfs_*.png`, `figures/ga_cm_*.png`, `results/extracted_rules_*.txt`.

### Bloque 4: Barrido de 5 semillas, Frente de Pareto y .ipynb final

1. Ejecutar `src/explainability.py`:
   - `uv run python -m src.explainability`
   - Agrega todos los resultados y genera `figures/pareto_front.png`.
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

### Carpeta `figures/`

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

Genera métricas y gráficas del MLP en `results/` y `figures/`.

### Paso 3: Ejecutar FIS Puro

```bash
uv run python -m src.fis_sugeno
```

Genera métricas y matrices de confusión para sistemas A, B y C.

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

Agrega todos los resultados guardados y genera `figures/pareto_front.png`.

---

## 6. Reglas críticas de aislamiento de Test

1. **Test nunca se usa durante el entrenamiento.** Solo se usa una vez al final, con el mejor modelo ya definido.
2. **El fitness de PyGAD se calcula exclusivamente en Validation.** Nunca en Test.
3. **El escalador MinMaxScaler se ajusta solo sobre Train.** Se aplica a Validation y Test sin recalcular.
4. **La extracción de reglas legibles usa Validation como referencia.** Nunca Test (para evitar fuga de datos).

**Pregunta de reflexión:** ¿Qué pasaría si se usara Test para elegir el mejor peso del fitness en el barrido de Pareto? El resultado sería optimista y no se generalizaría a parcelas nuevas.

---

El siguiente documento (`08_diccionario_analogias.md`) traduce cada concepto técnico a situaciones cotidianas.
