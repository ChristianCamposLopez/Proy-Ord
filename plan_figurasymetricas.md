# Especificación Técnica para Agente de IA — Implementación Final (Bloque 4)

## Rol y Contexto del Repositorio
Actúa como un **Ingeniero Senior de Machine Learning y Computación Flexible**. Tu objetivo es extender el repositorio actual del proyecto **"Sistema Híbrido Neuro-Difuso Evolutivo para la Recomendación Interpretable de Cultivos"** (basado en `02_avance2_mlp_fis_anfis.ipynb` y los módulos en `src/`) para resolver todas las limitaciones detectadas en el Avance 2, incorporar métricas avanzadas de eficiencia, ablación de reglas y evidencia visual de alto rigor académico, y completar los experimentos de la entrega final.

### Contexto Técnico Existente
* **Dataset:** `data/Crop_recommendation.csv` ($2{,}200$ parcelas reales, perfectamente balanceadas con $100$ muestras por cada una de las $22$ especies agrícolas, $7$ variables físico-climáticas: `N`, `P`, `K`, `temperature`, `humidity`, `ph`, `rainfall`).
* **Universos físicos fijos ($U$):**
  * `N` $\in [0, 140]\text{ kg/ha}$, `P` $\in [5, 145]\text{ kg/ha}$, `K` $\in [5, 205]\text{ kg/ha}$
  * `temperature` $\in [8.0, 45.0]\text{ }^\circ\text{C}$, `humidity` $\in [14.0, 100.0]\text{ \%}$, `ph` $\in [3.5, 10.0]$, `rainfall` $\in [20.0, 300.0]\text{ mm}$
* **Arquitectura actual en `src/`:**
  * `src/data_loader.py`: carga y partición de datos.
  * `src/mlp_standalone.py`: redes neuronales (`CropMLP`, `FlexibleANN`).
  * `src/fis_sugeno.py`: sistema difuso Takagi-Sugeno-Kang (`PureSugenoFIS`) con inicialización K-Means por cultivo en granularidades **A** ($3$ términos, $66$ reglas), **B** ($5$ términos, $110$ reglas) y **C** ($7$ términos, $154$ reglas).
  * `src/anfis_pytorch.py`: modelo neuro-difuso diferenciable en PyTorch en espacio logarítmico (`MulticlassANFIS`).
  * `src/ga_optimizer.py`: codificación cromosómica (`ChromosomeCodec`) y optimización con `PyGAD`.
  * `src/explainability.py`: SHAP, extracción de reglas legibles y gráficas (fondo limpio con paleta Gruvbox).

---

## Requerimientos de Implementación (5 Tareas Obligatorias)

### Tarea 1: Protección y Penalización de Cultivos sin Cobertura (Solución a `rice` y `jute`)
En el Avance 2, la poda agresiva de reglas en `PyGAD` dejó sin reglas activas a dos cultivos climáticamente muy cercanos (`rice` y `jute`), degradando su *recall* por clase.

1. **Mapeo Regla $\rightarrow$ Cultivo:**
   * Dado que las reglas iniciales se generan mediante K-Means por cultivo ($K$ prototipos por cada una de las $22$ especies), cada regla $r \in \{1, \dots, R\}$ tiene asociado un cultivo origen $c(r) \in \{0, \dots, 21\}$.
2. **Penalización en la Función de Aptitud (`fitness_func`):**
   * Calcula el número de reglas activas por clase:
     $$N_{\text{activas}}(c) = \sum_{r : c(r) = c} m_r, \quad \forall c \in \{0, \dots, 21\}$$
   * Define el número de cultivos sin cobertura:
     $$U_{\text{uncovered}} = \sum_{c=0}^{21} \mathbb{I}\left(N_{\text{activas}}(c) = 0\right)$$
   * Incorpora una penalización fuerte en la función de aptitud (además de la penalización por invalidez geométrica $P_{\text{invalid}}$):
     $$\text{fitness} = w_1 \cdot F1_{\text{val}} + w_2 \cdot \left(1 - \frac{R_{\text{activas}}}{R_{\text{totales}}}\right) + w_3 \cdot \left(1 - \frac{TP - TP_{\min}}{TP_{\max} - TP_{\min}}\right) - \lambda_{\text{cov}} \cdot U_{\text{uncovered}} - 100.0 \cdot P_{\text{invalid}}$$
     donde $\lambda_{\text{cov}} \ge 2.0$ (por ejemplo, $\lambda_{\text{cov}} = 5.0$) asegura que cualquier individuo que deje a `rice`, `jute` o cualquier otro cultivo con $0$ reglas sea estrictamente dominado por individuos con cobertura completa ($U_{\text{uncovered}} = 0$).
3. **Reparación Opcional / Modo Estricto:**
   * Implementa un parámetro booleano `enforce_full_class_coverage=True` en `ChromosomeCodec.repair()`: si $N_{\text{activas}}(c) = 0$ para algún cultivo $c$, reactiva automáticamente la regla prototipo con mayor peso/confianza de ese cultivo $c$ para garantizar matemáticamente $N_{\text{activas}}(c) \ge 1$ en todos los $22$ cultivos.
   * Reporta explícitamente en las métricas finales la columna `uncovered_classes` (debe ser `0`) y el *F1 por clase* específico de `rice` y `jute`.

---

### Tarea 2: Validación Cruzada Estratificada ($K$-Folds) Integrando los 3 Conjuntos
Sustituye la dependencia de una única partición estática por un esquema riguroso de **Validación Cruzada Estratificada de $K$ pliegues** ($K = 5$ por defecto, configurable):

1. **Unificación y Particionamiento (`src/data_loader.py`):**
   * Une los tres conjuntos previos (`train.csv`, `val.csv`, `test.csv`) o carga directamente `data/Crop_recommendation.csv` ($N = 2{,}200$ muestras, verificando `0` duplicados y $100$ muestras por clase).
   * Genera particiones mediante `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`.
2. **Protocolo Anti-Fuga de Datos dentro de cada Fold $k \in \{1, \dots, 5\}$:**
   * **Outer Split:** $80\%$ desarrollo ($1{,}760$ muestras) y $20\%$ prueba del fold (`X_test_fold`, $440$ muestras).
   * **Inner Split (dentro del $80\%$ de desarrollo):** divide estratificadamente en `X_train_inner` ($75\%$ del desarrollo $= 1{,}320$ muestras, $60\%$ del total) y `X_val_inner` ($25\%$ del desarrollo $= 440$ muestras, $20\%$ del total).
   * **Ajustes estrictamente en `X_train_inner`:**
     * `MinMaxScaler` (solo para modelos neuronales/clásicos) se ajusta con `.fit(X_train_inner)`.
     * Los centroides iniciales de K-Means para las reglas difusas se calculan **únicamente** sobre `X_train_inner`.
   * **Selección y Evolución en `X_val_inner`:**
     * La función de aptitud de `PyGAD` y el *early stopping* / *scheduler* usan exclusivamente `X_val_inner`.
   * **Evaluación Final del Fold en `X_test_fold`:**
     * Se evalúa una sola vez al finalizar el entrenamiento/evolución del fold.
3. **Reporte Estadístico Dual (`Mejor (Semilla)` y `Media` $\pm$ `DE`):**
   * Para cada modelo y experimento, calcula y reporta tanto el **mejor resultado absoluto (indicando la semilla ganadora)** como la **media $\pm$ desviación estándar ($\mu \pm \sigma$)** a través de los $K = 5$ folds y las $5$ semillas para:
     * `Fitness`, `Accuracy`, `Macro F1`, `Weighted F1`
     * `Reglas activas` (`Activas / Totales`), `% de retención` y `% de poda`
     * `Parámetros entrenables (TP)` y `Factor de compresión` ($TP_{\text{opt}} / TP_{\text{base}}$)
     * `Cultivos sin cobertura` (`uncovered_classes`)
     * `Tiempo de entrenamiento/evolución (s)`
     * `Tiempo promedio de inferencia (ms/muestra)` y `Uso de memoria del modelo (MB)`

---

### Tarea 3: Optimización Genética (`PyGAD`) para ANN, FIS y ANFIS/NFIS + Estabilidad Computacional
Para comprobar científicamente la arquitectura y el aporte de cada paradigma, implementa optimización evolutiva con `PyGAD` sobre **las tres familias de modelos**, incorporando optimizaciones de cómputo:

1. **Optimizaciones de Ejecución en `PyGAD` (`src/ga_optimizer.py`):**
   * **Caché de Fitness (`fitness_cache`):** Implementa un diccionario de caché indexado por el hash del vector cromosómico reparado/discretizado dentro de cada ejecución `(fold, seed)`. Si un individuo sobrevive por elitismo (`keep_elitism = 2`) o se repite tras mutación, reutiliza su aptitud sin reentrenar, registrando la tasa de aciertos de caché (`cache_hit_rate`).
   * **Gestión Activa de Memoria:** Ejecuta `gc.collect()` (y liberación de tensores/grafos) al finalizar la evaluación de cada candidato para garantizar estabilidad en campañas largas sin fuga de RAM.
   * **Decodificación Explícita del Mejor Cromosoma:** Exporta en JSON y CSV los hiperparámetros exactos decodificados del cromosoma ganador de cada familia (`lr`, `batch_size`, `L2`, arquitectura de capas, centros/anchos de MFs y máscara de reglas activas).

#### 3.1. `GA + ANN` (Neuroevolución / Optimización de Arquitectura e Hiperparámetros)
* **Objetivo:** Optimizar la arquitectura de `FlexibleANN` mediante `PyGAD` en lugar de búsqueda manual.
* **Cromosoma `ANN` ($8$ genes):**
  1. `num_layers` $\in \{1, 2, 3\}$
  2. `units_layer_1` $\in \{32, 64, 128, 256\}$
  3. `units_layer_2` $\in \{16, 32, 64, 128\}$
  4. `units_layer_3` $\in \{16, 32, 64\}$
  5. `activation` $\in \{\text{ReLU}, \text{LeakyReLU}, \text{GELU}\}$
  6. `use_batchnorm` $\in \{0, 1\}$
  7. `dropout_rate` $\in [0.0, 0.4]$
  8. `learning_rate` $\in [10^{-4}, 10^{-2}]$ (más `weight_decay` o `batch_size` $\in \{16, 32, 64\}$)
* **Aptitud (`fitness_ann`):** Pondera `Macro F1` en `X_val_inner` ($85\%$) y compacidad de parámetros ($15\%$). El ganador se entrena $30$ épocas completas y se evalúa en `X_test_fold`.

#### 3.2. `GA + FIS` (Sistema Difuso Sugeno Puro Optimizado Evolutivamente, sin Gradiente)
* **Objetivo:** Evaluar cuánto mejora un sistema difuso puro (`PureSugenoFIS`, sin retropropagación de gradiente en consecuentes/premisas) cuando `PyGAD` optimiza directamente sus funciones de membresía y poda sus reglas.
* **Cromosoma `FIS` ($14 \cdot M + R$ genes, donde $M \in \{3, 5, 7\}$ términos y $R \in \{66, 110, 154\}$ reglas):**
  * Bloque A ($14 \cdot M$ genes): centros $c_{ij} \in U_i$ y desviaciones $\sigma_{ij} > 0$ de las campanas Gaussianas.
  * Bloque B ($R$ genes binarios): máscara de activación de reglas $m_r \in \{0, 1\}$ con reparación monotónica y cobertura completa de las $22$ clases.
* **Aptitud (`fitness_fis`):** Evalúa inferencia directa sobre `X_val_inner` (sin entrenar con Adam), ponderando $75\%$ `Macro F1`, $15\%$ ahorro de reglas, $10\%$ ahorro de parámetros y penalización $\lambda_{\text{cov}} \cdot U_{\text{uncovered}}$.

#### 3.3. `GA + ANFIS / NFIS` (Sistemas A, B y C: $66$, $110$ y $154$ reglas)
* **Objetivo:** Escalar la optimización híbrida neuro-difusa (`MulticlassANFIS` + `PyGAD`) a las **tres granularidades**:
  * **Sistema A:** $3$ términos ($42$ genes MF $+ 3$ hiperparámetros $+ 66$ reglas $= 111$ genes).
  * **Sistema B:** $5$ términos ($70$ genes MF $+ 3$ hiperparámetros $+ 110$ reglas $= 183$ genes).
  * **Sistema C:** $7$ términos ($98$ genes MF $+ 3$ hiperparámetros $+ 154$ reglas $= 255$ genes).
* **Protocolo de dos etapas:** Evaluación rápida de candidatos ($6$ épocas en `X_train_inner` $\rightarrow$ fitness en `X_val_inner`) y entrenamiento completo ($30$ épocas) únicamente del mejor cromosoma antes de evaluar en `X_test_fold`.

---

### Tarea 4: Experimentos Multi-Semilla, Barrido Pareto y Pruebas Estadísticas
1. **Presupuesto Evolutivo Completo y Multi-Semilla:**
   * Configura las corridas finales con `sol_per_pop = 30` y `num_generations = 50` (manteniendo un flag `FAST_MODE` opcional para pruebas unitarias rápidas).
   * Ejecuta el pipeline con **5 semillas independientes:** `SEEDS = [10, 20, 30, 40, 50]`.
   * Genera tanto el reporte por semilla como el **consolidado global ($\mu \pm \sigma$ y mejor semilla)** cruzando folds y semillas.
2. **Frente de Pareto Multiobjetivo (`Macro F1` vs. `Reglas Activas` y `Parámetros`):**
   * Ejecuta un barrido de combinaciones de pesos $(w_1, w_2, w_3)$ en `Validation` (por ejemplo: `(0.90, 0.05, 0.05)`, `(0.75, 0.15, 0.10)`, `(0.60, 0.25, 0.15)`, `(0.50, 0.35, 0.15)`) para trazar la **Frontera de Pareto** no dominada y compararla contra la cota de interpretabilidad del Árbol de Decisión ($34$ hojas).
3. **Pruebas de Significancia Estadística:**
   * Aplica pruebas pareadas no paramétricas (**prueba de Wilcoxon** y **test de Friedman**) sobre los resultados de `Macro F1` y `Reglas Activas` entre:
     * `MLP Base` vs. `GA + ANN`
     * `FIS Puro` vs. `GA + FIS`
     * `ANFIS sin GA` vs. `GA + ANFIS (A, B, C)`

---

### Tarea 5: Ablación Regla por Regla, Costo de Despliegue y Evidencia Visual Avanzada
Incorpora un módulo dedicado de auditoría estructural y generación de gráficas comparativas de alto impacto en `src/explainability.py`:

1. **Análisis de Supresión Regla por Regla (*Leave-One-Rule-Out Ablation*):**
   * Toma el mejor modelo `GA + ANFIS` ganado en cada granularidad (Sistemas A, B y C).
   * Desactiva **una regla activa a la vez** ($m_r \leftarrow 0$) y recalcula `Macro F1` sobre `Validation` (sin reentrenar), registrando la caída $\Delta F1_r = F1_{\text{completo}} - F1_{\sin r}$.
   * Clasifica cada regla activa en **Crítica** ($\Delta F1_r \ge 0.01$), **Moderada** ($0.001 \le \Delta F1_r < 0.01$) o **Marginal/Redundante** ($\Delta F1_r < 0.001$), demostrando qué reglas sostienen la precisión del sistema.
   * Exporta el **Anexo de Base de Reglas Optimizadas** (`results/final_anexo_reglas_optimizadas_ABC.txt`) con el enunciado lógico `SI <antecedentes en unidades físicas> ENTONCES <cultivo>`, su peso normalizado y su impacto $\Delta F1_r$.
2. **Métricas de Viabilidad Computacional y Comparación Final Obligatoria:**
   * Mide para cada modelo su **latencia promedio de inferencia** ($\text{ms/muestra}$ promediada en $100$ pasadas sobre `X_test_fold`) y su **huella de memoria en RAM** ($\text{MB}$ mediante `tracemalloc` y tamaño de tensores).
   * Genera una **Tabla Ejecutiva de Comparación Final Obligatoria** (`results/final_comparacion_directa_base_vs_ga.csv`) enfrentando cada modelo base contra su versión optimizada con `PyGAD` (`MLP Base` vs. `GA+ANN`, `FIS Puro B` vs. `GA+FIS B`, `ANFIS B` vs. `GA+ANFIS B`), reportando diferencias absolutas ($\Delta \text{F1}$, $\Delta \text{Reglas}$, $\Delta \text{Tiempo}$) y ratios de compresión ($TP_{\text{opt}}/TP_{\text{base}}$).

---

## Artefactos, Visualizaciones y Criterios de Aceptación

### Archivos a Generar / Actualizar
1. **Código modular en `src/`:**
   * Actualizar `src/data_loader.py` (soporte `StratifiedKFold` unificado con inner split).
   * Actualizar `src/ga_optimizer.py` (penalización/reparación de cobertura por cultivo, caché de fitness `fitness_cache`, limpieza `gc.collect()`, decodificación del mejor cromosoma y soporte `GA+ANN`, `GA+FIS` y `GA+ANFIS` para sistemas A, B y C).
   * Actualizar `src/explainability.py` (ablación regla por regla, medición de inferencia/memoria y generación de las $8$ figuras finales con paleta Gruvbox).
   * Crear script orquestador `run_final_experiments.py` (con soporte CLI `--mode fast|full` y guardado incremental de checkpoints en `results/` para tolerancia a interrupciones).
2. **Cuaderno final reproducible:**
   * Crear `03_entrega_final_kfold_multiseed.ipynb` ejecutado de principio a fin con `EXIT = 0` y sin errores.
3. **Tablas y Anexos en `results/` (prefijo `final_`):**
   * `final_kfold_results_by_fold.csv` (detalle por fold y semilla, incluyendo `cache_hit_rate`, `inference_ms` y `memory_mb`).
   * `final_summary_mean_std.csv` (tabla maestra con formato $\mu \pm \sigma$ y `Mejor (Semilla)` para todas las familias).
   * `final_comparacion_directa_base_vs_ga.csv` (tabla ejecutiva con $\Delta \text{F1}$, ratio de parámetros $TP_{\text{opt}}/TP_{\text{base}}$ y ahorro de reglas/tiempo).
   * `final_best_chromosomes.json` (hiperparámetros y estructura decodificada del mejor individuo por familia).
   * `final_class_coverage_report.csv` (verificación de reglas activas y F1 por cultivo, destacando `rice` y `jute`).
   * `final_rule_ablation_report.csv` y `final_anexo_reglas_optimizadas_ABC.txt` (importancia $\Delta F1_r$ por regla y base completa de reglas legibles).
   * `final_pareto_front.csv` y `final_statistical_tests.csv`.
4. **Gráficas en `figures/` (fondo limpio, paleta Gruvbox, sin solapamientos):**
   * `final_kfold_boxplot_f1.png` (distribución de Macro F1 entre folds y semillas por familia de modelo).
   * `final_f1_vs_params_log.png` (`Macro F1 en Test` vs. `Parámetros Entrenables` en escala logarítmica $\log_{10}$, ilustrando dominancia y Frontera de Pareto).
   * `final_learning_curves_base_vs_ga.png` (curvas comparativas de `Loss` y `Macro F1` en Train/Validation entre modelos base y optimizados por GA).
   * `final_pareto_front_ABC.png` (Frente de Pareto `Reglas Activas` vs. `Macro F1` para Sistemas A, B y C vs. Árbol de Decisión de $34$ hojas).
   * `final_rule_pruning_heatmap_22xK.png` (mapa de calor matricial de $22 \text{ cultivos} \times K \text{ prototipos}$ mostrando reglas activas vs. podadas y verificando cobertura total por especie).
   * `final_mfs_asymmetric_reconfig_ABC.png` (comparativa antes vs. después de `PyGAD` de la geometría asimétrica de las funciones de membresía en variables clave).
   * `final_multimetric_tradeoff_ABC.png` (panel $2 \times 2$ comparando Sistemas A, B y C en `Macro F1`, `% Reglas Activas`, `Latencia de Inferencia (ms)` y `Memoria (MB)`).
   * `final_rule_ablation_importance.png` (impacto $\Delta \text{Macro F1}$ al suprimir individualmente cada regla activa del mejor modelo `GA+ANFIS (B)`) y `final_ga_convergence_multiseed.png` (curva media $\pm$ banda $\sigma$ del fitness en $50$ generaciones).

### Criterios de Verificación Automática (Checklist antes de terminar)
* [ ] **Cero fuga de datos:** Verificar mediante aserciones (`assert`) que `X_test_fold` nunca se usa en `.fit()`, K-Means, ablación de reglas ni en `fitness_func`.
* [ ] **Cobertura del 100% de clases:** Verificar que `uncovered_classes == 0` en todos los modelos `GA + FIS` y `GA + ANFIS` ganadores (especialmente `rice` y `jute`), respaldado visualmente por `final_rule_pruning_heatmap_22xK.png`.
* [ ] **Consistencia matemática y estadística:** Verificar que todas las tablas reporten tanto `Mejor (Semilla)` como $\mu \pm \sigma$ calculados correctamente sobre los folds y semillas, junto con pruebas de Wilcoxon y Friedman.
* [ ] **Ejecución limpia:** Validar que `03_entrega_final_kfold_multiseed.ipynb` pase `nbformat.validate` y se ejecute completamente sin excepciones.

---
PLAN2

# Plan Maestro y Prompt de Implementación: Entrega Final (Bloque 4 + Extensión de Explicabilidad, Auditoría, Umbrales Físicos y Tabla Maestra)

Actúa como **Ingeniero Senior de Machine Learning y Computación Flexible**. Sobre el repositorio actual del proyecto **"Sistema Híbrido Neuro-Difuso Evolutivo para la Recomendación Interpretable de Cultivos"** (`src/`, `03_entrega_final_kfold_multiseed.ipynb`, `Proyecto_Final_Computacion_Flexible.ipynb`, `results/`, `figures/final/`), consolida los entregables del Bloque 4 (K-Fold estratificado, multi-semilla, cobertura garantizada, Frente de Pareto, ablación regla por regla y pruebas estadísticas) e implementa los cinco módulos de extensión (auditoría de `Accuracy` y generador de Tabla Maestra, *Permutation Importance* comparativo, auditoría por cultivo y casos frontera, umbrales físicos descubiertos y matriz de confusión $22 \times 22$ con falsas alarmas), manteniendo compatibilidad total con `uv` y el motor propio en PyTorch/NumPy (sin usar `scikit-fuzzy`).

---

## Reglas Operativas Obligatorias (Ejecución y Preservación del Trabajo Actual)

1. **NO ejecutes la corrida pesada `--mode full` (`30` individuos $\times$ `50` generaciones en `5` semillas):**
   - Esa ejecución oficial será lanzada manualmente por el usuario en su terminal (`uv run python run_final_experiments.py --mode full --tag full`).
   - Implementa toda la arquitectura modular en `src/` de forma parametrizable mediante `--tag` (soportando tanto `--tag final_standard` como `--tag full`), valídala usando los checkpoints ya persistidos (`results/final_runs_final_standard.json`, `results/final_best_chromosomes.json`, `results/final_kfold_results_by_fold.csv`) y deja los scripts CLI y libretas finales listos para que, al ejecutar `--mode full --tag full` y cambiar `RUN_MODE = "full"` (o `tag="full"`), todo se actualice automáticamente.
2. **Preservación Estricta del Trabajo Existente (Enfoque No Destructivo / Solo Aditivo):**
   - **Está estrictamente prohibido eliminar, borrar o sobrescribir destructivamente métricas, columnas, CSVs, celdas de código/markdown o figuras ya implementadas** en el repositorio (incluyendo los artefactos de `results/avance2_*`, `results/final_*`, las 53 figuras en `figures/avance2/` y las 10 figuras unificadas existentes en `figures/final/`).
   - Si una tabla, métrica o figura existente requiere ajustes, **únicamente debes modificarla de forma aditiva** (actualizando valores recalculados, añadiendo columnas faltantes o incorporando nuevas variables), conservando íntegro todo el trabajo previo.
3. **Separación entre Almacenamiento Local (`src/`) y Visualización en Libretas:**
   - Las **figuras individuales por cultivo** ($22$ especies) se generan exclusivamente mediante código modular en `src/` y se **guardan localmente en disco** (`figures/por_cultivo/<nombre_cultivo>/`) para auditoría técnica detallada.
   - **Nunca** renderices ni incrustes las figuras individuales por cultivo dentro de `03_entrega_final_kfold_multiseed.ipynb` ni `Proyecto_Final_Computacion_Flexible.ipynb`. En las libretas de Jupyter muestra **únicamente las gráficas unificadas** (`figures/final/final_*.png`) para no saturar los cuadernos y mantener una lectura ejecutiva limpia.

---

## 1. Principios de Arquitectura, Reconstrucción Determinista y Buenas Prácticas

Antes de escribir código nuevo, audita los módulos existentes en `src/` y alinea toda implementación con las convenciones del repositorio (`CONTEXT.md` y `HANDOFF.md`):

1. **Reutilización obligatoria de `src/` (Principio DRY):**
   - No reescribas lógica ya resuelta en el proyecto. Importa y reutiliza directamente las constantes, clases y utilidades existentes:
     - `src/data_loader.py`: carga de `data/Crop_recommendation.csv` ($2{,}200$ parcelas, $22$ especies balanceadas), universos físicos `UNIVERSES` y particiones estratificadas (`StratifiedKFold`).
     - `src/mlp_standalone.py`: arquitecturas neuronales (`CropMLP`, `FlexibleANN`) y entrenamiento base.
     - `src/fis_sugeno.py` y `src/anfis_pytorch.py`: inferencia Takagi-Sugeno-Kang vectorizada en espacio logarítmico (`PureSugenoFIS`, `MulticlassANFIS`) en granularidades **A** ($3$ términos, $66$ reglas), **B** ($5$ términos, $110$ reglas) y **C** ($7$ términos, $154$ reglas).
     - `src/ga_optimizer.py` y `src/coverage.py`: codificación cromosómica (`ChromosomeCodec`), caché de aptitud (`fitness_cache`), gestión de memoria (`gc.collect()`), máscaras de poda $m_r$, conteo de reglas activas por cultivo y reparación de cobertura (`enforce_full_class_coverage=True`).
     - `src/explainability.py`, `src/final_experiments.py`, `src/final_figures.py` y `run_final_experiments.py`: orquestación K-Fold/multi-semilla, ablación *Leave-One-Rule-Out*, cargadores de checkpoints (`results/final_best_chromosomes.json`, `results/final_runs_<tag>.json`) y estilos gráficos con paleta Gruvbox sobre fondo limpio.
2. **Reconstrucción Determinista de Pesos y Validación de Fidelidad Histórica:**
   - El estado guardado de `PyGAD` (`final_best_chromosomes.json` / `final_runs_<tag>.json`) conserva los hiperparámetros decodificados, centros $c_k$, anchos $\sigma_k$ y máscara de reglas $m_r$, **pero no serializa los pesos entrenados de PyTorch** (consecuentes Sugeno ni capas lineales).
   - Implementa en `src/` una función fábrica determinista (ej. `reconstruct_fold_models(...)`) que, fijando la semilla exacta de cada `(fold, seed)` y usando únicamente `X_train_inner` ($1{,}320$ muestras), reconstruya y reentrene (`30` épocas) los modelos necesarios (`Random Forest`, `GA+ANN`, `FIS Puro B`, `ANFIS sin GA B`, `GA+ANFIS A/B/C`).
   - **Compuerta obligatoria antes de auditar:** Verifica mediante aserciones (`assert np.isclose(...)`) que cada modelo reconstruido reproduce exactamente el `Macro F1` y `Accuracy` en `X_test_fold` registrados en `results/final_kfold_results_by_fold.csv` antes de ejecutar los módulos 2 al 5.
3. **Modularización, Responsabilidad Única (SRP) y Extensión Aditiva:**
   - Separa estrictamente la capa de **reconstrucción, cálculo y auditoría** (ej. `src/final_audit.py` + generador de tabla maestra en `src/final_experiments.py`) de la capa de **visualización** (ej. `src/final_crop_figures.py` para figuras individuales guardadas localmente y extensión aditiva de `src/final_figures.py` para figuras unificadas).
   - Diseña funciones pequeñas, puras y cohesivas, con **type hints** explícitos, **docstrings** concisos y retrocompatibilidad total (sin eliminar funciones, columnas ni figuras ya existentes).
4. **Alineación conceptual y terminológica con el proyecto:**
   - El sistema utiliza inferencia **Takagi-Sugeno** con agregación ponderada de puntajes por clase (`Softmax` sobre logits Sugeno); evita términos erróneos como *desfuzzificación*.
   - Respeta las convenciones de nombres (`final_*.csv` en `results/` y `final_*.png` en `figures/final/`) y la ejecución mediante `uv run python ...`.

---

## 2. Flujo de Trabajo Obligatorio en Dos Etapas

1. **Etapa 1 — Implementación modular en código (`src/`) y figuras individuales guardadas localmente:**
   - Implementa toda la lógica de reconstrucción, cálculo, auditoría y graficación en módulos limpios dentro de `src/`, exponiendo un punto de entrada CLI reproducible (`--tag final_standard` / `--tag full`).
   - En esta etapa, genera y guarda **localmente en disco** las **figuras individuales para cada uno de los 22 cultivos** dentro de `figures/por_cultivo/<nombre_cultivo>/` (desglosando por especie: aciertos vs. fallas entre modelos, perfil de variables físicas/umbrales aprendidos y falsas alarmas específicas del cultivo) para inspección granular y depuración antes de consolidar.
2. **Etapa 2 — Integración aditiva en las libretas finales (`03_entrega_final_kfold_multiseed.ipynb` y `Proyecto_Final_Computacion_Flexible.ipynb`) con gráficas unificadas:**
   - Una vez validado el código en `src/`, importa y orquesta las funciones modulares dentro de las libretas finales mediante celdas breves y limpias, sin duplicar lógica de cálculo ni de graficación en el notebook y **sin borrar celdas ni figuras ya existentes**.
   - En las libretas de Jupyter presenta **únicamente las gráficas de los cultivos unificados** (vistas comparativas globales de los 22 cultivos guardadas en `figures/final/final_*.png`) junto con las tablas consolidadas en `results/final_*.csv`, manteniendo el cuaderno ágil y sin saturación visual.

---

## 3. Restricciones Metodológicas Obligatorias

1. **Protocolo K-Fold y Multi-Semilla sin fuga de datos:**
   - Partición oficial mediante `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)`:
     - **Outer Split:** $80\%$ desarrollo ($1{,}760$ muestras) y $20\%$ prueba del fold (`X_test_fold`, $440$ muestras).
     - **Inner Split:** `X_train_inner` ($1{,}320$ muestras, $60\%$ del total) y `X_val_inner` ($440$ muestras, $20\%$ del total).
   - `MinMaxScaler` (solo para modelos neuronales/clásicos) y los centroides iniciales de K-Means para las reglas difusas se ajustan **exclusivamente** sobre `X_train_inner`.
   - La función de aptitud de `PyGAD`, el *early stopping* / *scheduler* y la ablación de reglas usan **exclusivamente** `X_val_inner`.
   - `X_test_fold` se consulta una sola vez por modelo para verificación de fidelidad histórica, métricas finales y auditoría *post-hoc*.
2. **Unidades físicas reales:**
   - Todos los análisis de FIS, ANFIS y `GA+ANFIS` se reportan en las unidades agronómicas originales dentro de `UNIVERSES`: `N` $\in [0, 140]\text{ kg/ha}$, `P` $\in [5, 145]\text{ kg/ha}$, `K` $\in [5, 205]\text{ kg/ha}$, `temperature` $\in [8.0, 45.0]\text{ }^\circ\text{C}$, `humidity` $\in [14.0, 100.0]\text{ \%}$, `ph` $\in [3.5, 10.0]$, `rainfall` $\in [20.0, 300.0]\text{ mm}$. `MinMaxScaler` se aplica únicamente a modelos neuronales/clásicos.
3. **Reproducibilidad y estándares visuales:**
   - Toda función aleatoria debe fijar la semilla correspondiente del experimento (`seed` del fold/corrida) y guardar artefactos en `results/` (`.csv` / `.json`) y `figures/` (`.png` a 300 DPI con estilo limpio, paleta Gruvbox y tipografía legible).

---

## 4. Núcleo Experimental del Bloque 4 (Verificación y Consolidación)

Verifica que estén completos y consistentes en `src/` y `results/` los 5 pilares del Bloque 4 (compatibles con `--mode standard` y `--mode full`, sin eliminar ningún artefacto existente):

1. **Protección y Penalización de Cultivos sin Cobertura (`src/coverage.py`, `src/ga_optimizer.py`):**
   - Mapeo regla $\rightarrow$ cultivo $c(r) \in \{0, \dots, 21\}$ y penalización $-\lambda_{\text{cov}} \cdot U_{\text{uncovered}}$ ($\lambda_{\text{cov}} = 5.0$) en `fitness_func`, más reparación estricta `enforce_full_class_coverage=True` en `ChromosomeCodec.repair()` para garantizar $N_{\text{activas}}(c) \ge 1$ en las $22$ especies (`uncovered_classes == 0`, resolviendo la pérdida de reglas en `rice`, `jute` y `pomegranate`).
2. **Validación Cruzada Estratificada ($5$-Folds) con Reporte Estadístico Dual:**
   - Reporte de `Mejor (Semilla)` y `Media ± DE` ($\mu \pm \sigma$) cruzando folds y semillas en `results/final_summary_mean_std.csv` y `results/final_kfold_results_by_fold.csv`.
3. **Optimización Genética (`PyGAD`) en las 3 Familias + Estabilidad Computacional:**
   - `GA + ANN` ($8$ genes sobre `FlexibleANN`), `GA + FIS` ($14\cdot M + R$ genes sin gradiente) y `GA + ANFIS / NFIS` en Sistemas **A** ($111$ genes), **B** ($183$ genes) y **C** ($255$ genes), con `fitness_cache` (`cache_hit_rate`), `gc.collect()` y exportación de hiperparámetros decodificados en `results/final_best_chromosomes.json`.
4. **Multi-Semilla, Frente de Pareto y Pruebas Estadísticas:**
   - Barrido de pesos $(w_1, w_2, w_3)$ en `Validation` (`(0.90, 0.05, 0.05)`, `(0.75, 0.15, 0.10)`, `(0.60, 0.25, 0.15)`, `(0.50, 0.35, 0.15)`) para trazar la Frontera de Pareto (`Macro F1` vs. `Reglas Activas` y `Parámetros`) frente a la cota del Árbol de Decisión ($34$ hojas).
   - Pruebas no paramétricas pareadas de **Wilcoxon** y **Friedman** (`results/final_statistical_tests.csv`) comparando `MLP Base` vs. `GA+ANN`, `FIS Puro` vs. `GA+FIS` y `ANFIS sin GA` vs. `GA+ANFIS (A, B, C)`.
5. **Ablación *Leave-One-Rule-Out* y Costo de Despliegue:**
   - Supresión individual de cada regla activa en `Validation` clasificándolas en **Crítica** ($\Delta F1_r \ge 0.01$), **Moderada** ($0.001 \le \Delta F1_r < 0.01$) o **Marginal/Redundante** ($\Delta F1_r < 0.001$), exportando `results/final_rule_ablation_report.csv` y `results/final_anexo_reglas_optimizadas_ABC.txt`.
   - Medición de latencia de inferencia ($\text{ms/muestra}$ en $100$ pasadas), huella de memoria ($\text{MB}$) y tabla ejecutiva `results/final_comparacion_directa_base_vs_ga.csv` con $\Delta \text{F1}$, $\Delta \text{Reglas}$ y factor de compresión $TP_{\text{opt}}/TP_{\text{base}}$.

---

## 5. Módulos de Extensión: Explicabilidad, Auditoría, Umbrales y Matriz de Confusión

### Módulo 1: Generador Reutilizable en `src/` y Actualización Aditiva de Tabla Maestra
1. Implementa en `src/` una función generadora reutilizable (ej. `build_master_summary_table(...)`) que actualice de forma **aditiva (sin borrar columnas existentes)** `results/final_summary_mean_std.csv`, `results/final_kfold_results_by_fold.csv` y `results/final_comparacion_directa_base_vs_ga.csv` (manteniendo también compatibilidad con `results/avance2_consolidado.csv`).
2. Conservando intactas todas las columnas actuales, verifica los valores de `Accuracy` y añade/actualiza las **columnas normalizadas** de reducción de reglas e inferencia en todas las tablas maestras y comparativas:
   - `Accuracy` (`accuracy_test` por fold; `accuracy_mean` y `accuracy_std` en resúmenes).
   - `Macro_F1` (`f1_test` por fold; `f1_mean` y `f1_std` en resúmenes).
   - `Reglas_Activas` (`active_rules_mean` / `active_rules_std`).
   - `Reduccion_Reglas_%` ($\left(1 - \frac{R_{\text{activas}}}{R_{\text{iniciales}}}\right) \times 100$, complementando `rule_retention_pct`, con `0.0%` para modelos difusos sin poda y `NaN`/`N/A` explícito únicamente en modelos no basados en reglas).
   - `Parametros` (`params_mean` / `params_std`).
   - `uncovered_classes` (`0` garantizado en sistemas podados con cobertura).
   - `Tiempo_Inferencia_ms` (`inference_ms_mean` / `inference_ms_std`, medido en $\text{ms/muestra}$ sobre `X_test_fold`).
3. Si alguna métrica o columna normalizada falta en los CSV existentes tras reconstruir los modelos del fold, calcúlala usando `sklearn.metrics.accuracy_score(y_test_fold, y_pred_fold)` y las mediciones de inferencia del fold, y persiste los CSV actualizados en `results/`.

### Módulo 2: *Permutation Importance* Comparativo entre Familias de Modelos
1. Implementa en `src/` una función agnóstica al modelo `compute_permutation_importance_multimodel(...)` que evalúe la caída en `Macro F1` ($\Delta \text{Macro F1} = \text{F1}_{\text{base}} - \text{F1}_{\text{permutado}}$) al permutar aleatoriamente cada una de las $7$ variables **20 veces** (`n_repeats=20`, semilla determinista por fold/corrida) sobre el conjunto Test de cada fold y semilla evaluada (usando los modelos reconstruidos y validados).
2. Ejecuta este cálculo sobre los $5$ modelos representativos de la entrega final:
   - `Random Forest` (línea base clásica)
   - `GA+ANN` (red neuronal optimizada evolutivamente)
   - `FIS Puro B` ($110$ reglas sin entrenamiento)
   - `ANFIS sin GA B` ($110$ reglas entrenadas con Adam)
   - `GA+ANFIS B` (modelo neuro-difuso podado con cobertura garantizada)
3. **Entregables:**
   - `results/final_comparativa_permutation_importance.csv` con media y desviación estándar ($\mu \pm \sigma$) de $\Delta \text{Macro F1}$ agregada entre repeticiones, folds y semillas por variable y modelo.
   - `figures/final/final_comparativa_permutation_importance.png` (gráfica unificada integrada en las libretas): gráfico de barras horizontales agrupadas con barras de error ($\pm \sigma$) comparando la importancia relativa de las $7$ variables entre familias de modelos.

### Módulo 3: Auditoría de Aciertos, Fallas por Cultivo, Cobertura y Casos Frontera
1. Genera un desglose comparativo de desempeño por clase para cada uno de los **22 cultivos** ($20$ muestras reales por cultivo por fold $\times$ $5$ folds $= 100$ evaluaciones *Out-of-Fold* por cultivo por semilla) comparando `FIS Puro B`, `ANFIS sin GA B` y `GA+ANFIS B`:
   - Conteo exacto/medio y desviación estándar ($\mu \pm \sigma$) de **aciertos ($TP_c$)**, **fallas ($FN_c$)**, **Recall por cultivo** ($\text{Recall}_c = TP_c / 20$ por fold) y **reglas activas asignadas al cultivo**.
   - Identifica explícitamente qué cultivos mejoran al entrenar con Adam (`FIS → ANFIS`) y documenta cómo la reparación de cobertura (`enforce_full_class_coverage=True`) evita que cultivos como `rice`, `jute` o `pomegranate` queden con $0$ reglas activas tras la poda genética (`ANFIS → GA+ANFIS B`).
2. Extrae una **tabla de pares confundidos** (todas las celdas fuera de la diagonal de la matriz de confusión agregada OOF con conteo $> 0$) mostrando: `Cultivo Real`, `Cultivo Predicho`, `Conteo de Fallas (OOF)` y `Diagnóstico Agronómico` (solapamiento de rangos físicos en `UNIVERSES`).
3. Documenta al menos **2 casos de inferencia auditados** en Test sobre una corrida de referencia explícita (ej. `seed=10, fold=1`): uno de alta confianza con acierto exacto y un caso frontera con diferencia mínima entre puntajes Sugeno de dos cultivos hermanos, mostrando sus grados de pertenencia, reglas activas disparadas y vector de puntajes Sugeno.
4. **Entregables:**
   - `results/final_auditoria_aciertos_fallas_por_cultivo.csv`
   - `results/final_pares_confundidos_test.csv`
   - **Etapa 1 (`src/` — guardado localmente en disco, NO mostrar en notebook):** `figures/por_cultivo/<cultivo>/desempeno_y_perfil_<cultivo>.png` ($22$ figuras individuales mostrando evolución de aciertos/fallas $\mu \pm \sigma$ entre los $3$ modelos, reglas activas del cultivo y distribución física de muestras acertadas vs. falladas).
   - **Etapa 2 (Libretas Finales — vista unificada):** `figures/final/final_aciertos_por_cultivo_fis_vs_anfis.png` (gráfico unificado comparando aciertos/recall $\mu \pm \sigma$ de las $22$ especies entre `FIS Puro B`, `ANFIS sin GA B` y `GA+ANFIS B`).

### Módulo 4: Umbrales Lingüísticos Descubiertos (Sin GA vs. Con GA) en Unidades Físicas
Para cada una de las $7$ variables físicas y cada término lingüístico $k \in \{1, \dots, K\}$ del Sistema B ($5$ términos: *Muy Bajo, Bajo, Medio, Alto, Muy Alto*), extrae y compara los parámetros de las campanas Gaussianas $\mu_k(x) = \exp\left(-\frac{(x - c_k)^2}{2\sigma_k^2}\right)$ a través de los folds y semillas en **tres etapas**:
1. **Sin entrenamiento (`FIS Puro B`)** — centros equidistantes y $\sigma$ inicial.
2. **Entrenado sin GA (`ANFIS sin GA B`)** — centros y $\sigma$ ajustados libremente por `Adam`.
3. **Optimizado con GA (`GA+ANFIS B`)** — centros y $\sigma$ ajustados por evolución genética con reparación monotónica.

**Regla crítica de ordenamiento lingüístico *post-hoc* para `ANFIS sin GA B`:**
- Dado que `Adam` no impone restricción de monotonicidad durante el descenso de gradiente y varios centros de `ANFIS sin GA B` se cruzan ($c_k > c_{k+1}$), **ordena cada par $(c_k, \sigma_k)$ en orden ascendente de su centro $c_k$ exclusivamente en la capa de extracción/reporte** para asignar las etiquetas lingüísticas (*Muy Bajo* $\rightarrow$ *Muy Alto*) y asegurar matemáticamente $U_{\min} \le c_1 < x^*_{1,2} < c_2 < \dots < c_K \le U_{\max}$.
- **Prohibición estricta:** No modifiques ni reordenes los tensores del modelo `ANFIS sin GA B` ni reajustes nada con Test; todas las predicciones e inferencias deben seguir ejecutándose sobre el modelo original sin alterar.

Calcula explícitamente en unidades físicas reales (`kg/ha`, `°C`, `%`, `pH`, `mm`) reportando media y desviación estándar ($\mu \pm \sigma$) entre folds/semillas (y valores del fold/semilla de referencia):
- **Centro ($c_k$):** punto de máxima pertenencia ($\mu_k(c_k) = 1.0$).
- **Intervalo de pertenencia dominante ($\mu_k(x) \ge 0.5$):**
  $$[x_{\text{inf}, k},\; x_{\text{sup}, k}] = \left[\max(U_{\min},\; c_k - 1.1774\,\sigma_k),\; \min(U_{\max},\; c_k + 1.1774\,\sigma_k)\right]$$
- **Umbral de transición ($x^*_{k, k+1}$):** punto exacto de cruce entre etiquetas adyacentes donde $\mu_k(x^*) = \mu_{k+1}(x^*)$ dentro del intervalo $[c_k, c_{k+1}]$ (resolviendo la intersección analítica o por búsqueda raíz en $[c_k, c_{k+1}]$).

**Entregables:**
- `results/final_umbrales_fisicos_sin_vs_con_ga.csv`: tabla completa con $c_k$, $\sigma_k$, intervalo $\mu \ge 0.5$ y puntos de corte $x^*_{k, k+1}$ ($\mu \pm \sigma$ entre folds/semillas y valores del fold/semilla de referencia) para `FIS Puro B`, `ANFIS sin GA B` (ordenado *post-hoc*) y `GA+ANFIS B`.
- **Etapa 1 (`src/` — guardado localmente en disco, NO mostrar en notebook):** `figures/por_cultivo/<cultivo>/reglas_y_umbrales_<cultivo>.png` ($22$ figuras individuales mostrando las reglas activas sobrevivientes y rangos de pertenencia dominantes en unidades físicas para cada cultivo).
- **Etapa 2 (Libretas Finales — vista unificada):** `figures/final/final_umbrales_comparativos_top_variables.png` (visualización unificada de las curvas Gaussianas y líneas verticales de corte $x^*$ antes y después de PyGAD para las $4$ variables más influyentes: `P`, `N`, `humidity`, `rainfall`).

### Módulo 5: Matriz de Confusión ($22 \times 22$) y Análisis de Falsas Alarmas ($FP_c$)
1. Genera la **Matriz de Confusión completa ($22 \times 22$)** agregada *Out-of-Fold* ($2{,}200$ muestras totales por semilla, reportando conteo acumulado y tasa porcentual media entre semillas) en Test para `GA+ANFIS B`, anotando conteos en cada celda y destacando errores fuera de la diagonal.
2. A partir de la matriz de confusión $M \in \mathbb{R}^{22 \times 22}$ de cada semilla/fold, calcula por cada cultivo $c$ ($\mu \pm \sigma$):
   - **Verdaderos Positivos ($TP_c = M_{c,c}$):** parcelas del cultivo $c$ correctamente recomendadas.
   - **Falsos Negativos ($FN_c = \sum_{j \neq c} M_{c,j}$):** omisiones donde el cultivo $c$ era el correcto pero se recomendó otro.
   - **Falsas Alarmas / Falsos Positivos ($FP_c = \sum_{i \neq c} M_{i,c}$):** veces que el sistema recomendó sembrar el cultivo $c$ cuando la parcela correspondía a otro cultivo.
   - **Tasa de Falsas Alarmas ($FPR_c$):**
     $$FPR_c = \frac{FP_c}{FP_c + TN_c} \quad \left(\text{donde } FP_c + TN_c = 420 \text{ por fold de } 440 \text{ muestras}\right)$$
   - **Precisión por cultivo ($\text{Precision}_c$):**
     $$\text{Precision}_c = \frac{TP_c}{TP_c + FP_c}$$
3. **Entregables:**
   - `results/final_falsas_alarmas_por_cultivo.csv`: tabla ordenada descendentemente por `FP_c` medio con `TP_c`, `FN_c`, `FP_c`, `FPR_%` y `Precision_c` ($\mu \pm \sigma$).
   - **Etapa 1 (`src/` — guardado localmente en disco, NO mostrar en notebook):** `figures/por_cultivo/<cultivo>/confusion_y_falsas_alarmas_<cultivo>.png` ($22$ figuras individuales detallando con qué otros cultivos se confunde cada especie tanto en $FN_c$ como en $FP_c$).
   - **Etapa 2 (Libretas Finales — vistas unificadas):**
     - `figures/final/final_anfis_pygad_confusion_matrix.png`: matriz de confusión unificada $22 \times 22$ de `GA+ANFIS B`.
     - `figures/final/final_falsas_alarmas_por_cultivo.png`: gráfico unificado de barras ($\mu \pm \sigma$) con los cultivos que presentan falsas alarmas ($FP_c > 0$) comparando `FIS Puro B`, `ANFIS sin GA B` y `GA+ANFIS B`.

---

## 6. Checklist Integral de Verificación para la Entrega Final

Al concluir la implementación (validada con `--tag final_standard` y lista para `--tag full`), ejecuta un script/bloque de auditoría automática y verifica en consola que se cumplan **todos** los puntos del siguiente checklist oficial:

### A. Preservación de Artefactos y Disciplina Visual
- [ ] **Cero eliminación de trabajo previo:** Se conservan intactas las 53 figuras en `figures/avance2/`, las 10 figuras unificadas previas en `figures/final/` y todas las columnas/métricas previas de los CSV en `results/` (únicamente actualizaciones de valores o adición de columnas/figuras nuevas).
- [ ] **Cuadernos sin saturación visual:** Las 66 figuras individuales (`figures/por_cultivo/<cultivo>/`) están generadas y guardadas localmente en disco por los scripts de `src/`, mientras que las libretas Jupyter renderizan **exclusivamente** las figuras unificadas en `figures/final/`.

### B. Rigor Metodológico, Reconstrucción y Cero Fuga de Datos
- [ ] **Reconstrucción fiel de pesos (`assert`):** Todos los modelos reconstruidos desde los cromosomas persistidos (`final_best_chromosomes.json` / `final_runs_<tag>.json`) reproducen exactamente el `Macro F1` y `Accuracy` históricos de cada `(fold, seed)` antes de calcular explicabilidad y matrices de confusión.
- [ ] **Aislamiento de Test (`assert`):** `X_test_fold` ($440$ muestras por fold) nunca se utiliza en `.fit()` de escaladores, inicialización de K-Means, reconstrucción/reentrenamiento, ablación *Leave-One-Rule-Out* ni en `fitness_func` de PyGAD.
- [ ] **Unidades físicas reales:** Todos los parámetros $(c_k, \sigma_k)$, intervalos $\mu_k(x) \ge 0.5$, puntos de cruce $x^*_{k,k+1}$ y reglas difusas extraídas están expresados en las unidades físicas originales (`kg/ha`, `°C`, `%`, `pH`, `mm`) dentro de `UNIVERSES`.
- [ ] **Orden monotónico de membresías y etiqueta *post-hoc*:** En cada fold y semilla se cumple estrictamente $U_{\min} \le c_1 < x^*_{1,2} < c_2 < \dots < c_K \le U_{\max}$ para las $7$ variables (aplicando ordenamiento *post-hoc* de pares $(c_k, \sigma_k)$ por $c_k$ en `ANFIS sin GA B` sin mutar el modelo original usado para predecir).

### C. Cobertura de Clases y Consistencia Matemática
- [ ] **Cobertura del 100 % de cultivos:** `uncovered_classes == 0` en todos los modelos `GA + FIS` y `GA + ANFIS (A, B, C)` ganadores (especialmente `rice`, `jute` y `pomegranate`), verificado tanto en `results/final_class_coverage_report.csv` como visualmente en `figures/final/final_rule_pruning_heatmap_22xK.png`.
- [ ] **Balance de matriz de confusión:** En cada fold de $440$ muestras de Test se cumple $TP_c + FN_c = 20$ para los $22$ cultivos y $\sum_{c=1}^{22} FP_c = 440 - \sum_{c=1}^{22} TP_c$.
- [ ] **Completitud de Tabla Maestra y columnas normalizadas:** Existe un generador reutilizable en `src/` y los CSV consolidados (`final_summary_mean_std.csv`, `final_kfold_results_by_fold.csv`, `final_comparacion_directa_base_vs_ga.csv`) incluyen `Accuracy`, `Macro_F1`, `Reglas_Activas`, `Reduccion_Reglas_%`, `Parametros`, `uncovered_classes`, `Tiempo_Inferencia_ms`, `Memoria (MB)` y `Mejor (Semilla)` sin valores `NaN` indebidos.

### D. Arquitectura Modular (`src/`) e Inventario de Artefactos
- [ ] **Reutilización DRY sin `scikit-fuzzy`:** Todo el código nuevo vive modularizado en `src/` reutilizando `data_loader.py`, `mlp_standalone.py`, `fis_sugeno.py`, `anfis_pytorch.py`, `ga_optimizer.py`, `coverage.py` y `explainability.py`, sin duplicar lógica extensa en celdas de notebook.
- [ ] **Tablas y anexos en `results/`:**
  - [ ] `final_kfold_results_by_fold.csv` y `final_summary_mean_std.csv` (preparados para cambiar sin fricción entre `--tag final_standard` y `--tag full` con `SEEDS=[10, 20, 30, 40, 50]`, `pop=30`, `gen=50`).
  - [ ] `final_comparacion_directa_base_vs_ga.csv` y `final_best_chromosomes.json`.
  - [ ] `final_class_coverage_report.csv`, `final_rule_ablation_report.csv` y `final_anexo_reglas_optimizadas_ABC.txt`.
  - [ ] `final_pareto_front.csv` y `final_statistical_tests.csv` (Wilcoxon y Friedman).
  - [ ] `final_comparativa_permutation_importance.csv`, `final_auditoria_aciertos_fallas_por_cultivo.csv`, `final_pares_confundidos_test.csv`, `final_umbrales_fisicos_sin_vs_con_ga.csv` y `final_falsas_alarmas_por_cultivo.csv`.
- [ ] **Figuras unificadas en `figures/final/` (300 DPI, paleta Gruvbox):**
  - [ ] Núcleo Bloque 4 (preservado): `final_kfold_boxplot_f1.png`, `final_f1_vs_params_log.png`, `final_learning_curves_base_vs_ga.png`, `final_pareto_front_ABC.png`, `final_class_coverage_rice_jute.png`, `final_rule_pruning_heatmap_22xK.png`, `final_mfs_asymmetric_reconfig_ABC.png`, `final_multimetric_tradeoff_ABC.png`, `final_rule_ablation_importance.png` y `final_ga_convergence_multiseed.png`.
  - [ ] Extensión de auditoría y explicabilidad (nuevas): `final_comparativa_permutation_importance.png`, `final_aciertos_por_cultivo_fis_vs_anfis.png`, `final_umbrales_comparativos_top_variables.png`, `final_anfis_pygad_confusion_matrix.png` y `final_falsas_alarmas_por_cultivo.png`.

### E. Validación de Libretas Reproducibles
- [ ] **Ejecución limpia con `EXIT = 0`:** Tanto `03_entrega_final_kfold_multiseed.ipynb` como `Proyecto_Final_Computacion_Flexible.ipynb` pasan `nbformat.validate`, conservan sus secciones previas sin eliminaciones destructivas y quedan configuradas con selector limpio (`RUN_MODE` / `tag`) para que tras correr manualmente `uv run python run_final_experiments.py --mode full --tag full` baste reejecutar el cuaderno.