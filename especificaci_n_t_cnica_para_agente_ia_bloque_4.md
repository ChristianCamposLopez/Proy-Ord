# Especificación Técnica para Agente de IA — Implementación Final (Bloque 4)

## Rol y Contexto del Repositorio
Actúa como un **Ingeniero Senior de Machine Learning y Computación Flexible**. Tu objetivo es extender el repositorio actual del proyecto **"Sistema Híbrido Neuro-Difuso Evolutivo para la Recomendación Interpretable de Cultivos"** (basado en `02_avance2_mlp_fis_anfis.ipynb` y los módulos en `src/`) para resolver todas las limitaciones detectadas en el Avance 2 y completar los experimentos de la entrega final.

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
  * `src/explainability.py`: SHAP, extracción de reglas legibles y gráficas (estilo limpio con paleta Gruvbox).

---

## Requerimientos de Implementación (4 Tareas Obligatorias)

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
3. **Reporte Estadístico Agregado ($\mu \pm \sigma$):**
   * Para cada modelo y experimento, calcula y reporta **media $\pm$ desviación estándar ($\mu \pm \sigma$)** a través de los $K = 5$ folds para:
     * `Accuracy`, `Macro F1`, `Weighted F1`
     * `Reglas activas` y `% de poda`
     * `Parámetros entrenables (TP)`
     * `Cultivos sin cobertura` (`uncovered_classes`)
     * `Tiempo de entrenamiento/evolución (s)` y `Tiempo de inferencia (ms/muestra)`

---

### Tarea 3: Optimización Genética (`PyGAD`) para ANN, FIS y ANFIS/NFIS
Para comprobar científicamente la arquitectura y el aporte de cada paradigma, implementa optimización evolutiva con `PyGAD` sobre **las tres familias de modelos**:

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
   * Genera tanto el reporte por semilla como el **consolidado global ($\mu \pm \sigma$)** cruzando folds y semillas.
2. **Frente de Pareto Multiobjetivo (`Macro F1` vs. `Reglas Activas`):**
   * Ejecuta un barrido de combinaciones de pesos $(w_1, w_2, w_3)$ en `Validation` (por ejemplo: `(0.90, 0.05, 0.05)`, `(0.75, 0.15, 0.10)`, `(0.60, 0.25, 0.15)`, `(0.50, 0.35, 0.15)`) para trazar la **Frontera de Pareto** no dominada y compararla contra la cota de interpretabilidad del Árbol de Decisión ($34$ hojas).
3. **Pruebas de Significancia Estadística:**
   * Aplica pruebas pareadas no paramétricas (**prueba de Wilcoxon** y **test de Friedman**) sobre los resultados de `Macro F1` y `Reglas Activas` entre:
     * `MLP Base` vs. `GA + ANN`
     * `FIS Puro` vs. `GA + FIS`
     * `ANFIS sin GA` vs. `GA + ANFIS (A, B, C)`

---

## Artefactos, Visualizaciones y Criterios de Aceptación

### Archivos a Generar / Actualizar
1. **Código modular en `src/`:**
   * Actualizar `src/data_loader.py` (soporte `StratifiedKFold` unificado con inner split).
   * Actualizar `src/ga_optimizer.py` (penalización/reparación de cobertura por cultivo, soporte `GA+ANN`, `GA+FIS` y `GA+ANFIS` para sistemas A, B y C).
   * Crear script orquestador `run_final_experiments.py` (con soporte CLI `--mode fast|full` y guardado incremental de checkpoints en `results/` para tolerancia a interrupciones).
2. **Cuaderno final reproducible:**
   * Crear `03_entrega_final_kfold_multiseed.ipynb` ejecutado de principio a fin con `EXIT = 0` y sin errores.
3. **Tablas en `results/` (prefijo `final_`):**
   * `final_kfold_results_by_fold.csv` (detalle por fold y semilla).
   * `final_summary_mean_std.csv` (tabla maestra con formato $\mu \pm \sigma$ para todas las familias: Baselines, `ANN`, `GA+ANN`, `FIS`, `GA+FIS`, `ANFIS`, `GA+ANFIS` A/B/C).
   * `final_class_coverage_report.csv` (verificación de reglas activas y F1 por cultivo, destacando `rice` y `jute`).
   * `final_pareto_front.csv` y `final_statistical_tests.csv`.
4. **Gráficas en `figures/` (fondo limpio, paleta Gruvbox, sin solapamientos):**
   * `final_kfold_boxplot_f1.png` (distribución de Macro F1 entre folds y semillas por familia de modelo).
   * `final_pareto_front_ABC.png` (Frente de Pareto `Reglas Activas` vs. `Macro F1` para Sistemas A, B y C vs. Árbol de Decisión).
   * `final_class_coverage_rice_jute.png` (comparativa antes vs. después de la penalización de cobertura por cultivo).
   * `final_ga_convergence_multiseed.png` (curva media $\pm$ banda de desviación estándar del fitness en 50 generaciones).

### Criterios de Verificación Automática (Checklist antes de terminar)
* [ ] **Cero fuga de datos:** Verificar mediante aserciones (`assert`) que `X_test_fold` nunca se usa en `.fit()`, K-Means, ni en `fitness_func`.
* [ ] **Cobertura del 100% de clases:** Verificar que `uncovered_classes == 0` en todos los modelos `GA + FIS` y `GA + ANFIS` ganadores (especialmente `rice` y `jute`).
* [ ] **Consistencia matemática:** Verificar que todas las tablas reporten $\mu \pm \sigma$ calculados correctamente sobre los folds y semillas.
* [ ] **Ejecución limpia:** Validar que `03_entrega_final_kfold_multiseed.ipynb` pase `nbformat.validate` y se ejecute completamente sin excepciones.