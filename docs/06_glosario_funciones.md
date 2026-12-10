# 06. Glosario de Funciones y Módulos (src/)

Este documento inventaria los 10 archivos en `src/` y documenta cada clase y función relevante con exactitud: qué hace, qué recibe (entradas), qué devuelve (salidas) y por qué existe en el sistema. Todos los nombres, firmas y rutas coinciden con la implementación real. El motor difuso se implementa directamente sobre PyTorch/NumPy; no se usa `scikit-fuzzy` (justificación en `docs/12_decision_skfuzzy_vs_pytorch.md`).

No se asume conocimiento previo.

---

## Estructura de `src/

```
src/
├── __init__.py        — Paquete modular (sin código funcional)
├── data_loader.py     — Carga de datos, universos U, K-Fold y escalado
├── mlp_standalone.py  — Red neuronal MLP + SHAP
├── fis_sugeno.py      — Sistemas difusos puros A, B y C
├── kmeans_rules.py    — K-Means por cultivo: centroides, reglas y figuras
├── anfis_pytorch.py   — Red neuro-difusa ANFIS en PyTorch
├── ga_optimizer.py    — Optimizador evolutivo PyGAD
├── explainability.py  — Gráficas, extracción de reglas y Frente de Pareto
├── coverage.py        — Cobertura por cultivo y reparación de la máscara
├── final_experiments.py — K-Fold, GA+ANN/FIS/ANFIS, Pareto y tests
└── final_figures.py   — Figuras de la entrega final
```

---

## 1. src/data_loader.py

Archivo: `src/data_loader.py`

### Constantes y variables

| Nombre | Tipo | Valor | Descripción |
|--------|------|-------|-------------|
| PROJECT_ROOT | Path | `/home/m4r10/Documents/Proy-Ord` | Raíz del proyecto |
| DATA_DIR | Path | `PROJECT_ROOT / "data"` | Carpeta de datos |
| FEATURE_COLS | list[str] | `["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]` | Las 7 variables de entrada |
| UNIVERSES | dict | `{"N": (0.0, 140.0), "P": (5.0, 145.0), ...}` | Rangos físicos U por variable |
| SEED | int | 42 | Semilla aleatoria fija |

### Función `_ensure_splits()`

**Qué hace:** Carga las particiones precomputadas (`train.csv`, `val.csv`, `test.csv`) si existen; si no, las genera determinísticamente desde `Crop_recommendation.csv`.

**Entrada:** Ninguna (lee de disco).
**Proceso:** Si los 3 archivos CSV existen, los lee. Si no, carga el dataset original, hace una división estratificada 80/20 (Train+Val / Test) con `random_state=42`, luego divide el 80% en 75/25 (Train / Validation), dando 60/20/20 final.
**Salida:** Tupla de 3 DataFrames: `(df_train, df_val, df_test)`.
**Por qué existe:** Garantiza que la división de datos sea siempre la misma y esté stratificada por cultivo.

### Función `load_data(scale=False)`

**Qué hace:** Carga Train (1,320), Validation (440) y Test (440), codifica las etiquetas de cultivo con `LabelEncoder` y opcionalmente escala las variables con `MinMaxScaler` ajustado solo sobre Train.

**Entrada:**
- `scale` (bool, default `False`): Si `True`, ajusta `MinMaxScaler` sobre Train y transforma todos los splits (requerido para MLP). Si `False`, conserva unidades físicas originales (requerido para FIS y ANFIS).

**Proceso:**
1. Llama a `_ensure_splits()` para obtener los 3 DataFrames.
2. Extrae las 7 columnas de `FEATURE_COLS` como arrays numpy `float32`.
3. Ajusta `LabelEncoder` sobre Train y transforma las etiquetas en Validation y Test.
4. Si `scale=True`, crea un `MinMaxScaler`, lo ajusta sobre Train y transforma los 3 splits.

**Salida:** Tupla de 8 elementos: `(X_tr, y_tr, X_va, y_va, X_te, y_te, label_encoder, scaler_o_None)`.
**Por qué existe:** Es el punto único de entrada a los datos. Toda la aplicación usa esta función para garantizar consistencia entre módulos.

### Clase `FoldSplit`

**Qué hace:** Contenedor inmutable con un fold completo del protocolo final.

**Atributos:**
- `fold` (int): índice 1..5.
- `train_idx`, `val_idx`, `test_idx` (np.ndarray): índices globales de cada partición.
- `X_train`, `y_train`, `X_val`, `y_val`, `X_test`, `y_test` (np.ndarray): datos en unidades físicas.
- `X_train_scaled`, `X_val_scaled`, `X_test_scaled` (np.ndarray): datos escalados para la ANN.

**Por qué existe:** Evita pasar diez arrays sueltos y hace explícito qué conjunto ve cada modelo.

### Función `load_full_dataset()`

**Qué hace:** Carga las 2,200 filas del dataset original y verifica su integridad.

**Proceso:** Comprueba 2,200 filas, 22 cultivos, 100 parcelas por cultivo y 0 duplicados exactos.
**Salida:** `(X, y, label_encoder)` con `X` en unidades físicas.
**Por qué existe:** El K-Fold se construye sobre el dataset completo, no sobre las particiones fijas 60/20/20 del Avance 2.

### Función `make_stratified_folds(n_splits=5, seed=42, val_fraction=0.25, scale=True)`

**Qué hace:** Genera los folds externos con `StratifiedKFold` y, dentro de cada uno, separa el desarrollo en Train interno y Validation.

**Entrada:**
- `n_splits` (int): número de folds (5 por defecto).
- `seed` (int): semilla del `StratifiedKFold` y del escalador.
- `val_fraction` (float): fracción del 80 % de desarrollo que va a Validation (0.25 → 60/20/20 global).
- `scale` (bool): si `True`, ajusta un `MinMaxScaler` solo con Train interno y transforma Validation y Test.

**Proceso:** Por cada fold, el 20 % externo es Test; del 80 % restante, el 75 % es Train interno y el 25 % es Validation. El escalador y el K-Means de reglas se ajustan solo con Train interno.
**Salida:** `(folds: list[FoldSplit], label_encoder)`.
**Por qué existe:** Implementa el protocolo de la Tarea 2 sin fuga de información.

### Bloque `if __name__ == "__main__"`

Ejecuta una autoverificación: imprime las formas de los splits (1320, 440, 440 con 7 columnas cada uno), confirma 22 clases, verifica que el escalado de Train quede en [0, 1] e imprime "data_loader.py self-test PASSED."

---

## 2. src/mlp_standalone.py

Archivo: `src/mlp_standalone.py`

### Clase `CropMLP(nn.Module)`

**Qué hace:** Define la arquitectura de la red neuronal MLP independiente.

**Entrada (constructor):**
- `in_features` (int, default 7): número de variables de entrada.
- `num_classes` (int, default 22): número de cultivos de salida.

**Arquitectura interna:**
- `nn.Linear(7, 64)` + `nn.ReLU()`
- `nn.Dropout(0.2)`
- `nn.Linear(64, 32)` + `nn.ReLU()`
- `nn.Linear(32, 22)` (sin activación final; el softmax se aplica implícitamente por `CrossEntropyLoss`)

**Salida:** Un tensor de logits de forma (batch_size, 22).
**Por qué existe:** Es la red neuronal de línea base. Compara cuánto acierta una red pura contra el sistema híbrido ANFIS.

### Función `count_parameters(model)`

**Qué hace:** Cuenta los parámetros entrenables de un modelo PyTorch.

**Entrada:** Un objeto `nn.Module`.
**Salida:** Entero con la suma de `p.numel()` para todos los parámetros que requieren gradiente.
**Por qué existe:** Reporta el tamaño del modelo en la tabla comparativa.

### Función `train_and_evaluate(epochs=30, batch_size=32, lr=1e-3, seed=42)`

**Qué hace:** Entrena el MLP desde cero, monitorea Validation, evalúa en Test, calcula tiempo de inferencia, genera curvas de pérdida, matriz de confusión y análisis SHAP, y guarda métricas en disco.

**Entrada:**
- `epochs` (int): número de épocas (default 30).
- `batch_size` (int): tamaño de lote (default 32).
- `lr` (float): tasa de aprendizaje para Adam (default 1e-3).
- `seed` (int): semilla aleatoria (default 42).

**Proceso:**
1. Carga datos con `scale=True` (escalado requerido para MLP).
2. Crea `DataLoader` sobre Train con mezclado aleatorio.
3. Instancia `CropMLP`, `CrossEntropyLoss` y `Adam`.
4. Por cada época: entrenamiento sobre batches, luego evaluación en Validation (pérdida y Macro F1).
5. Al final: evalúa en Test (Accuracy, Macro F1, tiempo de inferencia por muestra).
6. Genera gráficas: curva de pérdida Train/Val y matriz de confusión Test.
7. Ejecuta SHAP `DeepExplainer` con 100 muestras de Train como fondo y las 440 de Test como objetivo. Guarda importancia global en `results/mlp_shap_importance.csv` y gráfico en `figures/avance1/mlp_shap_summary.png`.
8. Guarda métricas en `results/mlp_metrics.json`.

**Salida:** Diccionario con claves: `model`, `epochs`, `trainable_params`, `val_f1_final`, `test_accuracy`, `test_macro_f1`, `train_time_s`, `inference_ms_per_sample`.
**Por qué existe:** Es el punto de entrada completo para la línea de base MLP.

### Métricas reales obtenidas (Test)

| Métrica | Valor |
|---------|-------|
| trainable_params | 3,318 |
| test_accuracy | 0.9591 |
| test_macro_f1 | 0.9587 |
| train_time_s | 0.8003 |
| inference_ms_per_sample | 0.000383 |

### Bloque `if __name__ == "__main__"`

Ejecuta `train_and_evaluate()` con valores por defecto e imprime el diccionario de métricas en formato JSON.

---

## 3. src/fis_sugeno.py

Archivo: `src/fis_sugeno.py`

### Constante `SYSTEM_CONFIGS`

| Sistema | num_terms | labels |
|---------|-----------|--------|
| A | 3 | ["Bajo", "Medio", "Alto"] |
| B | 5 | ["Muy Bajo", "Bajo", "Medio", "Alto", "Muy Alto"] |
| C | 7 | ["NVB", "NB", "NM", "ZE", "PM", "PB", "PVB"] |

### Función `get_universe_bounds()`

**Qué hace:** Devuelve los límites mínimos y máximos de los 7 universos U en el orden de `FEATURE_COLS`.

**Entrada:** Ninguna.
**Salida:** Tupla `(u_min, u_max)`, arrays numpy de forma (7,) en `float32`.
**Por qué existe:** Proporciona los rangos físicos a todas las funciones que construyen campanas o reparan centros.

### Función `build_uniform_mfs(num_terms)`

**Qué hace:** Construye centros y anchos de campanas gaussianas uniformemente espaciados sobre cada universo U.

**Entrada:**
- `num_terms` (int): número de términos lingüísticos (3, 5 o 7).

**Proceso:** Para cada variable, los centros se distribuyen uniformemente entre `u_min` y `u_max`. Los sigmas se inicializan como `ancho_U / (2 * num_terms)`.

**Salida:** Tupla `(centers, sigmas)`, arrays de forma (7, num_terms) en `float32`.
**Por qué existe:** Crea la geometría inicial de las funciones de membresía antes del agrupamiento por cultivo.

### Función `cluster_crop_centroids(X_crop, num_terms, seed)`

**Qué hace:** Ejecuta K-Means sobre las parcelas de un solo cultivo y devuelve sus centroides en unidades físicas.

**Entrada:**
- `X_crop` (np.ndarray): parcelas de Train de un cultivo, forma (n, 7).
- `num_terms` (int): número de clústeres/términos.
- `seed` (int): semilla del cultivo (normalmente `SEED + clase`).

**Proceso:** Normaliza cada variable por su universo `U`, agrupa con `KMeans(n_clusters=num_terms, n_init=10)`, y desnormaliza los centroides con `U_min + μ · (U_max − U_min)`.

**Salida:** Array de forma `(num_terms, 7)` con los centroides en unidades físicas.
**Por qué existe:** Es el único lugar donde vive el clustering; lo reutilizan la generación de reglas (`generate_rules_by_clustering`) y las figuras explicativas (`src/kmeans_rules.py`).

### Función `generate_rules_by_clustering(X_train, y_train, num_terms, centers, num_classes=22, seed=SEED)`

**Qué hace:** Genera reglas por cultivo mediante K-Means sobre Train, sin usar rejilla completa.

**Entrada:**
- `X_train` (np.ndarray): datos de entrenamiento, forma (n_muestras, 7).
- `y_train` (np.ndarray): etiquetas de cultivo, forma (n_muestras,).
- `num_terms` (int): número de términos por variable.
- `centers` (np.ndarray): centros iniciales uniformes, forma (7, num_terms).
- `num_classes` (int, default 22): número de cultivos.
- `seed` (int, default SEED): semilla aleatoria.

**Proceso:** Para cada cultivo, delega el agrupamiento en `cluster_crop_centroids` y asigna a cada prototipo el término lingüístico más cercano por variable.

**Salida:** Tupla `(antecedent_terms, rule_classes)` donde `antecedent_terms` tiene forma (n_reglas, 7) y `rule_classes` tiene forma (n_reglas,).
**Por qué existe:** Genera solo reglas que realmente ocurren en los datos, evitando la explosión combinatoria de una rejilla completa.

### Clase `PureSugenoFIS`

**Qué hace:** Implementa un sistema difuso Tipo Sugeno de orden cero sin entrenamiento neuronal.

**Entrada (constructor):**
- `num_terms` (int): número de términos.
- `centers` (np.ndarray): centros de las campanas, forma (7, num_terms).
- `sigmas` (np.ndarray): anchos de las campanas, forma (7, num_terms).
- `antecedent_terms` (np.ndarray): términos por regla, forma (n_reglas, 7).
- `rule_classes` (np.ndarray): cultivo asignado a cada regla, forma (n_reglas,).
- `num_classes` (int, default 22).

**Método `predict_scores(X)`:**
- **Entrada:** array (n_muestras, 7).
- **Proceso:** Calcula log-membresías Gaussianas en espacio logarítmico, agrupa por regla, calcula fuerza de disparo con `softmax` para estabilidad numérica, y combina con la matriz de consecuencias one-hot.
- **Salida:** array (n_muestras, 22) con puntajes por cultivo.

**Método `predict(X)`:**
- **Entrada:** array (n_muestras, 7).
- **Salida:** array de etiquetas predichas (argmax de los puntajes).

**Por qué existe:** Línea de base de lógica difusa pura. Muestra el desempeño sin ningún aprendizaje.

### Función `evaluate_pure_fis()`

**Qué hace:** Construye y evalúa los sistemas A, B y C del FIS Puro, guarda métricas y gráficas.

**Proceso:** Para cada sistema, construye MFs uniformes, genera reglas por clustering, instancia `PureSugenoFIS`, evalúa en Validation y Test, mide tiempo de inferencia, genera matriz de confusión en `figures/avance1/fis_cm_sys_{sistema}.png`.

**Salida:** Lista de diccionarios con métricas. Guarda `results/fis_metrics.csv` y `results/fis_metrics.json`.
**Por qué existe:** Punto de entrada completo para el FIS Puro.

### Métricas reales FIS Puro (Test)

| Sistema | Reglas | Accuracy | Macro F1 | Parámetros |
|---------|--------|----------|----------|------------|
| A | 66 | 0.6705 | 0.6372 | 0 |
| B | 110 | 0.9227 | 0.9214 | 0 |
| C | 154 | 0.9455 | 0.9442 | 0 |

### Bloque `if __name__ == "__main__"`

Ejecuta `evaluate_pure_fis()` e imprime resultados en JSON.

---

## 4. src/anfis_pytorch.py

Archivo: `src/anfis_pytorch.py`

### Clase `ANFISNetwork(nn.Module)`

**Qué hace:** Implementa una red neuro-difusa Takagi-Sugeno-Kang vectorizada con 5 capas, máscara de poda binaria y espacio logarítmico para evitar underflow.

**Entrada (constructor):**
- `num_terms` (int): número de términos por variable.
- `antecedent_terms` (np.ndarray): términos por regla, forma (n_reglas, 7).
- `rule_classes` (np.ndarray): cultivo por regla, forma (n_reglas,).
- `init_centers` (np.ndarray): centros iniciales, forma (7, num_terms).
- `init_sigmas` (np.ndarray): anchos iniciales, forma (7, num_terms).
- `rule_mask` (np.ndarray, optional): máscara binaria de reglas, forma (n_reglas,). Si `None`, todas activas.
- `num_classes` (int, default 22).
- `order` (int, default 1): orden Sugeno (0 o 1).
- `sigma_min_ratio` (float, default 0.02): ratio mínimo de ancho de campana.

**Parámetros internos:**
- `centers_norm` (nn.Parameter): centros normalizados a [0, 1] relativos a U.
- `sigmas_norm` (nn.Parameter): sigmas normalizados, clamp a `sigma_min_ratio`.
- `consequent_weights` (nn.Parameter): pesos consecuentes, forma (n_reglas, 22, 8) para orden 1 (7 variables + bias).

**Propiedad `centers_phys`:** Devuelve centros en unidades físicas reales.
**Propiedad `sigmas_phys`:** Devuelve sigmas en unidades físicas reales.
**Método `clamp_premise_params()`:** Mantiene centros en [0, 1] y sigmas >= `sigma_min_ratio`.
**Método `set_rule_mask(mask)`:** Actualiza la máscara de reglas activas.
**Método `set_mf_params_phys(centers_phys, sigmas_phys)`:** Asigna parámetros premisa en unidades físicas.
**Método `active_rules_count()`:** Devuelve cuántas reglas están activas (máscara > 0.5).
**Método `active_trainable_params()`:** Cuenta parámetros premisa + consecuentes solo de reglas activas.

**Método `forward(x)` (las 5 capas):**
1. **Capa 1 (Fuzzificación):** Calcula log-membresías Gaussianas en unidades físicas.
2. **Capa 2 y 3 (Reglas + normalización):** Selecciona reglas activas, suma log-membresías por regla, aplica `softmax` para normalizar fuerzas.
3. **Capas 4 y 5 (Consecuentes + veredicto):** Calcula salida lineal Sugeno por regla y cultivo, combina con fuerzas normalizadas, devuelve logits (n_muestras, 22).

**Entrada:** tensor (batch_size, 7).
**Salida:** tensor (batch_size, 22) con logits.
**Por qué existe:** Es el cerebro híbrido del proyecto. Combina reglas difusas legibles con aprendizaje automático.

### Función `build_anfis_system(system_name, X_train, y_train, num_classes=22, order=1, seed=SEED)`

**Qué hace:** Crea una `ANFISNetwork` inicializada para el Sistema A, B o C.

**Entrada:**
- `system_name` (str): "A", "B" o "C".
- `X_train`, `y_train`: datos de entrenamiento para clustering.
- `num_classes`, `order`, `seed`: configuración adicional.

**Proceso:** Obtiene el número de términos del sistema, construye MFs uniformes, genera reglas por clustering y instancia `ANFISNetwork`.

**Salida:** Objeto `ANFISNetwork` listo para entrenar.
**Por qué existe:** Facilita crear sistemas ANFIS para cualquiera de las 3 granularidades.

### Función `train_anfis(model, X_tr, y_tr, X_va, y_va, epochs=30, batch_size=32, lr=0.01, weight_decay=1e-4, seed=SEED)`

**Qué hace:** Entrena una `ANFISNetwork` con Adam y CrossEntropyLoss, monitorea Validation y aplica `clamp_premise_params()` después de cada batch.

**Entrada:**
- `model`: instancia de `ANFISNetwork`.
- `X_tr`, `y_tr`: datos de entrenamiento.
- `X_va`, `y_va`: datos de validación.
- `epochs` (int, default 30).
- `batch_size` (int, default 32).
- `lr` (float, default 0.01).
- `weight_decay` (float, default 1e-4).
- `seed` (int, default SEED).

**Proceso:** Crea `DataLoader` sobre Train, optimizador Adam, y itera épocas. Después de cada paso de optimización, clampa los parámetros premisa para respetar los límites físicos.

**Salida:** Diccionario con `train_losses`, `val_losses`, `val_f1s`, `val_f1_final`, `val_acc_final`, `train_time_s`, `ms_per_epoch`.
**Por qué existe:** Función de entrenamiento reusable tanto para ANFIS sin GA como para el optimizador genético.

### Función `evaluate_anfis_no_ga(epochs=30, batch_size=32, lr=0.01, weight_decay=1e-4, order=1)`

**Qué hace:** Entrena y evalúa ANFIS sin GA para los sistemas A, B y C, guarda métricas y gráficas.

**Proceso:** Para cada sistema, construye el ANFIS, entrena 30 épocas, evalúa en Test, mide tiempo de inferencia, genera curva de pérdida y matriz de confusión.

**Salida:** Lista de diccionarios con métricas. Guarda `results/anfis_no_ga_metrics.csv` y `results/anfis_no_ga_metrics.json`.
**Por qué existe:** Punto de entrada completo para ANFIS sin optimización genética.

### Métricas reales ANFIS sin GA (Test)

| Sistema | Reglas | Accuracy | Macro F1 | Parámetros |
|---------|--------|----------|----------|------------|
| A | 66 | 0.9045 | 0.9018 | 11,658 |
| B | 110 | 0.9841 | 0.9840 | 19,430 |
| C | 154 | 0.9682 | 0.9682 | 27,202 |

### Bloque `if __name__ == "__main__"`

Ejecuta `evaluate_anfis_no_ga()` e imprime resultados en JSON.

---

## 5. src/ga_optimizer.py

Archivo: `src/ga_optimizer.py`

### Constante `BATCH_CHOICES`

`[16, 32, 64, 128]` — tamaños de lote permitidos para el gen de batch_size.

### Función `parse_weights(w_str)`

**Qué hace:** Parsea una cadena "w1,w2,w3" en una tupla de 3 floats.

**Entrada:** String con 3 valores separados por comas.
**Salida:** Tupla de 3 floats.
**Por qué existe:** Permite configurar los pesos del fitness desde la línea de comandos.

### Función `repair_monotonic_centers(centers, u_min, u_max, min_gap_ratio=0.02)`

**Qué hace:** Repara centros para que sean estrictamente monotonía dentro de [U_min, U_max] con separación mínima.

**Entrada:**
- `centers` (np.ndarray): centros crudos, forma (7, K).
- `u_min`, `u_max` (np.ndarray): límites del universo, forma (7,).
- `min_gap_ratio` (float, default 0.02): separación mínima como ratio del ancho del universo.

**Proceso:** Clipa centros al rango, ordena cada fila, impone separación mínima entre centros consecutivos, y ajusta los extremos si se salen del rango.

**Salida:** Array reparado de forma (7, K).
**Por qué existe:** Evita centros fuera de orden o fuera del rango físico, que romperían la interpretabilidad.

### Clase `ChromosomeCodec`

**Qué hace:** Codifica, decodifica y repara el cromosoma de 3 bloques del ANFIS-GA.

**Entrada (constructor):**
- `num_terms` (int): número de términos del sistema.
- `num_rules` (int): número total de reglas iniciales.
- `rule_classes` (np.ndarray): clase de cada regla, necesaria para medir cobertura.
- `enforce_full_class_coverage` (bool): si `True`, la decodificación repara la máscara.
- `rule_priorities` (np.ndarray): peso de clúster de cada regla; decide qué reglas se reactivan.
- `num_classes` (int): 22.

**Atributos importantes:**
- `n_hyper = 3`, `n_centers = 7 * num_terms`, `n_sigmas = 7 * num_terms`, `n_mask = num_rules`.
- `num_genes = 3 + 14*num_terms + num_rules`.
- `c_start`, `s_start`, `m_start`: índices de inicio de cada bloque.

**Método `build_gene_specs()`:**
- **Salida:** Tupla `(gene_space, gene_type)` para PyGAD. Define rangos de cada gen (log10(lr) en [-4,-2], batch_idx en {0,1,2,3}, log10(wd) en [-6,-2], centros en [U_min, U_max], sigmas en [sigma_min, sigma_max], máscara en {0,1}).

**Método `decode_and_repair(solution)`:**
- **Entrada:** array crudo de genes.
- **Proceso:** Decodifica bloque 1 (hiperparámetros), repara bloque 2 (centros y sigmas), valida bloque 3 (máscara, al menos 1 regla activa), computa `p_invalid`.
- **Salida:** Tupla `(hyper, centers, sigmas, mask, p_invalid, repaired_vec)`.

**Método `decode_with_info(solution)`:**
- **Entrada:** array crudo de genes.
- **Proceso:** Igual que `decode_and_repair`, pero además calcula la cobertura por clase antes y después de reparar y registra qué reglas se reactivaron.
- **Salida:** Tupla `(hyper, centers, sigmas, mask, p_invalid, repaired_vec, info)` con `info = {"uncovered_before", "uncovered_after", "reactivated"}`.
- **Por qué existe:** Permite auditar la Tarea 1 (cobertura por cultivo) y reutilizar el mismo cromosoma con y sin reparación.

**Método `create_initial_population(pop_size, init_centers, init_sigmas, seed)`:**
- **Entrada:** tamaño de población, centros y sigmas iniciales, semilla.
- **Proceso:** Individuo 0 es línea de base con todas las reglas activas. El resto se genera con variación controlada y probabilidades de retener reglas decrecientes.
- **Salida:** array de forma (pop_size, num_genes).
- **Por qué existe:** Crea una población inicial diversa y estructuralmente válida.

### Función `build_ga_anfis_model(num_terms, ant_terms, rule_cls, centers, sigmas, mask, num_classes, freeze_premises=True)`

**Qué hace:** Instancia una `ANFISNetwork` configurada por un cromosoma GA.

**Entrada:** Parámetros del sistema, geometría MF, máscara de reglas, número de clases.
**Salida:** Objeto `ANFISNetwork`. Si `freeze_premises=True`, los centros y sigmas no se entrenan (solo las consecuencias).
**Por qué existe:** Permite crear modelos ANFIS con la geometría propuesta por cada individuo GA.

### Función `run_single_ga(system_name, seed, pop_size, num_generations, epochs_fast, epochs_final, weights, tag_suffix="")`

**Qué hace:** Ejecuta una corrida completa de PyGAD: optimización en Validation, reentrenamiento final del mejor cromosoma y evaluación única en Test.

**Entrada:**
- `system_name` (str): "A", "B" o "C".
- `seed` (int): semilla de la corrida.
- `pop_size` (int): tamaño de población.
- `num_generations` (int): número de generaciones.
- `epochs_fast` (int): épocas rápidas para evaluar cada candidato (default 6).
- `epochs_final` (int): épocas completas para reentrenar el mejor (default 30).
- `weights` (tuple): `(w1, w2, w3)` del fitness (default 0.75, 0.15, 0.10).
- `tag_suffix` (str): sufijo para nombres de archivo.

**Proceso:**
1. Carga datos sin escalado (unidades físicas).
2. Construye MFs y reglas por clustering.
3. Crea códec, espacio de genes y población inicial.
4. Configura PyGAD con selección torneo K=3, elitismo 2, cruce uniforme, mutación adaptativa [25%, 5%].
5. En cada generación: repara población en pista (`on_generation`), registra mejor y fitness medio.
6. Al final: toma el mejor cromosoma, reentrena desde cero con `epochs_final` (30), evalúa una sola vez en Test.
7. Genera gráficas de convergencia y MFs antes/después, matriz de confusión y extrae reglas legibles.

**Salida:** Diccionario con claves: `model`, `system`, `num_terms`, `seed`, `weights_tag`, `pop_size`, `num_generations`, `best_fitness_val`, `best_lr`, `best_batch_size`, `best_weight_decay`, `initial_rules`, `active_rules`, `rule_reduction_pct`, `trainable_params`, `total_params_unpruned`, `val_accuracy`, `val_macro_f1`, `test_accuracy`, `test_macro_f1`, `ga_time_s`, `final_retrain_s`, `inference_ms_per_sample`, `best_fitness_history`, `mean_fitness_history`.
**Por qué existe:** Es el núcleo del optimizador evolutivo. Aísla Test de la evolución y garantiza evaluación honesta.

### Resultado real del modo rápido (`--quick`, Sistema B, seed 10)

> Este modo es una **prueba de humo**: sirve para verificar que el optimizador corre, no para reportar resultados. El resultado que se presenta en el Avance 2 es el de la libreta (tabla siguiente).

| Métrica | Valor |
|---------|-------|
| active_rules | 45 de 110 |
| rule_reduction_pct | 59.09 |
| trainable_params | 7,990 |
| test_accuracy | 0.9614 |
| test_macro_f1 | 0.9615 |
| ga_time_s | 110.78 |
| inference_ms_per_sample | 0.000794 |

### Resultado real de la libreta (`02_avance2_mlp_fis_anfis.ipynb`, Sistema B, seed 42)

| Métrica | Valor |
|---------|-------|
| Configuración | pop=15, gen=15, 6 épocas rápidas + 30 finales |
| active_rules | 43 de 110 |
| rule_reduction_pct | 60.91 |
| trainable_params | 7,638 (incluye 70 premisas congeladas; 7,568 consecuentes ajustados) |
| total_params_unpruned | 19,430 |
| val_macro_f1 | 0.9705 |
| test_accuracy | 0.9705 |
| test_macro_f1 | 0.9703 |
| best_fitness_val | 0.8538 (evaluación rápida, no es el F1) |
| ga_time_s | 141.41 |
| inference_ms_per_sample | 0.00133 |

### Función `summarize_runs(runs)`

**Qué hace:** Agrupa resultados por (sistema, pesos) y calcula promedio y desviación estándar (μ ± σ).

**Entrada:** lista de diccionarios de corridas.
**Salida:** lista de resúmenes agrupados.
**Por qué existe:** Permite reportar estabilidad Across 5 semillas.

### Función `main()`

**Qué hace:** Punto de entrada de línea de comandos. Parsea argumentos (`--systems`, `--seeds`, `--pop`, `--gen`, `--epochs-fast`, `--epochs-final`, `--pareto-weights`, `--quick`, `--tag`), ejecuta corridas, guarda JSON/CSV en `results/`, construye el Frente de Pareto y imprime resumen.

**Argumentos principales:**
- `--quick`: prueba de humo (Sistema B, 1 semilla, pop=15, gen=15).
- `--pareto-weights`: lista de tuplas "w1,w2,w3" para barrido de Pareto.

**Por qué existe:** Permite ejecutar el optimizador desde la terminal con `uv run python -m src.ga_optimizer`.

---

## 6. src/explainability.py

Archivo: `src/explainability.py`

### Diccionario `FEATURE_ES`

Mapea nombres técnicos a nombres en español: `N`→`N`, `P`→`P`, `K`→`K`, `temperature`→`Temperatura`, `humidity`→`Humedad`, `ph`→`pH`, `rainfall`→`Precipitación`.

### Función `plot_ga_convergence(best_histories, mean_histories, output_path, title="...")`

**Qué hace:** Dibuja curvas de convergencia del mejor fitness y el fitness medio de la población a través de las generaciones.

**Entrada:**
- `best_histories`: secuencia de secuencias de fitness (una por semilla).
- `mean_histories`: secuencia de secuencias de fitness medio (una por semilla).
- `output_path`: ruta del archivo PNG de salida.
- `title`: título del gráfico.

**Salida:** Archivo PNG en `figures/avance1/`. No devuelve valor.
**Por qué existe:** Visualiza cómo mejora el algoritmo genético generación tras generación.

### Función `plot_mfs_before_after(init_centers, init_sigmas, opt_centers, opt_sigmas, num_terms, output_path, features=("N", "P", "humidity", "rainfall"), system_name="B")`

**Qué hace:** Compara las funciones de membresía iniciales (uniformes) contra las optimizadas por PyGAD para 4 variables clave.

**Entrada:** Centros y sigmas iniciales y optimizados, número de términos, ruta de salida, características a graficar y nombre del sistema.
**Salida:** Archivo PNG en `figures/avance1/` con 4 subgráficos (una por variable).
**Por qué existe:** Verifica que la optimización genética no deforme las campanas de forma absurda (evita overfitting).

### Función `extract_readable_rules(model, X_ref, le, system_name, output_path, top_per_crop=2)`

**Qué hace:** Extrae reglas difusas activas en texto legible, clasificadas por fuerza de disparo media, para cada cultivo.

**Entrada:**
- `model`: `ANFISNetwork` entrenado.
- `X_ref`: datos de referencia (Validation, nunca Test).
- `le`: `LabelEncoder` con los nombres de los 22 cultivos.
- `system_name`: "A", "B" o "C".
- `output_path`: ruta del archivo TXT de salida.
- `top_per_crop` (int, default 2): cuántas reglas mostrar por cultivo.

**Proceso:** Calcula fuerzas de disparo medias sobre Validation, identifica reglas activas, y para cada cultivo selecciona las reglas con mayor fuerza que estén asociadas a ese cultivo o cuya consecuencia aprendida lo favorezca.

**Salida:** Archivo TXT en `results/` con formato:
```
=== REGLAS DIFUSAS EXTRAÍDAS — ANFIS + PyGAD (Sistema B) ===
Reglas activas sobrevivientes: 43 / 110

[Arroz] (reglas asociadas activas: 3)
  - Regla #045 (w_bar=0.8234, clase_consecuente=Arroz): SI N es Alto (95.0) Y Humedad es Alta (80.0) ... ENTONCES Arroz
```
**Por qué existe:** Traduce el modelo interno en reglas que un humano puede leer y validar.

### Función `plot_pareto_front(records, output_path, dt_leaves=34, dt_f1=0.986)`

**Qué hace:** Dibuja el Frente de Pareto: Reglas Activas vs Macro F1 en Test, con referencia del Árbol de Decisión (34 hojas, F1=0.986).

**Entrada:**
- `records`: lista de diccionarios con `family`, `label`, `active_rules`, `test_macro_f1`.
- `output_path`: ruta del PNG.
- `dt_leaves` (int, default 34): hojas del Árbol de Decisión.
- `dt_f1` (float, default 0.986): F1 del Árbol de Decisión.

**Salida:** Archivo PNG en `figures/avance1/pareto_front.png`.
**Por qué existe:** Muestra el equilibrio entre precisión y simplicidad.

### Función `build_pareto_from_results(results_glob="results/ga_results_*.json")`

**Qué hace:** Agrega resultados de FIS Puro, ANFIS sin GA y ANFIS + PyGAD en un solo Frente de Pareto.

**Entrada:** patrón de glob para archivos JSON de resultados GA.
**Proceso:** Lee `fis_metrics.json`, `anfis_no_ga_metrics.json` y todos los archivos `ga_results_*.json`, construye registros unificados y llama a `plot_pareto_front`.
**Salida:** Archivo `figures/avance1/pareto_front.png`.
**Por qué existe:** Genera la gráfica comparativa final de todas las familias de modelos.

### Función `main()`

**Qué hace:** Punto de entrada de línea de comandos para regenerar el Frente de Pareto desde los resultados guardados.

**Argumento:** `--results-glob` (default `"results/ga_results_*.json"`).
**Por qué existe:** Permite regenerar gráficas XAI sin reentrenar modelos.

**Comando de ejecución:** `uv run python -m src.explainability`

---

## 7. src/kmeans_rules.py

Archivo: `src/kmeans_rules.py`

Módulo nuevo que hace visible el origen de las reglas: para los **22 cultivos** exporta los centroides con sus términos lingüísticos y genera una figura por cultivo (dispersión K-Means + tabla 5×7) más una vista general.

### Función `extract_crop_centroids(X_train_raw, y_train, label_encoder, num_terms, mf_centers, term_labels, feature_cols=FEATURE_COLS, feature_labels=None, seed=SEED)`

**Qué hace:** Ejecuta K-Means por cultivo y devuelve una fila por centroide con sus valores físicos, sus 7 términos y la regla completa.

**Entrada:**
- `X_train_raw` (np.ndarray): Train en unidades físicas, forma (n, 7).
- `y_train` (np.ndarray): etiquetas codificadas.
- `label_encoder` (LabelEncoder): codificador con los nombres de los 22 cultivos.
- `num_terms` (int): clústeres/términos por cultivo.
- `mf_centers` (np.ndarray): centros de las campanas, forma (7, num_terms).
- `term_labels` (secuencia): etiquetas lingüísticas.
- `feature_cols`, `feature_labels`, `seed`: nombres, etiquetas en español y semilla.

**Proceso:** Reutiliza `cluster_crop_centroids` de `src/fis_sugeno.py`, traduce cada centroide al término más cercano y arma `SI ... ENTONCES <cultivo>`.

**Salida:** `DataFrame` con `cultivo`, `grupo`, los 7 valores físicos, los 7 `termino_*` y `regla`.
**Por qué existe:** Deja trazable, fila por fila, de qué parcela típica sale cada regla.

### Función `plot_crop_kmeans_figure(df_crop, crop, X_crop_raw, feature_labels, term_labels, output_path, num_terms, seed=SEED, feature_cols=FEATURE_COLS, system_name="B", csv_name="avance2_fis_centroids_B.csv")`

**Qué hace:** Guarda la figura de un cultivo con dos paneles: a la izquierda la dispersión PCA de sus parcelas de Train coloreadas por clúster y los centroides marcados con ★; a la derecha la tabla 5×7 de términos.

**Salida:** Ruta del PNG `figures/avance2/avance2_fis_kmeans_<cultivo>.png`.
**Por qué existe:** Muestra de dónde salen las reglas: el agrupamiento real y su traducción lingüística en una sola imagen.

### Función `plot_crop_terms_table(df_crop, crop, feature_labels, term_labels, output_path, feature_cols=FEATURE_COLS, system_name="B", csv_name="avance2_fis_centroids_B.csv")`

**Qué hace:** Guarda solo la tabla 5×7 de términos de un cultivo (una fila por centroide), sin dispersión.

**Salida:** Ruta del PNG indicada en `output_path`.
**Por qué existe:** Variante ligera para imprimir las reglas de un cultivo sin el panel de K-Means.

### Función `plot_all_crops_overview(df, X_train_raw, y_train, label_encoder, term_labels, output_path, num_terms, seed=SEED, system_name="B", ncols=5)`

**Qué hace:** Guarda una vista general con la proyección K-Means de los 22 cultivos en una rejilla; cada panel muestra las parcelas coloreadas por clúster y sus centroides como ★.

**Salida:** Ruta del PNG `figures/avance2/avance2_fis_kmeans_all_crops.png`.
**Por qué existe:** Es la única figura de K-Means que se muestra inline en el cuaderno; permite comparar los 22 agrupamientos de un golpe.

### Función `plot_all_crops_rules_overview(df, feature_labels, term_labels, output_path, feature_cols=FEATURE_COLS, system_name="B", ncols=5)`

**Qué hace:** Guarda una rejilla con la matriz de términos de cada cultivo: cada panel tiene una fila por centroide/regla y una columna por variable, coloreada por término lingüístico.

**Salida:** Ruta del PNG `figures/avance2/avance2_fis_kmeans_rules_all_crops.png`.
**Por qué existe:** Muestra de un golpe todas las reglas de los 22 cultivos, sin la dispersión de parcelas.

### Función `generate_kmeans_rule_artifacts(...)`

**Qué hace:** Orquesta el módulo completo: construye el `DataFrame`, escribe `results/avance2_fis_centroids_B.csv`, genera las 22 figuras por cultivo y la vista general.

**Salida:** Diccionario con `dataframe`, `csv`, `figures` (lista de rutas) y `overview`.
**Por qué existe:** Permite regenerar todos los artefactos con una sola llamada, desde el cuaderno o desde la línea de comandos.

**Comando de ejecución:** `uv run python -m src.kmeans_rules`

---

## 8. src/__init__.py

Archivo: `src/__init__.py`

**Contenido:** Solo el docstring `"""Modular package for Crop Recommendation Neuro-Fuzzy + GA system."""`.
**Por qué existe:** Convierte la carpeta `src/` en un paquete de Python importable, permitiendo usar `from src.data_loader import ...` desde cualquier módulo.

---

## 9. src/coverage.py

Archivo: `src/coverage.py`

### Función `active_rules_per_class(mask, rule_classes, num_classes=22)`

**Qué hace:** Cuenta cuántas reglas activas pertenecen a cada cultivo.

**Entrada:** `mask` (0/1 por regla), `rule_classes` (clase de cada regla) y `num_classes`.
**Salida:** Array de 22 enteros.
**Por qué existe:** Es la métrica base de la Tarea 1: un cultivo con 0 reglas queda sin explicación.

### Función `uncovered_classes(mask, rule_classes, num_classes=22)`

**Qué hace:** Devuelve el número de cultivos con cero reglas activas.
**Por qué existe:** Es el término que penaliza el fitness (`-5.0 * uncovered`).

### Función `repair_full_class_coverage(mask, rule_classes, num_classes=22, priorities=None)`

**Qué hace:** Reactiva reglas hasta que las 22 clases tengan al menos una.

**Proceso:** Para cada clase sin cobertura, activa la regla de mayor prioridad (peso de clúster) que pertenezca a esa clase. Si no hay prioridades, usa el orden natural.
**Salida:** `(mask_reparada, reglas_reactivadas)`.
**Por qué existe:** Garantiza `uncovered_classes == 0` sin repetir el GA.

### Función `rule_priorities_from_clusters(...)`

**Qué hace:** Deriva la prioridad de cada regla a partir del peso del clúster que la originó.
**Por qué existe:** Al reparar conviene reactivar primero las reglas que representan más parcelas.

---

## 10. src/final_experiments.py

Archivo: `src/final_experiments.py`

### Clase `ExperimentConfig`

Configuración inmutable del protocolo. Presets: `fast()`, `standard()` y `full()`; `with_overrides(**kwargs)` cambia solo los campos indicados.

| Campo | `fast` | `standard` | `full` |
|---|---|---|---|
| `n_splits` | 5 | 5 | 5 |
| `seeds` | `(10,)` | `(10,)` | `(10,20,30,40,50)` |
| `pop_ann` / `gen_ann` | 8/8 | 12/10 | 30/50 |
| `pop_fis` / `gen_fis` | 12/10 | 15/15 | 30/50 |
| `pop_anfis` / `gen_anfis` | 6/6 | 15/15 | 30/50 |
| `lambda_cov` | 5.0 | 5.0 | 5.0 |

### Funciones de una corrida

- `run_mlp_baseline(split, seed, epochs=30)` — MLP 64-32 sobre Train interno escalado.
- `run_decision_tree_baseline(split, seed, max_leaf_nodes=34)` — cota de interpretabilidad.
- `run_fis_baseline(split, system, seed, rules=None)` — FIS puro sin entrenamiento.
- `run_anfis_baseline(split, system, seed, epochs=30, rules=None)` — ANFIS con Adam.
- `run_ga_ann(split, seed, pop_size, num_generations, epochs_fast, epochs_final)` — GA de 8 genes.
- `run_ga_fis(split, system, seed, pop_size, num_generations, weights, lambda_cov, enforce_full_class_coverage=True, rules=None)` — GA de MFs + máscara, sin gradiente.
- `run_ga_anfis(split, system, seed, pop_size, num_generations, epochs_fast, epochs_final, weights, lambda_cov, enforce_full_class_coverage=True, rules=None, ...)` — GA de hiperparámetros + MFs + máscara, con reentrenamiento final.
- `run_coverage_ablation(...)` y `run_avance2_coverage_case_study(...)` — comparaciones antes/después de reparar.
- `run_final_pipeline(config, tag, force=False)` — orquesta todo, escribe checkpoints y artefactos.
- `build_summary`, `build_coverage_report`, `add_pareto_flag`, `run_statistical_tests`, `build_artifacts` — tablas y figuras.
- `assert_no_leakage(folds)` — aborta si Train/Val/Test se solapan.

### Clase `RunCheckpoint`

Guarda `{config, runs}` en `results/final_runs_<tag>.json`. `find(key)` recupera un modelo ya hecho y `add(record)` lo persiste de forma atómica.

### Nota sobre `FIS Puro`

Como no tiene parámetros entrenados por gradiente, se reportan parámetros estructurales `14·M + active_rules·22` (centros + anchuras + consecuentes), no parámetros ajustados.

---

## 11. src/final_figures.py

Archivo: `src/final_figures.py`

- `plot_kfold_boxplot(runs_df, output_path)` — media ± desviación de Macro F1 por familia, ordenada de peor a mejor.
- `plot_pareto_abc(pareto_df, dt_leaves, dt_f1, output_path)` — reglas activas vs F1 de Validation, con el árbol como referencia.
- `plot_class_coverage(ablation, class_names, output_path)` — mapa de cobertura: una fila por cultivo y un cuadrado por regla, antes y después de reparar; a la derecha, el F1 de los cultivos afectados.
- `plot_convergence_multiseed(histories, output_path)` — media ± 1 desviación de la mejor aptitud por generación.

Las cuatro figuras usan títulos en lenguaje llano (por ejemplo, «¿Cuánta precisión cuesta simplificar?») y la paleta Gruvbox sobre fondo blanco.

---

El siguiente documento (`07_flujo_del_codigo.md`) explica el pipeline completo de extremo a extremo.
