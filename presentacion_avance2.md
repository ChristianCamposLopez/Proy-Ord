# Presentación — Segunda Sesión de Avances (3 y 4 de diciembre de 2026)

**Sistema híbrido neuro-difuso para la recomendación interpretable de cultivos**

*Proyecto Final — Computación Flexible*
*Borrador en Markdown — refinar antes de usar*

**Cuaderno fuente:** `02_avance2_mlp_fis_anfis.ipynb` (libreta autocontenida, 16 celdas de código, ejecución sin errores)

**Paleta visual sugerida (Gruvbox claro):**
- Fondo: `#fbf1c7`
- Texto principal: `#3c3836`
- Acento azul: `#458588`
- Acento verde: `#79740e`
- Acento rojo: `#9d0006`
- Acento naranja: `#d65d0e`
- Acento púrpura: `#8f3f71`

---

## Diapositiva 1 — Título

**Título:** Recomendación interpretable de cultivos con redes neuronales, lógica difusa y algoritmos genéticos

**Subtítulo:** Avance 2 — Sistema híbrido neuro-difuso evolutivo

**Contexto del problema:**
- 2,200 parcelas reales de cultivos
- 7 medidas de suelo y clima: Nitrógeno (N), Fósforo (P), Potasio (K), Temperatura, Humedad, pH, Precipitación
- 22 cultivos posibles como objetivo
- Partición fija: 60 % Entrenamiento (1,320) / 20 % Validación (440) / 20 % Prueba (440), semilla 42

**Cuaderno fuente:** `02_avance2_mlp_fis_anfis.ipynb` — todos los resultados mostrados se generaron ejecutando esta libreta de principio a fin.

---

## Diapositiva 2 — Objetivos de la Segunda Sesión

**Meta principal:**

> Demostrar que los tres componentes del proyecto —red neuronal, sistema difuso y algoritmo genético— ya están implementados y evaluados de forma independiente.

**¿Qué se demostró?**

| Pilar | Qué se hizo |
|-------|-------------|
| **Red neuronal** | Arquitectura implementada, entrenada y probada con datos reales (7 entradas, 22 salidas). |
| **Sistema difuso** | Reglas generadas automáticamente con K-Means, funciones de membresía y ejemplos de inferencia paso a paso. |
| **Algoritmo genético** | Cromosoma, función de aptitud y poda de reglas funcionando sobre el sistema difuso. |

**¿Por qué es importante?**
Un agrónomo necesita saber **por qué** se recomienda un cultivo, no solo recibir una orden ciega. La explicabilidad convierte una "caja negra" en una recomendación confiable que se puede auditar en el campo.

**Archivo de referencia:** `02_avance2_mlp_fis_anfis.ipynb` — celda 4 y markdown de apertura.

---

## Diapositiva 3 — Entregable 1: Red neuronal (MLP y variantes ANN)

**Arquitectura implementada (MLP Base):**
- 7 entradas → Densa(64, ReLU) → Dropout(0.2) → Densa(32, ReLU) → Densa(22, Softmax)
- 3,318 parámetros entrenables

**Hiperparámetros (MLP Base):**
- Optimizador: Adam, tasa de aprendizaje 0,001
- Tamaño de lote: 32
- Épocas: 30
- Función de pérdida: entropía cruzada categórica

**Estrategia de entrenamiento:**
- Se entrena solo sobre Train; Validation se usa para monitorear cada época
- Test se usa **una sola vez** para la estimación oficial (ANN-3), nunca durante el entrenamiento ni la selección
- Después se calcula un **Test exploratorio** solo para comparar las demás variantes; no se usa para elegir
- Las curvas de Train se miden **sin dropout** para compararlas con Validation; con dropout activo la pérdida de Train se ve artificialmente más alta
- `MinMaxScaler` ajustado solo sobre Train

**Resultados en Test (MLP Base):**
- Accuracy: 0,9591
- Macro F1: 0,9587
- Tiempo de entrenamiento: ≈0,9 s (30 épocas, en esta ejecución)

**Exploración de 6 arquitecturas ANN adicionales:**
Todas se entrenaron 30 épocas con `ReduceLROnPlateau` sobre `val_loss`. La selección se hizo **solo por Validation**. La ganadora se evaluó en Test y, además, se calculó un **Test exploratorio** para las demás solo para comparar; ese Test exploratorio **no se usó para elegir**.

| Modelo | Capas | Activación | Normalización | Dropout | Optimizador | lr | lote | Parámetros | Val Macro F1 | Test Macro F1 |
|--------|-------|------------|---------------|---------|-------------|----|------|------------|--------------|---------------|
| MLP Base | [64, 32] | ReLU | — | 0.20 | Adam | 1e-3 | 32 | 3,318 | 0,9452 | 0,9587 |
| ANN-1 | [64, 32] | ReLU | — | 0.00 | Adam | 3e-3 | 16 | 3,318 | 0,9682 | 0,9817† |
| ANN-2 | [128, 64] | GELU | BatchNorm1d | 0.10 | AdamW | 3e-3 | 16 | 11,094 | 0,9749 | 0,9794† |
| **ANN-3** | **[128, 64, 32]** | **LeakyReLU** | **BatchNorm1d** | **0.10** | **AdamW** | **5e-3** | **16** | **12,534** | **0,9797** | **0,9863** |
| ANN-4 | [128, 64] | ReLU | BatchNorm1d | 0.15 | RMSprop | 2e-3 | 16 | 11,094 | 0,9748 | 0,9794† |
| ANN-5 | [128, 64] | ReLU | BatchNorm1d | 0.10 | SGD | 1e-2 | 32 | 11,094 | 0,9713 | 0,9745† |
| ANN-6 | [32, 32] | GELU | — | 0.00 | AdamW | 5e-3 | 16 | 2,038 | 0,9659 | 0,9794† |

> **† Test exploratorio:** se calculó después de la selección, solo para comparar el comportamiento de las variantes. No se usó para elegir; la elección oficial fue por Validation y la estimación final es la de ANN-3. Ver `results/avance2_mlp_tuning_exploratorio.csv`.

**Costo computacional de cada arquitectura (medido en esta ejecución):**

| Modelo | Neuronas por capa | Kernel denso (forma) | Memoria (KB) | Entreno (s) | Inferencia (ms/muestra) |
|--------|-------------------|----------------------|--------------|-------------|--------------------------|
| MLP Base | 7 → 64 → 32 → 22 | 7×64 · 64×32 · 32×22 | 12,96 | 0,9 | 0,00053 |
| ANN-1 | 7 → 64 → 32 → 22 | 7×64 · 64×32 · 32×22 | 12,96 | 1,3 | 0,00015 |
| ANN-2 | 7 → 128 → 64 → 22 | 7×128 · 128×64 · 64×22 | 44,84 | 2,5 | 0,00028 |
| **ANN-3** | **7 → 128 → 64 → 32 → 22** | **7×128 · 128×64 · 64×32 · 32×22** | **50,72** | **2,7** | **0,00032** |
| ANN-4 | 7 → 128 → 64 → 22 | 7×128 · 128×64 · 64×22 | 44,84 | 1,9 | 0,00026 |
| ANN-5 | 7 → 128 → 64 → 22 | 7×128 · 128×64 · 64×22 | 44,84 | 1,0 | 0,00028 |
| ANN-6 | 7 → 32 → 32 → 22 | 7×32 · 32×32 · 32×22 | 7,96 | 1,5 | 0,00020 |

> **Nota:** en una MLP no hay “kernel espacial” como en una CNN. El kernel de una capa densa es su **matriz de pesos**; por eso se reporta su forma (`7×64`), no un tamaño de ventana.

**¿Por qué ANN-3 ganó?**
- Mayor Macro F1 en Validation (0,9797) sin ser el modelo más grande ni el más pequeño.
- Equilibrio entre profundidad (3 capas), estabilización (BatchNorm) y regularización (Dropout 0.10).
- En Test alcanzó **0,9863 de Macro F1**, igualando al Árbol de Decisión (0,9862) y superando al MLP Base en 2,76 puntos.
- Aunque ANN-1 tuvo un Test exploratorio alto (0,9817), su Validation fue menor (0,9682). Elegir por Test habría sido usar el examen final como examen de práctica; por eso la decisión se tomó con Validation.
- La figura `avance2_ann_vs_base.png` lo resume: ANN-3 mejora ≈+3,45 pp en Validation y ≈+2,76 pp en Test frente a la MLP Base, a cambio de ≈9,216 parámetros adicionales.

**Archivos de evidencia:**
- `results/avance2_mlp_metrics.json` — métricas MLP Base
- `results/avance2_mlp_tuning.csv` — comparativa oficial de las 7 ANN (Test solo para la seleccionada)
- `results/avance2_mlp_tuning_exploratorio.csv` — Test descriptivo para las 7 ANN (no se usa para seleccionar)
- `figures/avance2/avance2_mlp_curvas.png` — pérdida y Macro F1 del MLP por época
- `figures/avance2/avance2_mlp_learning_curves.png` — curvas de aprendizaje del MLP Base (Train sin dropout vs Validation)
- `figures/avance2/avance2_ann_tuning.png` — curvas de Validation y desempeño de las 7 ANN vs parámetros
- `figures/avance2/avance2_ann_best_learning_curves.png` — curvas de aprendizaje de ANN-3 (Train sin dropout vs Validation)
- `figures/avance2/avance2_ann_accuracy_vs_params.png` — Accuracy/F1 vs parámetros y F1 vs tiempo
- `figures/avance2/avance2_ann_vs_base.png` — mejora de cada variante frente a la MLP Base (puntos porcentuales) y costo en parámetros
- `figures/avance2/avance2_ann_optimizada_cm.png` — matriz de confusión de la MLP Optimizada (ANN-3)

---

## Diapositiva 4 — Entregable 2: Sistema difuso (FIS y ANFIS)

**Variables lingüísticas y universos de discurso:**

| Variable | Unidad | Universo | Términos (Sistema B) |
|----------|--------|----------|----------------------|
| N (nitrógeno) | kg/ha | [0, 140] | Muy Bajo, Bajo, Medio, Alto, Muy Alto |
| P (fósforo) | kg/ha | [5, 145] | Muy Bajo, Bajo, Medio, Alto, Muy Alto |
| K (potasio) | kg/ha | [5, 205] | Muy Bajo, Bajo, Medio, Alto, Muy Alto |
| Temperatura | °C | [8, 45] | Muy Bajo, Bajo, Medio, Alto, Muy Alto |
| Humedad | % | [14, 100] | Muy Bajo, Bajo, Medio, Alto, Muy Alto |
| pH | pH | [3.5, 10] | Muy Bajo, Bajo, Medio, Alto, Muy Alto |
| Precipitación | mm | [20, 300] | Muy Bajo, Bajo, Medio, Alto, Muy Alto |

**Funciones de membresía:**
- Campanas Gaussianas: $\mu(x) = e^{-(x-c)^2 / (2\sigma^2)}$
- Centros equidistantes; ancho inicial proporcional al rango de cada variable
- Visualizadas para las 7 variables en rejilla 2×4

**Reglas difusas (generadas automáticamente, no escritas a mano):**
- Sistema A: 66 reglas (3 términos × 22 cultivos)
- Sistema B: 110 reglas (5 términos × 22 cultivos)
- Sistema C: 154 reglas (7 términos × 22 cultivos)
- **Origen:** K-Means por cultivo sobre Train (60 muestras), `K` clústeres → centroide → término lingüístico más cercano
- **Duplicados:** el Sistema B tiene 86 patrones únicos de 110 (21,8 % duplicados); A tiene 28 de 66 y C, 128 de 154
- Formato: `SI N es Alto Y Humedad es Alta ENTONCES Arroz`

**Ejemplos de inferencia (Sistema B):**
- Muestra #151 (alta confianza): real `chickpea`, predicho `chickpea`, confianza 1,0000
- Muestra #134 (caso frontera): real `mothbeans`, predicho `blackgram`; puntajes 0,4394 vs 0,4389

**Resultados en Test:**
| Modelo | Reglas | Macro F1 Test | Parámetros |
|--------|--------|---------------|------------|
| FIS Puro (A) | 66 | 0,6372 | 0 |
| FIS Puro (B) | 110 | 0,9214 | 0 |
| FIS Puro (C) | 154 | 0,9442 | 0 |
| ANFIS sin GA (A) | 66 | 0,9018 | 11,658 |
| ANFIS sin GA (B) | 110 | 0,9840 | 19,430 |
| ANFIS sin GA (C) | 154 | 0,9682 | 27,202 |

**Archivos de evidencia:**
- `results/avance2_fis_metrics.csv` — métricas FIS Puro
- `results/avance2_anfis_metrics.csv` — métricas ANFIS sin GA
- `figures/avance2/avance2_fis_mfs_sys_B.png` — MFs del Sistema B (7 variables)
- `figures/avance2/avance2_fis_mfs_sys_{A,B,C}.png` — MFs iniciales
- `figures/avance2/avance2_fis_kmeans_<cultivo>.png` — dispersión PCA de K-Means (parcelas + centroides ★) y tabla 5×7 de términos (22 archivos, uno por cultivo)
- `figures/avance2/avance2_fis_kmeans_all_crops.png` — vista general: proyección K-Means de los 22 cultivos
- `figures/avance2/avance2_fis_kmeans_rules_all_crops.png` — vista general: matriz de términos (reglas) de los 22 cultivos
- `figures/avance2/avance2_fis_rule_base.png` — base completa de 110 reglas del Sistema B
- `figures/avance2/avance2_fis_rule_terms.png` — frecuencia de términos por variable
- `figures/avance2/avance2_anfis_mfs_{A,B,C}.png` — campanas antes y después de Adam

---

## Diapositiva 5 — Entregable 3: Algoritmo genético (PyGAD)

**Representación cromosómica:**
- 183 genes en 3 bloques:
  1. Hiperparámetros (3 genes): tasa de aprendizaje, tamaño de lote, decaimiento de pesos
  2. Geometría de campanas (70 genes): 35 centros + 35 anchos (7 variables × 5 términos)
  3. Máscara de reglas (110 genes): interruptor 0/1 por regla (0 = apagar, 1 = encender)

**Función de aptitud:**
$$\text{fitness} = 0,75 \cdot F1_{\text{validación}} + 0,15 \cdot (1 - \frac{\text{reglas activas}}{110}) + 0,10 \cdot (1 - \frac{\text{parámetros activos}}{\text{parámetros totales}}) - 100 \cdot P_{\text{inválido}}$$

- El fitness se calcula **solo en Validation**; Test nunca se ve durante la evolución
- `P_invalido` penaliza cromosomas con centros desordenados, anchos fuera de rango o cero reglas activas

**Operadores genéticos:**
- Selección por torneo (K = 3)
- Elitismo: los 2 mejores pasan intactos a la siguiente generación
- Cruce uniforme
- Mutación adaptativa: 25 % al inicio, 5 % al final
- Reparación de centros: ordena de menor a mayor, respeta límites del universo, separación mínima 2 %

**Parámetros evolutivos (ejecución mostrada):**
- Población: 15 individuos
- Generaciones: 15
- Semilla: 42
- Épocas rápidas en evolución: 6
- Épocas finales del mejor cromosoma: 30
- Pesos del fitness: 0,75 / 0,15 / 0,10
- Tiempo de ejecución: ~141 segundos

**Resultado (Sistema B):**
- Reglas activas: **43 de 110** (reducción del 60,91 %)
- Parámetros entrenables: **7,638** (de 19,430)
- Macro F1 en Validación: 0,9705
- Macro F1 en Test: **0,9703** (pérdida de solo 1,37 puntos frente a ANFIS sin GA)

**Archivos de evidencia:**
- `results/avance2_ga_metrics.json` — métricas completas de PyGAD
- `results/avance2_ga_state.npz` — mejor cromosoma persistido (reutilizable)
- `figures/avance2/avance2_ga_convergence.png` — convergencia del fitness por generación
- `figures/avance2/avance2_ga_mfs.png` — campanas antes y después de PyGAD
- `figures/avance2/avance2_anfis_cm_sys_B.png` — matriz de confusión ANFIS+PyGAD

---

## Diapositiva 6 — Entregable 4: Interpretabilidad y explicabilidad

**Importancia de variables (SHAP para la red neuronal):**
- Método: `SHAP DeepExplainer` (atribución post-hoc para cajas negras)
- Conjunto de fondo: 100 muestras de Train
- Resultado global (Test): P (Fósforo), N (Nitrógeno) y Humedad son las 3 variables más importantes

**Reglas difusas (interpretabilidad intrínseca):**
- Extraídas en lenguaje agronómico: `SI N es Alto Y P es Medio Y ... ENTONCES Arroz`
- Incluyen peso normalizado $\bar{w}_r$ y centro de cada término lingüístico
- 43 reglas activas sobrevivientes en el Sistema B tras la poda genética

**Métodos de explicación seleccionados:**
- **SHAP (`DeepExplainer`)** para la red neuronal: aproxima la contribución de cada variable después del entrenamiento. Es una explicación externa, no una regla escrita.
- **Inspección directa de reglas y funciones de membresía** para FIS y ANFIS: la explicación es intrínseca — la regla es exactamente el mecanismo de inferencia. Un agrónomo puede leer `SI Nitrógeno es Alto Y Humedad es Alta ENTONCES Arroz` y validarlo en el campo.
- No se usa un único método para todo: SHAP no tiene sentido en un FIS (ya tiene reglas), y las reglas no se pueden aplicar a una red neuronal (no las tiene).

**Archivos de evidencia:**
- `results/avance2_mlp_shap_importance.csv` — importancia |SHAP| por variable
- `figures/avance2/avance2_mlp_shap.png` — importancia global SHAP
- `results/avance2_extracted_rules_B.txt` — 43 reglas difusas legibles por cultivo
- `figures/avance2/avance2_auditoria.png` — recall por cultivo y F1 de Validación por época

---

## Diapositiva 7 — Entregable 5: Resultados preliminares comparativos

**Cuaderno fuente:** `02_avance2_mlp_fis_anfis.ipynb` (celda 16)

**Comparativa en Test (Macro F1):**

| Modelo | Familia | Macro F1 Test | Reglas / Parámetros |
|--------|---------|---------------|---------------------|
| Random Forest | Modelo base | 0,9977 | Caja negra |
| Árbol de Decisión | Modelo base | 0,9862 | 34 hojas |
| **MLP Optimizada (ANN-3)** | Red neuronal | **0,9863** | 12,534 params |
| SVM (RBF) | Modelo base | 0,9840 | Caja negra |
| ANFIS sin GA (Sistema B) | Neuro-difuso | 0,9840 | 110 reglas / 19,430 params |
| Regresión Logística | Modelo base | 0,9703 | — |
| **ANFIS + PyGAD (Sistema B)** | Neuro-difuso optimizado | **0,9703** | **43 reglas / 7,638 params** |
| MLP Standalone | Red neuronal | 0,9587 | 3,318 params |
| FIS Puro (Sistema B) | Sistema difuso | 0,9214 | 110 reglas / 0 params |

**Hallazgos principales:**
1. La red neuronal optimizada iguala al Árbol de Decisión con menos complejidad interpretativa
2. ANFIS aprende y mejora al FIS puro (+6,26 puntos en Sistema B) sin añadir reglas
3. El algoritmo genético reduce 60,91 % de reglas perdiendo solo 1,37 puntos de F1 (hipótesis H1 cumplida)
4. El Sistema C (más reglas) sobreajusta y rinde peor que el B en Test

**Archivos de evidencia:**
- `results/avance2_consolidado.csv` — tabla comparativa final en Test
- `figures/avance2/avance2_comparativa_consolidada.png` — barras comparativas de F1, Accuracy, Reglas y Parámetros
- `figures/avance2/avance2_pareto_reglas_f1.png` — equilibrio precisión vs complejidad

---

## Diapositiva 8 — Evidencia requerida: código y experimentos

**Cuaderno fuente:** `02_avance2_mlp_fis_anfis.ipynb`

**Código funcional:**
- Notebook autocontenido: 26 celdas en total, 13 de código
- Ejecución completa sin errores (0 celdas con error, 0 sin salida)
- Contadores de ejecución secuenciales [1] a [13]
- No importa de `src.*`; todo el código necesario está embebido en la libreta
- Validación de formato `nbformat` limpia

**Experimentos preliminares realizados:**
- 7 arquitecturas de red neuronal comparadas (MLP Base + ANN-1 a ANN-6)
- 3 sistemas difusos puros (A, B, C) sin entrenamiento
- 3 sistemas ANFIS sin algoritmo genético (A, B, C) con entrenamiento Adam
- 1 optimización evolutiva PyGAD sobre Sistema B (pop=15, gen=15, 1 semilla)
- 5 pruebas de auditoría de integridad (fugas, techo 1-NN, errores agronómicos, ruido de muestreo, equivalencia en frío)

**Artefactos guardados en `results/` (12 archivos con prefijo `avance2_`):**
| Archivo | Contenido |
|---------|-----------|
| `avance2_mlp_tuning.csv` | Comparativa oficial de las 7 ANN (Test solo para la seleccionada por Validation) |
| `avance2_mlp_tuning_exploratorio.csv` | Test descriptivo de las 7 ANN (no se usa para seleccionar) |
| `avance2_mlp_metrics.json` | Métricas MLP Base |
| `avance2_mlp_shap_importance.csv` | Importancia SHAP por variable |
| `avance2_fis_metrics.csv` | Métricas FIS Puro A/B/C |
| `avance2_fis_centroids_B.csv` | 110 centroides K-Means del Sistema B: valores físicos, términos y regla completa |
| `avance2_anfis_metrics.csv` | Métricas ANFIS sin GA A/B/C |
| `avance2_ga_metrics.json` | Métricas PyGAD (43/110 reglas, F1 Test 0,9703) |
| `avance2_ga_state.npz` | Mejor cromosoma persistido (reutilizable sin repetir búsqueda) |
| `avance2_consolidado.csv` | Tabla comparativa final en Test |
| `avance2_extracted_rules_B.txt` | Reglas difusas legibles por cultivo (43 activas) |
| `avance2_auditoria_sobreajuste.csv` | F1 Train vs Validation por sistema |

---

## Diapositiva 9 — Evidencia requerida: gráficas y evolución del fitness

**Cuaderno fuente:** `02_avance2_mlp_fis_anfis.ipynb`

**Gráficas de entrenamiento:**
- `figures/avance2/avance2_mlp_curvas.png` — pérdida y Macro F1 del MLP por época (Train vs Validation)
- `figures/avance2/avance2_mlp_learning_curves.png` — curvas de aprendizaje del MLP Base (Train sin dropout vs Validation)
- `figures/avance2/avance2_ann_tuning.png` — curvas de Validation y desempeño de las 7 ANN vs parámetros
- `figures/avance2/avance2_ann_best_learning_curves.png` — curvas de aprendizaje de ANN-3 (Train sin dropout vs Validation)
- `figures/avance2/avance2_ann_accuracy_vs_params.png` — Accuracy/F1 vs parámetros y F1 vs tiempo de entrenamiento
- `figures/avance2/avance2_ann_vs_base.png` — mejora de cada variante frente a la MLP Base (puntos porcentuales) y costo en parámetros
- `figures/avance2/avance2_anfis_learning_curves.png` — pérdida y F1 de ANFIS por época (sistemas A, B, C)

**Gráficas de evolución del fitness (algoritmo genético):**
- `figures/avance2/avance2_ga_convergence.png` — mejor fitness y fitness medio de la población por generación (15 generaciones). Muestra cómo el mejor fitness sube de 0,7909 a 0,8538 y se estabiliza. Ese fitness es el puntaje ponderado de la evaluación rápida de 6 épocas; **no es el F1** (el F1 final es 0,9703 tras reentrenar 30 épocas).

**Evidencia de interpretabilidad:**
- `figures/avance2/avance2_mlp_shap.png` — importancia global SHAP del MLP
- `results/avance2_extracted_rules_B.txt` — 43 reglas difusas legibles con antecedentes y consecuentes
- `figures/avance2/avance2_fis_mfs_sys_{A,B,C}.png` — funciones de membresía iniciales
- `figures/avance2/avance2_anfis_mfs_{A,B,C}.png` — campanas antes y después del entrenamiento Adam
- `figures/avance2/avance2_ga_mfs.png` — campanas antes y después de PyGAD (Sistema B)
- `figures/avance2/avance2_mlp_cm.png` — matriz de confusión del MLP en Test
- `figures/avance2/avance2_fis_cm_sys_{A,B,C}.png` — matrices de confusión FIS Puro
- `figures/avance2/avance2_anfis_cm_sys_{A,B,C}.png` — matrices de confusión ANFIS sin GA

**Todas las 53 figuras tienen fondo blanco y paleta de colores Gruvbox.**

---

## Diapositiva 10 — Conclusiones y próximo paso

**Cuaderno fuente:** `02_avance2_mlp_fis_anfis.ipynb`

**Lo que se ha demostrado en esta sesión:**
1. **Red neuronal:** implementada, entrenada y evaluada. MLP Base F1 0,9587; ANN-3 optimizada F1 0,9863 en Test.
2. **Sistema difuso:** variables lingüísticas, funciones de membresía y reglas generadas automáticamente. Ejemplos de inferencia mostrados paso a paso.
3. **Algoritmo genético:** cromosoma de 183 genes, función de aptitud multiobjetivo, operadores definidos y resultado con 43 reglas activas de 110.
4. **Interpretabilidad:** SHAP para redes neuronales y reglas difusas intrínsecas para FIS/ANFIS, con 23 visualizaciones.
5. **Resultados preliminares:** comparación de 4 familias de modelos en Test, con código ejecutable y 0 errores.

**Próximo paso (Bloque 4 — Entrega final):**
- Repetir el experimento con **5 semillas** (`10, 20, 30, 40, 50`) y reportar promedios con desviación estándar ($\mu \pm \sigma$)
- Construir el **frente de Pareto** completo (precisión vs. número de reglas)
- Entregar el notebook final ejecutable con todos los resultados consolidados

---

## Guion del presentador (diapositiva por diapositiva)

### Diapositiva 1 — Título
> Buenas tardes. Presentamos la segunda sesión de avances del proyecto de recomendación interpretable de cultivos. Trabajamos con 2,200 parcelas reales, 7 variables de suelo y clima, y 22 cultivos posibles. Todo el código y los resultados de esta sesión están en el cuaderno `02_avance2_mlp_fis_anfis.ipynb` y en la carpeta `results/`. El objetivo es mostrar que los tres componentes principales del proyecto —red neuronal, sistema difuso y algoritmo genético— ya están implementados y evaluados de forma independiente.

### Diapositiva 2 — Objetivos de la Segunda Sesión
> El objetivo de esta sesión es mostrar que ya tenemos los tres componentes del proyecto funcionando por separado y probados con datos reales. No es solo teoría: el cuaderno se ejecutó de principio a fin sin errores. Primero, la red neuronal; segundo, el sistema difuso; tercero, el algoritmo genético. Y esto importa porque no queremos una caja negra que diga "siembra arroz" sin explicar por qué. Un agricultor necesita conocer el motivo técnico antes de invertir su cosecha.

### Diapositiva 3 — Entregable 1: Red neuronal
> La arquitectura base es un MLP con capas de 64 y 32 neuronas, dropout del 20 % y optimizador Adam con tasa de aprendizaje 0,001, entrenado 30 épocas. Obtiene un Macro F1 de 0,9587 en pruebas. Además exploramos seis arquitecturas adicionales; la mejor, ANN-3 con tres capas y BatchNorm, alcanzó 0,9863 en Test, igualando al Árbol de Decisión. No solo miramos la precisión: también medimos el costo. ANN-3 tiene 12,534 parámetros, ocupa unos 51 KB, entrena en unos 2,7 segundos y predice en menos de un microsegundo por parcela. Es un modelo pequeño y desplegable, no un gigante difícil de mantener. Todo el entrenamiento usa Validation para ajustar y Test solo una vez al final. Las métricas están en `results/avance2_mlp_metrics.json`, la comparativa en `results/avance2_mlp_tuning.csv` y las nuevas curvas de aprendizaje y de costo en `figures/avance2/avance2_mlp_learning_curves.png`, `figures/avance2/avance2_ann_best_learning_curves.png`, `figures/avance2/avance2_ann_accuracy_vs_params.png` y `figures/avance2/avance2_ann_vs_base.png`.

### Diapositiva 4 — Entregable 2: Sistema difuso
> El sistema difuso trabaja con unidades físicas reales —kilogramos por hectárea, grados Celsius, porcentaje de humedad, pH y milímetros de lluvia— para que las reglas tengan sentido en el campo. Las funciones de membresía son campanas Gaussianas y las reglas se generan con K-Means por cultivo, dando 66, 110 o 154 reglas según la granularidad. Mostramos dos ejemplos de inferencia: una predicción con confianza total y un caso fronterizo entre dos leguminosas muy parecidas, donde el modelo dudó por una décima de punto. Para que se vea de dónde salen las reglas, incluimos una figura independiente por cada uno de los 22 cultivos, más dos vistas generales que los reúnen: una con la proyección K-Means y otra con la matriz de reglas, además de la base de 110 reglas del Sistema B. Las funciones de membresía están en `figures/avance2/avance2_fis_mfs_sys_{A,B,C}.png`, el origen de las reglas en `figures/avance2/avance2_fis_kmeans_<cultivo>.png`, la vista general K-Means `figures/avance2/avance2_fis_kmeans_all_crops.png`, la vista general de reglas `figures/avance2/avance2_fis_kmeans_rules_all_crops.png`, `figures/avance2/avance2_fis_rule_base.png` y `figures/avance2/avance2_fis_rule_terms.png`, los 110 centroides en `results/avance2_fis_centroids_B.csv`, y las métricas en `results/avance2_fis_metrics.csv` y `results/avance2_anfis_metrics.csv`.

### Diapositiva 5 — Entregable 3: Algoritmo genético
> El algoritmo genético usa un cromosoma de 183 genes: tres para hiperparámetros, setenta para la geometría de las campanas y ciento diez interruptores para apagar o encender reglas. Su función de aptitud prioriza el F1 en Validation, pero premia usar menos reglas y menos parámetros. En el sistema B, de 110 reglas originales quedan activas solo 43 —una reducción del 60,91 %— y la precisión en Test es 0,9703, perdiendo solo 1,37 puntos frente al sistema completo. Cumplimos la meta de reducir al menos el 40 % de reglas perdiendo menos de 2 puntos. Los resultados detallados están en `results/avance2_ga_metrics.json` y la curva de convergencia en `figures/avance2/avance2_ga_convergence.png`.

### Diapositiva 6 — Entregable 4: Interpretabilidad
> Para la red neuronal usamos SHAP, que explica después del entrenamiento cuán influyó cada variable. Para los sistemas difusos la explicación es intrínseca: un agrónomo puede leer directamente la regla `SI Nitrógeno es Alto Y Humedad es Alta ENTONCES Arroz`. Generamos 53 figuras: funciones de membresía, curvas de entrenamiento, matrices de confusión, convergencia del algoritmo genético y la comparativa final. La importancia de variables está en `results/avance2_mlp_shap_importance.csv` y la figura en `figures/avance2/avance2_mlp_shap.png`. Las reglas extraídas están en `results/avance2_extracted_rules_B.txt`.

### Diapositiva 7 — Entregable 5: Resultados preliminares
> En la tabla comparativa vemos que Random Forest es el más preciso con 0,9977, pero es una caja negra. El MLP optimizado llega a 0,9863. ANFIS más algoritmo genético llega a 0,9703 con solo 43 reglas frente a las 110 originales. Es el mejor compromiso entre precisión y simplicidad para un sistema que debe ser explicable y auditable en el campo agrícola. La tabla completa está en `results/avance2_consolidado.csv` y la figura comparativa en `figures/avance2/avance2_comparativa_consolidada.png`.

### Diapositiva 8 — Evidencia: código y experimentos
> El notebook está autocontenido: tiene 16 celdas de código, se ejecutó sin errores y no depende de módulos externos. Guardamos 12 archivos en `results/`, incluyendo la tabla de las 7 redes neuronales, las métricas de todos los modelos, los 110 centroides K-Means que originan las reglas, las reglas extraídas y el mejor cromosoma del algoritmo genético, para que no sea necesario repetir la búsqueda genética.

### Diapositiva 9 — Evidencia: gráficas y evolución
> Tenemos gráficas de entrenamiento para la red neuronal y ANFIS, la curva de convergencia del algoritmo genético que muestra cómo el fitness mejora generación tras generación, y toda la evidencia de interpretabilidad: SHAP, reglas extraídas, funciones de membresía y matrices de confusión. Todas las figuras usan fondo blanco y una paleta de colores Gruvbox. Están en la carpeta `figures/avance2/` con prefijo `avance2_`.

### Diapositiva 10 — Conclusiones y próximo paso
> Hemos demostrado los tres pilares con resultados honestos y auditables. Para la entrega final repetiremos el experimento con cinco semillas diferentes para reportar promedios con desviación estándar, construiremos el frente de Pareto completo y entregaremos el notebook final listo para presentar.
