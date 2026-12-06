# 04. Glosario de Hiperparámetros

Este documento cataloga todas las configuraciones que se deciden **antes** de entrenar, organizadas por modelo. Para cada hiperparámetro se explica qué es en lenguaje cotidiano, los valores usados en este proyecto y qué pasa si se sube o se baja.

No se asume conocimiento previo. Un **hiperparámetro** es un ajuste que el humano configura antes de comenzar el entrenamiento; no es algo que el modelo aprenda solo.

---

## 1. Hiperparámetros de los modelos base (clásicos)

Estos modelos se usan como línea de base de referencia. En este proyecto se usan con configuración predeterminada salvo el Árbol de Decisión, que se limita a 34 hojas.

| Hiperparámetro | Qué es (cotidiano) | Valor usado | Impacto si se sube | Impacto si se baja |
|----------------|-------------------|-------------|--------------------|--------------------|
| max_depth (Árbol) | Cuántos niveles de preguntas se permite hacer al árbol | 34 hojas (límite de complejidad) | Más reglas, mayor riesgo de memorizar (overfitting) | Menos reglas, puede dejar de capturar patrones (underfitting) |
| n_estimators (Random Forest) | Cuántos árboles votan | Predeterminado | Más árboles, más estable pero más lento | Menos árboles, más rápido pero menos estable |

**Pregunta de reflexion:** ¿Por qué limitar el árbol a 34 hojas y no dejarlo crecer libremente? Porque un árbol muy profundo puede memorizar las 2,200 parcelas de entrenamiento y fallar con parcelas nuevas.

---

## 2. Hiperparámetros del MLP (Red Neuronal Independiente)

Definidos en `src/mlp_standalone.py`, función `train_and_evaluate`.

| Hiperparámetro | Qué es (cotidiano) | Valor usado | Impacto si se sube | Impacto si se baja |
|----------------|-------------------|-------------|--------------------|--------------------|
| in_features | Cuántas variables de entrada recibe la red | 7 | N/A (fijado por el dataset) | N/A |
| num_classes | Cuántos cultivos se pueden predecir | 22 | N/A (fijado por el dataset) | N/A |
| Neuronas capa 1 | Cuántas neuronas intermedias en la primera capa oculta | 64 | Más capacidad de aprender, más lento y más riesgo de overfitting | Menos capacidad, más rápido pero puede no aprender patrones complejos |
| Dropout | Porcentaje de neuronas apagadas al azar durante el entrenamiento | 0.2 (20%) | Más regularización, menos overfitting, pero aprende más lento | Menos regularización, aprende más rápido pero puede memorizar |
| Neuronas capa 2 | Cuántas neuronas intermedias en la segunda capa oculta | 32 | Más capacidad, más lento | Menos capacidad, más rápido |
| Neuronas salida | Cuántos puntajes de salida (uno por cultivo) | 22 | N/A | N/A |
| Epochas | Cuántas veces se repasa todo el entrenamiento | 30 | Más tiempo de entrenamiento, puede llegar a overfitting | Menos tiempo, puede no convergir (underfitting) |
| Batch size | Cuántas parcelas se procesan a la vez antes de ajustar pesos | 32 | Más estable por paso, más memoria | Más rápido por paso, menos estable |
| Tasa de aprendizaje (lr) | Qué tan grande es cada paso de ajuste de los pesos | 0.001 (1e-3) | Aprende más rápido pero puede saltarse la solución óptima | Aprende más lento, más estable |
| Optimizador | Algoritmo que ajusta los pesos | Adam | N/A (fijado) | N/A |
| Función de activación | Transforma la salida de cada neurona (ReLU, GELU, LeakyReLU) | ReLU (MLP Base) | ReLU es estándar y estable; GELU y LeakyReLU pueden capturar patrones diferentes | N/A |
| Normalización (BatchNorm1d) | Estabiliza las activaciones de cada capa para que aprendan más estable | No (MLP Base) | Ayuda a entrenar más profundo y con tasas de aprendizaje más altas | Más simple, pero puede ser menos estable en redes profundas |
| Función de pérdida | Mide qué tan lejos está la predicción de la realidad | CrossEntropyLoss | N/A | N/A |
| weight_decay | Castigo a pesos grandes para evitar overfitting | 1e-4 | Menos overfitting, puede aprender más lento | Más overfitting, aprende más rápido |

**Pregunta de reflexion:** ¿Por qué usar 30 épocas y no 100? Porque con 30 el modelo ya converge bien y entrenar más tiempo no mejora significativamente, solo gasta más tiempo.

### 2.1 Métricas de costo computacional de la MLP

Además de la calidad de la predicción, el proyecto reporta el costo de cada arquitectura. Estas métricas **no son hiperparámetros**: se miden después de entrenar y sirven para comparar el precio de cada diseño.

| Métrica | Qué es (cotidiano) | Cómo se obtiene | Ejemplo MLP Base |
|---------|-------------------|-----------------|------------------|
| Neuronas por capa densa | Cuántas neuronas hay en cada capa, de la entrada a la salida | Se lee la arquitectura | `7 → 64 → 32 → 22` |
| Kernel denso (forma) | Forma de la matriz de pesos de cada capa `Linear` | Se multiplica entrada × salida de cada capa | `7×64 · 64×32 · 32×22` |
| Parámetros | Número total de valores que el modelo aprende | Pesos + biases | 3,318 |
| Memoria modelo (KB) | Espacio aproximado que ocupan pesos y buffers | valores × 4 bytes / 1024 | ≈ 13 KB |
| Tiempo de entrenamiento (s) | Segundos que tarda en completar las 30 épocas | `time.perf_counter()` | ≈ 0.9 s (varía según la máquina) |
| Inferencia (ms/muestra) | Tiempo medio para predecir una parcela | Medición repetida sobre Test | ≈ 0.0004 ms |

> **Aclaración importante sobre el “kernel”.** En una red convolucional (CNN) el kernel es una ventana espacial (por ejemplo, 3×3). En una MLP **no hay convolución**: el “kernel” de una capa densa es simplemente su **matriz de pesos**. Por eso aquí se reporta su forma (`7×64`), no un tamaño de ventana.

> **Nota sobre la pérdida de Train.** Durante el entrenamiento el dropout está activo, así que la pérdida por lotes puede verse más alta que la de Validation. Para comparar curvas de aprendizaje, el proyecto evalúa Train también en **modo inferencia (sin dropout)**. Por eso las gráficas muestran “Train (sin dropout) vs Validation”.

**Pregunta de reflexion:** ¿Por qué ANN-3 tiene más parámetros que ANN-1 pero se elige igual? Porque su mejora en Validation (0.9797 vs 0.9682) compensa el costo: sigue siendo un modelo pequeño (≈51 KB) y entrena en pocos segundos. El criterio no es “el más barato”, sino el mejor equilibrio entre calidad y costo.

#### Hallazgo sobre Dropout
Durante el Avance 2 se encontró que el **Dropout 0.2** (20 % de neuronas apagadas) de la MLP Base era demasiado restrictivo para este problema tabular. Al reducirlo a **0.10** (ANN-3) o eliminarlo por completo (ANN-1), la red aprendió patrones más ricos y el Macro F1 en Test subió de **0.9587 a 0.9863**. En conjuntos de datos pequeños y limpios, menos dropout permite que la red aprenda mejor sin memorizar en exceso.

---

## 3. Hiperparámetros del FIS Puro y ANFIS

Definidos en `src/fis_sugeno.py` y `src/anfis_pytorch.py`.

| Hiperparámetro | Qué es (cotidiano) | Valor usado | Impacto si se sube | Impacto si se baja |
|----------------|-------------------|-------------|--------------------|--------------------|
| num_terms (Sistema A/B/C) | Cuántas etiquetas lingüísticas por variable (Bajo/Medio/Alto, etc.) | A=3, B=5, C=7 | Más reglas, más precisas pero menos interpretables | Menos reglas, más simples pero menos precisas |
| Inicialización de reglas | Cómo se crean las reglas iniciales | K-Means por cultivo | N/A | N/A |
| Función de membresía | Forma de la campana que traduce números a etiquetas | Gaussiana | N/A | N/A |
| Universo U | Rango físico real de cada variable | Fijo (ver datos_loader) | N/A | N/A |
| Epochas de entrenamiento ANFIS | Cuántas veces se ajusta la red neuro-difusa | 30 | Más ajuste a los datos, más overfitting | Menos ajuste, puede no convergir |
| Batch size ANFIS | Parcelas por ajuste de pesos | 32 | Más estable, más memoria | Más rápido, menos estable |
| Tasa de aprendizaje ANFIS | Paso de ajuste de los parámetros difusos | 0.01 | Aprende más rápido, puede inestabilizar | Aprende más lento, más estable |
| weight_decay ANFIS | Castigo a parámetros grandes | 1e-4 | Menos overfitting | Más overfitting |
| order (orden de ANFIS) | Si la consecuencia es un número fijo (0) o una fórmula lineal (1) | 1 | Más expresivo, más parámetros | Más simple, menos parámetros |
| sigma_min_ratio | Ancho mínimo permitido de las campanas | 0.02 | Campanas más anchas, menos sensibilidad | Campanas más estrechas, más sensibilidad |

**Pregunta de reflexion:** ¿Por qué el Sistema B (5 términos) da mejor equilibrio que el Sistema C (7 términos)? Porque el Sistema C tiene más del doble de reglas (154 vs 110) y solo mejora ligeramente en precisión.

---

## 4. Hiperparámetros del Algoritmo Genético (PyGAD)

Definidos en `src/ga_optimizer.py`, función `main`.

| Hiperparámetro | Qué es (cotidiano) | Valor usado | Impacto si se sube | Impacto si se baja |
|----------------|-------------------|-------------|--------------------|--------------------|
| sol_per_pop | Cuántos diseños compiten en cada generación | 30 (estándar), 15 (rápido y libreta) | Más variedad, más lento por generación | Menos variedad, más rápido |
| num_generations | Cuántas veces se repite el ciclo evolutivo | 50 (estándar), 15 (rápido y libreta) | Más tiempo de búsqueda, mejor resultado potencial | Menos tiempo, puede no convergir |
| num_parents_mating | Cuántos padres se seleccionan para reproducir | pop_size // 2 | Más cruce, más combinación de ideas | Menos cruce, menos diversidad |
| K_tournament | Cuántos individuos compiten en cada torneo de selección | 3 | Más presión hacia los mejores, menos diversidad | Menos presión, más diversidad |
| keep_elitism | Cuántos mejores pasan intactos a la siguiente generación | 2 | El mejor nunca se pierde | El mejor podría perderse por mutación |
| crossover_type | Cómo se combinan los padres | Uniforme | Cada gen se elige de un padre al azar | N/A |
| mutation_type | Tipo de cambios aleatorios | Adaptativa | N/A | N/A |
| mutation_percent_genes | Porcentaje de genes que mutan (inicial y final) | [25, 5] | Más exploración al principio, menos al final | N/A |
| mutation_by_replacement | Si el gen mutado se reemplaza por un valor nuevo | True | N/A | N/A |
| epochs_fast | Épocas rápidas para evaluar cada candidato en evolución | 6 | Evaluación más precisa pero más lenta | Evaluación más rápida pero menos precisa |
| epochs_final | Épocas completas para reentrenar el mejor cromosoma | 30 | Mejor precisión final, más tiempo | Menor precisión final, más rápido |
| semillas | Corridas independientes para verificar estabilidad | {10, 20, 30, 40, 50} (barrido); 42 (libreta) | Más corridas, más confianza en el promedio | Menos corridas, resultado puede ser por azar |
| w1 (peso F1 en fitness) | Importancia del acierto en la función de aptitud | 0.75 | Más énfasis en precisión | Menos énfasis en precisión |
| w2 (peso ahorro de reglas) | Importancia de apagar reglas en el fitness | 0.15 | Más reglas apagadas, más simple | Menos reglas apagadas |
| w3 (peso ahorro de parámetros) | Importancia de reducir parámetros en el fitness | 0.10 | Modelo más ligero | Modelo más pesado |
| sigma_min | Ancho mínimo de campanas en reparación | 0.02 × ancho_U | Campanas más anchas | Campanas más estrechas |
| sigma_max | Ancho máximo de campanas en reparación | 0.50 × ancho_U | Campanas muy anchas | Campanas más estrechas |

**Pregunta de reflexion:** ¿Por qué w1 es 0.75 y no 1.0? Porque si solo importara el precisión, el algoritmo no apagaría reglas y el sistema quedaría tan complejo como al inicio. El 0.15 y el 0.10 obligan al algoritmo a buscar diseños simples también.

---

## 5. Resumen de los tres niveles de configuración

1. **Hiperparámetros (este documento):** Configurados por el humano antes de entrenar. Ejemplos: tasa de aprendizaje, número de reglas, épocas, pesos del fitness.
2. **Parámetros:** Aprendidos automáticamente por el modelo durante el entrenamiento. Ejemplos: pesos de la red neuronal, centros y anchos de las campanas, consecuencias de las reglas.
3. **Datos:** La información de entrada (las 2,200 parcelas con 7 variables y 22 cultivos).

El siguiente documento (`05_glosario_parametros.md`) explica la diferencia entre parámetros e hiperparámetros y detalla las 7 variables físicas.
