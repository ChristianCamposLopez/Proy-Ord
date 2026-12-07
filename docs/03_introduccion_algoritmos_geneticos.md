# 03. Introduccion a los Algoritmos Genéticos

Este documento explica desde cero cómo funciona PyGAD, el optimizador evolutivo que reduce y mejora el sistema ANFIS. No se asume ningún conocimiento previo de programación, biología ni optimización.

---

## 1. La idea de la evolución computacional

### 1.1 De la selección natural a la búsqueda de mejores diseños

En la naturaleza, los individuos mejor adaptados a su entorno tienen más probabilidades de sobrevivir y reproducirse. Con el tiempo, las características útiles se propagan y las inútiles desaparecen.

Un **algoritmo genético** copia esa idea para resolver problemas de computación. En lugar de esperar miles de años, la computadora crea muchos diseños posibles de un sistema, evalúa cuáles son mejores, conserva los mejores, los combina y hace pequeños cambios aleatorios. Tras varias generaciones, llega a un diseño muy bueno sin haber probado todas las combinaciones posibles una por una.

**Analogia de la vida diaria:** Mejorar semillas de maíz generación tras generación. Eliges las mazorcas más grandes y resistentes, las cruzas, guardas las mejores semillas y repites el proceso. Tras varias cosechas obtienes una variedad superior sin haber probado todas las combinaciones de genes posibles.

### 1.2 Por qué se usa PyGAD aquí

El sistema ANFIS tiene muchas decisiones que tomar: qué tasa de aprendizaje usar, dónde poner los centros de las campanas difusas, qué tan anchas son, y cuáles de las 110 reglas son realmente necesarias. Probar todas las combinaciones a mano es imposible. PyGAD busca automáticamente una buena combinación.

---

## 2. Vocabulario clave

### 2.1 Individuo

Un **individuo** es un diseño completo del sistema ANFIS: incluye sus hiperparámetros de entrenamiento, la geometría de sus campanas difusas y qué reglas están activas o apagadas.

### 2.2 Cromosoma de 3 bloques

El cromosoma es la lista de números que representa un individuo. En este proyecto tiene **3 bloques**:

**Bloque 1: Hiperparámetros de entrenamiento (3 genes)**
- `learning_rate` (tasa de aprendizaje): entre 1e-4 y 1e-2. Controla qué tan grande es cada paso de ajuste de la red neuronal.
- `batch_size`: uno de {16, 32, 64, 128}. Cuántas parcelas se procesan a la vez antes de ajustar pesos.
- `weight_decay` (regularización L2): entre 1e-6 y 1e-2. Controla cuánto se castigan los pesos grandes para evitar memorizar.

**Bloque 2: Geometría de las funciones de membresía (centros y sigmas)**
Para cada una de las 7 variables y cada término del sistema:
- Centro `c`: dónde se ubica el pico de la campana, dentro del universo U de esa variable.
- Desviación `σ`: qué tan ancha es la campana, debe ser mayor que cero.

**Bloque 3: Selección y poda de reglas (vector binario)**
Un interruptor `0` o `1` por cada regla inicial:
- `1` = la regla está activa.
- `0` = la regla está apagada (podada).

Para el Sistema B (110 reglas), el bloque 3 tiene 110 interruptores. En total, el cromosoma del Sistema B tiene **3 + 70 + 110 = 183 genes**.

**Analogia de la vida diaria:** El cromosoma es como una receta completa: el bloque 1 dice a qué fuego cocinar y por cuánto tiempo, el bloque 2 dice cuánto de cada ingrediente usar, y el bloque 3 dice qué ingredientes dejar fuera porque sobran.

### 2.3 Gen

Cada número o interruptor dentro del cromosoma es un **gen**. Por ejemplo, la tasa de aprendizaje es un gen; el centro de la campana de Nitrógeno en el término "Alto" es otro gen; el interruptor de la regla #45 es otro gen.

### 2.4 Espacio de búsqueda

Es el conjunto de todas las combinaciones posibles de genes. Con los rangos del proyecto, el espacio de búsqueda es astronómicamente grande: imposible de explorar por fuerza bruta. El algoritmo genético recorre este espacio de forma inteligente.

### 2.5 Función de Aptitud (Fitness)

La función de aptitud mide qué tan bueno es un individuo. En este proyecto es **multiobjetivo**, evaluada exclusivamente en el conjunto de **Validation** (nunca en Test):

fitness = 0.75 · F1_val + 0.15 · (1 - reglas_activas / reglas_totales) + 0.10 · (1 - parámetros / parámetros_totales) - 100 · P_invalid

Esto significa:
- **75 por ciento:** Qué tan bien acierta en validación (F1-Score). Es lo más importante.
- **15 por ciento:** Cuántas reglas se apagan. A menos reglas, mejor (más interpretable).
- **10 por ciento:** Cuántos parámetros se ahorran. A menos parámetros, mejor (más ligero).
- **Penalización -100:** Si el individuo rompe reglas físicas (por ejemplo, centros fuera de orden o sin reglas activas), se castiga severamente.

**Entrada:** Un cromosoma (diseño completo del sistema).
**Proceso:** Entrena una versión rápida del ANFIS en Train durante 6 épocas, evalúa en Validation, cuenta reglas activas y parámetros, calcula el fitness.
**Salida:** Un solo número (el fitness). Más alto es mejor.
**Por qué existe:** Guía al algoritmo genético hacia diseños precisos, simples y válidos.

**Pregunta de reflexion:** ¿Por qué el fitness se calcula en Validation y no en Test? Porque si el algoritmo viera Test durante la evolución, encontraría reglas que memorizan Test en lugar de generalizar, y el resultado final sería falso.

---

## 3. El ciclo evolutivo paso a paso

El ciclo en `src/ga_optimizer.py` (función `run_single_ga`) funciona así:

### Paso 1: Población inicial

Se crea un grupo de individuos (`sol_per_pop`, por defecto 30). El primero es una línea de base limpia con todas las reglas activas. Los demás se generan con variación controlada alrededor de esa línea de base.

### Paso 2: Evaluación rápida

Cada individuo se entrena en Train durante solo **6 épocas rápidas** (no 30) y se evalúa en Validation para obtener su fitness. Esto hace que evaluar a 30 individuos sea rápido.

### Paso 3: Selección por torneo

Se eligen grupos pequeños de 3 individuos (`K_tournament=3`) y gana el de mayor fitness. Se repite para seleccionar los padres que se reproducirán.

### Paso 4: Elitismo

Los **2 mejores individuos** de la generación pasan intactos a la siguiente generación (`keep_elitism=2`). Esto garantiza que el mejor resultado nunca se pierda.

### Paso 5: Cruce uniforme

Se combinan dos padres creando descendencia. En el cruce uniforme, cada gen del hijo se elige al azar de uno u otro padre.

### Paso 6: Mutación adaptativa

Se hacen cambios aleatorios pequeños en algunos genes de los hijos. La tasa de mutación empieza en **25 por ciento** y baja a **5 por ciento** al final (`mutation_percent_genes=[25, 5]`). Al principio se explora mucho; al final se ajusta fino.

**Analogia de la vida diaria:** Es como mejorar una receta. Empiezas probando cambios grandes (cambiar el tipo de harina) y al final haces ajustes finos (añadir un poco más de sal).

### Paso 7: Nueva generación

Se repite el ciclo durante el número de generaciones indicado (`num_generations`, por defecto 50). Se registra el mejor fitness y el fitness medio de la población en cada generación para dibujar la curva de convergencia.

---

## 4. Reparación de cromosomas y poda de reglas

### 4.1 ¿Por qué se necesita reparación?

Los genes de centros y sigmas pueden tomar valores absurdos: un centro fuera del rango físico (por ejemplo, N = -10 kg/ha), centros fuera de orden (el "Medio" a la izquierda del "Bajo"), o sigmas negativos. El código repara estos problemas antes de evaluar cada individuo.

La reparación está en `src/ga_optimizer.py`, función `repair_monotonic_centers` y en el método `decode_and_repair` de la clase `ChromosomeCodec`.

**Lo que hace la reparación:**
- Centros: se ordenan de menor a mayor dentro de cada variable y se clampean al rango [U_min, U_max]. Se impone una separación mínima entre centros consecutivos para que no se superpongan demasiado.
- Sigmas: se limitan a un rango válido (entre 2 por ciento y 50 por ciento del ancho del universo).
- Máscara de reglas: si se apagan todas las reglas (suma = 0), se enciende al menos la primera para que el sistema no quede vacío.
- Si un cromosoma viola restricciones estructurales o se degenera, se aplica una penalización de -100 en el fitness.

### 4.2 Poda de reglas

El bloque 3 del cromosoma tiene un interruptor 0/1 por cada regla. Cuando un interruptor es 0, esa regla no participa en la predicción. Esto reduce el número de reglas activas sin cambiar el tamaño del cromosoma.

Por ejemplo, en el Sistema B de 110 reglas, la corrida de la libreta del Avance 2 dejó **43 reglas activas de 110**, una reducción del 60.91 por ciento. La corrida de humo `--quick` de `src/` dejó 45 reglas (59.09 por ciento); se usa solo para comprobar que el código corre, no para reportar resultados.

**Entrada:** Cromosoma crudo con posibles valores absurdos.
**Proceso:** Reordena centros, limita sigmas, asegura al menos una regla activa.
**Salida:** Cromosoma reparado y válido.
**Por qué existe:** Evita que el algoritmo genético proponga sistemas físicamente imposibles o vacíos.

**Pregunta de reflexion:** ¿Por qué no dejar que el algoritmo elija cualquier centro sin repararlo? Porque podría proponer centros fuera del rango físico o desordenados, lo que rompería la interpretabilidad de las reglas difusas.

---

## 5. Protocolo de ejecución y repeticion

### 5.1 Configuracion GA estandar

- Población: al menos 30 individuos.
- Generaciones: al menos 50.
- Selección: torneo con K=3.
- Elitismo: 2 mejores intactos.
- Cruce: uniforme.
- Mutación: adaptativa (25 por ciento al 5 por ciento).
- Semilla fija para reproducibilidad.

### 5.2 Entrenamiento de candidatos

Durante la evolución, cada individuo se entrena 6 épocas rápidas en Train. Al terminar, el mejor cromosoma se **reentrena desde cero durante 30 épocas completas** antes de evaluar en Test.

**Entrada:** Mejor cromosoma encontrado.
**Proceso:** Entrenamiento completo de 30 épocas en Train con los mejores hiperparámetros y geometría.
**Salida:** Modelo final listo para Test.
**Por qué existe:** Las 6 épocas de evolución son solo para comparar candidatos rápido. Las 30 épocas finales son para que el modelo ganador alcance su mejor precisión real.

### 5.3 Cinco corridas independientes

Para asegurar que los resultados no sean por azar, se ejecutan 5 corridas con semillas diferentes: {10, 20, 30, 40, 50}. Se reporta el promedio y la desviación estándar (μ ± σ).

### 5.4 Modo rápido (--quick)

Para pruebas de humo, existe un modo `--quick` que usa solo el Sistema B, 1 semilla (10), población de 15 y 15 generaciones. Resultado obtenido: 45 reglas activas de 110 (reducción 59.09 por ciento), F1 de 0.9615 en Test, 110.78 segundos de tiempo GA. **Este modo solo verifica que el código funciona**; el resultado que se reporta en el Avance 2 es el de la corrida de la libreta (sección 5.5).

### 5.5 Resultado de la corrida de la libreta (Avance 2)

La libreta `02_avance2_mlp_fis_anfis.ipynb` ejecuta el GA con `pop=15`, `gen=15`, `seed=42`, 6 épocas rápidas y 30 épocas finales. Para no repetir la búsqueda en cada ejecución, guarda el mejor cromosoma en `results/avance2_ga_state.npz`. Si ese archivo y `results/avance2_ga_metrics.json` existen, la libreta **reutiliza la corrida** y solo reentrena el mejor cromosoma; si se borran, la búsqueda se ejecuta de nuevo.

| Métrica | Valor |
|---------|-------|
| Mejor fitness (evaluación rápida de 6 épocas) | 0.8538 |
| Fitness inicial de la población | 0.7909 |
| Reglas activas | 43 / 110 (−60.91%) |
| Parámetros (conteo estructural) | 7,638 (antes 19,430; −60.69%) |
| Macro F1 Validation | 0.9705 |
| Accuracy Test | 0.9705 |
| Macro F1 Test | 0.9703 |
| Tiempo de la búsqueda GA | 141.41 s |
| Mejores hiperparámetros | lr = 0.008135, batch = 16, weight_decay = 3.3e-6 |

**Cómo se leen estos números:**

- El **fitness 0.8538 no es el F1**. Es el puntaje ponderado que combina F1 de Validation, ahorro de reglas y ahorro de parámetros, medido con el modelo rápido de 6 épocas. El F1 final (0.9703) sale del reentrenamiento de 30 épocas, así que no deben compararse directamente.
- La **curva de convergencia** muestra el mejor fitness subiendo de 0.7909 a 0.8538 y estancándose en las generaciones 14 y 15. Con 15 individuos y 15 generaciones la búsqueda llegó a su meseta; no significa que el modelo no pueda mejorar con más presupuesto.
- El **fitness medio** oscila entre 0.73 y 0.81 porque el elitismo solo conserva 2 individuos; el resto se regenera por torneo, cruce y mutación.
- El conteo de **7,638 parámetros es estructural**: incluye 70 parámetros de premisas congeladas. Los consecuentes que Adam ajusta son 7,568 (43 reglas × 22 clases × 8 coeficientes).

**Qué se gana y qué se pierde:** frente al ANFIS B completo (110 reglas, 19,430 parámetros, Macro F1 Test 0.9840), la poda deja 43 reglas y 7,638 parámetros, pero baja 1.37 puntos de F1 Test. Ese es el intercambio que busca H1: mucha menos complejidad con una pérdida menor a 2 puntos.

**Artefactos de la corrida:**

- `results/avance2_ga_state.npz`: centros, sigmas, máscara y fitness del mejor cromosoma.
- `results/avance2_ga_metrics.json`: métricas, hiperparámetros e historial de fitness.
- `results/avance2_extracted_rules_B.txt`: 43 reglas legibles por cultivo.
- `figures/avance2/avance2_ga_convergence.png`: mejor fitness y fitness medio por generación.
- `figures/avance2/avance2_ga_mfs.png`: campanas antes y después de PyGAD.

**Para repetir la búsqueda desde cero:** borrar `avance2_ga_state.npz` y `avance2_ga_metrics.json`, y volver a ejecutar la libreta; o lanzar `uv run python -m src.ga_optimizer --systems B --seeds 42 --pop 15 --gen 15`.

---

## 6. Resumen del algoritmo genético en este proyecto

| Concepto | Valor o descripción |
|----------|---------------------|
| Librería | PyGAD |
| Cromosoma | 3 bloques: hiperparámetros, geometría MF, máscara de reglas 0/1 |
| Población | 30 (estándar), 15 (modo rápido y libreta del Avance 2) |
| Generaciones | 50 (estándar), 15 (modo rápido y libreta del Avance 2) |
| Selección | Torneo K=3 |
| Elitismo | 2 mejores intactos |
| Cruce | Uniforme |
| Mutación | Adaptiva 25% → 5% |
| Fitness | 0.75·F1 + 0.15·ahorro_reglas + 0.10·ahorro_params - 100·invalidez |
| Evaluación fitness | Solo en Validation (nunca Test) |
| Épocas rápidas en evolución | 6 |
| Épocas finales de reentrenamiento | 30 |
| Semillas | 10, 20, 30, 40, 50 (barrido); 42 (libreta del Avance 2) |
| Resultado reportado (Sistema B) | 43/110 reglas, 7,638 parámetros, F1 Test 0.9703 |

---

Este documento cubre los algoritmos genéticos. El siguiente documento (`04_glosario_hiperparametros.md`) cataloga todos los hiperparámetros del proyecto. Para la decisión de mantener PyTorch/NumPy en lugar de `scikit-fuzzy`, ver `docs/12_decision_skfuzzy_vs_pytorch.md`.
