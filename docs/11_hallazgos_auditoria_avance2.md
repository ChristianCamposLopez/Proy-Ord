# 11. Hallazgos y Auditoria del Avance 2

Este documento explica qué ocurrió realmente al ejecutar `02_avance2_mlp_fis_anfis.ipynb`, qué significan sus numeros y como demostramos que los resultados son honestos y confiables. No se asume conocimiento previo.

Todos los numeros citados provienen de los archivos `results/avance2_*.csv` y `results/avance2_mlp_metrics.json`, generados al ejecutar la libreta de principio a fin con:

```
uv run jupyter nbconvert --to notebook --execute --inplace 02_avance2_mlp_fis_anfis.ipynb
```

La decisión de mantener el motor difuso en PyTorch/NumPy y no migrar a `scikit-fuzzy` se justifica aparte en `docs/12_decision_skfuzzy_vs_pytorch.md`.

---

## 1. Resumen Ejecutivo del Avance 2

El proyecto tiene 2,200 parcelas de cultivos, cada una con 7 variables de suelo y clima (N, P, K, temperatura, humedad, pH, lluvia) y una etiqueta con el cultivo recomendado entre 22 opciones. Las parcelas se dividen en 60% para entrenamiento (1,320), 20% para ajuste (440) y 20% para examen final (440), con la misma semilla (42) para todos.

En el examen final (Test), compiten cuatro familias de modelos:

**Familia 1: Red Neuronal Clasica (CropMLP)**
Entrada: 7 variables. Proceso: red densa de 7 entradas, 64 neuronas, apagado aleatorio del 20%, 32 neuronas y 22 salidas (una por cultivo), entrenada 30 epocas con el optimizador Adam. Salida: una probabilidad por cultivo y el cultivo con mayor puntaje.
Resultado en Test de la MLP Base: Accuracy 0.9591, Macro F1 0.9587, 3,318 parametros entrenables. Funciona como "caja negra": acierta pero no explica por qué.

Sobre esa base se probaron seis arquitecturas adicionales (ANN-1 a ANN-6) con distintas profundidades, activaciones, BatchNorm, dropout y optimizadores. La selección se hizo exclusivamente por Macro F1 en Validation y solo la ganadora se evaluó en Test para la estimación oficial. La mejor fue **ANN-3** (`[128, 64, 32]`, LeakyReLU, BatchNorm1d, AdamW): Validation Macro F1 0.9797 y Test Macro F1 0.9863 con 12,534 parámetros, en línea con el Árbol de Decisión.

Además de la calidad, se midió el costo computacional de cada arquitectura: neuronas por capa densa, forma de la matriz de pesos (kernel denso), memoria del modelo, tiempo de entrenamiento e inferencia por muestra. ANN-3 ocupa ≈50.72 KB, entrena en ≈2.70 s (varía según la máquina) y predice en ≈0.00032 ms por parcela. La tabla oficial está en `results/avance2_mlp_tuning.csv`; la tabla con Test exploratorio para las siete arquitecturas está en `results/avance2_mlp_tuning_exploratorio.csv` y **no se usó para seleccionar**. La figura `figures/avance2/avance2_ann_vs_base.png` muestra la mejora de cada variante frente a la MLP Base: ANN-3 gana ≈+3.45 pp en Validation y ≈+2.76 pp en Test, a cambio de ≈9,216 parámetros adicionales.

**Familia 2: Sistemas Difusos Puros (PureSugenoFIS, orden 0)**
Entrada: las 7 variables en unidades físicas reales (kg/ha, °C, %, pH, mm). Proceso: se generan reglas difusas con K-Means por cultivo y se evalúan sin entrenamiento. Cada regla dice "SI ... ENTONCES ..." con campanas Gaussianas.
Salida: 3 sistemas con distinta cantidad de reglas.
Resultados en Test:
- Sistema A: 66 reglas, 3 términos, Accuracy 0.6705, Macro F1 0.6372
- Sistema B: 110 reglas, 5 términos, Accuracy 0.9227, Macro F1 0.9214
- Sistema C: 154 reglas, 7 términos, Accuracy 0.9455, Macro F1 0.9442

**Origen de las reglas:** cada cultivo se agrupa con K-Means en `K` clústeres sobre Train; cada centroide se traduce al término lingüístico más cercano de cada variable. No se usa la rejilla completa. El Sistema B tiene 110 reglas, pero solo **86 patrones únicos** de antecedente (21.8 % duplicados); A tiene 28 de 66 y C, 128 de 154. Las figuras por cultivo `avance2_fis_kmeans_<cultivo>.png` (22 cultivos), las dos vistas generales `avance2_fis_kmeans_all_crops.png` (proyección K-Means) y `avance2_fis_kmeans_rules_all_crops.png` (matriz de reglas), junto con `avance2_fis_rule_base.png` y `avance2_fis_rule_terms.png`, muestran el proceso y la base completa. Detalle en `docs/13_origen_reglas_kmeans.md`.

**Familia 3: Sistemas Neuro-Difusos (ANFISNetwork sin GA, orden 1)**
Entrada: las mismas reglas difusas que la familia 2. Proceso: una red de 5 capas ajusta los centros y anchos de las campanas y las salidas lineales de cada regla con el optimizador Adam durante 30 epocas.
Salida: los mismos 3 sistemas, pero ahora entrenables.
Resultados en Test:
- Sistema A: 66 reglas, 11,658 parametros, Accuracy 0.9045, Macro F1 0.9018
- Sistema B: 110 reglas, 19,430 parametros, Accuracy 0.9841, Macro F1 0.9840
- Sistema C: 154 reglas, 27,202 parametros, Accuracy 0.9682, Macro F1 0.9682

**Familia 4: Optimización Evolutiva (PyGAD sobre el Sistema B)**
Entrada: el Sistema B con 110 reglas y un cromosoma de 183 genes (3 hiperparámetros, 70 parámetros de membresía y 110 interruptores). Proceso: 15 individuos y 15 generaciones; el fitness se calcula solo en Validation y combina precisión, ahorro de reglas y ahorro de parámetros. El mejor cromosoma se reentrena 30 épocas.
Resultado en Test: 43 reglas activas de 110 (−60.91%), 7,638 parámetros (70 de premisas congeladas + 7,568 consecuentes ajustados), Accuracy 0.9705, Macro F1 0.9703. El mejor fitness registrado (0.8538) es el puntaje ponderado de la evaluación rápida de 6 épocas; **no es el F1 final**.

**Modelos clasicos de la Fase 1 (para referencia, en Test):**
- Regresion Logistica: Accuracy 0.9705, Macro F1 0.9703
- Arbol de Decision: 34 hojas, Accuracy 0.9864, Macro F1 0.9862
- Random Forest: Accuracy 0.9977, Macro F1 0.9977
- k-NN (k=5): Accuracy 0.9659, Macro F1 0.9658
- SVM (RBF): Accuracy 0.9841, Macro F1 0.9840

---

## 2. Los 4 Grandes Hallazgos Tecnicos y su Interpretacion Pedagogica

### Hallazgo 1 — El poder de ensenar a las reglas (ANFIS vs. FIS Puro)

En el Sistema B, el FIS Puro obtiene Macro F1 0.9214 en Test con 110 reglas fijas. El ANFIS sin GA, usando exactamente las mismas 110 reglas, obtiene Macro F1 0.9840 en Test. La mejora es de 6.26 puntos porcentuales sin anadir una sola regla.

**Entrada:** las 110 reglas del FIS Puro y los datos de Train.
**Proceso:** ANFIS ajusta la posicion (centro) y el ancho (sigma) de cada campana Gaussiana, y ajusta los pesos lineales de salida de cada regla, con el optimizador Adam durante 30 epocas.
**Salida:** Macro F1 pasa de 0.9214 a 0.9840.

**Analogia cotidiana:** Imagina un equipo de futbol con 11 jugadores fijos (las reglas). El FIS Puro los deja jugar en posiciones fijas todo el partido. El ANFIS es el entrenador que, durante el partido, mueve a cada jugador unos metros a la izquierda o derecha segun lo que este ocurriendo en el campo. Los jugadores son los mismos, pero juegan mejor porque se adaptan al contexto.

**Por qué importa:** Demuestra que una regla difusa no tiene que estar fija para ser valiosa. El aprendizaje puede mejorar una base de reglas legible sin destruir su interprebilidad.

### Hallazgo 2 — Mas reglas no siempre es mejor (el sobreajuste del Sistema C)

El Sistema C tiene 154 reglas y 27,202 parametros, mas que el Sistema B (110 reglas, 19,430 parametros). Sin embargo, en Test el Sistema C obtiene Macro F1 0.9682, inferior al Sistema B con 0.9840.

**Entrada:** sistemas A, B y C entrenados 30 epocas con Adam.
**Proceso:** se registra el Macro F1 en Train y en Validation en cada epoca.
**Salida:** los numeros reales de sobreajuste son:

| Sistema | F1 en Train (epoca 30) | F1 en Validation (epoca 30) | Brecha Train-Val | Mejor F1 en Validation | Epoca del mejor |
|---------|------------------------|-----------------------------|------------------|------------------------|-----------------|
| A | 0.9299 | 0.9081 | 2.18 pp | 0.9215 | 29 |
| B | 0.9749 | 0.9583 | 1.65 pp | 0.9725 | 22 |
| C | 0.9735 | 0.9364 | 3.71 pp | 0.9728 | 3 |

El Sistema C alcanza su mejor puntaje en Validation en la epoca 3 (0.9728) y luego deja de mejorar en Validation mientras el F1 en Train sigue subiendo. La brecha de 3.71 puntos entre Train y Validation es la mayor de los tres sistemas. Esto es **sobreajuste**: el modelo memoriza detalles del entrenamiento que no sirven para parcelas nuevas.

**Analogia cotidiana:** Es como un estudiante que se aprende de memoria las respuestas exactas de los examens de practica del ano pasado. En los examens de practica saca 100, pero en el examen oficial con preguntas nuevas no sabe responder porque no entendi el tema, solo memorizo.

**Por qué importa:** Anadir complejidad (mas reglas, mas parametros) no garantiza mas precision. El Sistema B es el mejor equilibrio entre expresividad y generalizacion.

### Hallazgo 3 — Qué variables importan mas segun SHAP

El MLP es una caja negra: acierta pero no explica. Para entenderlo se usa SHAP, una tecnica que se ejecuta despues de entrenar y estima cuan importante fue cada variable en las decisiones del modelo.

**Entrada:** el MLP entrenado y las 440 parcelas de Test.
**Proceso:** se calcula el valor medio absoluto de SHAP para cada una de las 7 variables.
**Salida:** importancia media |SHAP| por variable:

| Variable | Nombre completo | Importancia media |SHAP| |
|----------|-----------------|-------------------|------|
| P | Fosforo | 2.70 |
| N | Nitrogeno | 2.52 |
| humidity | Humedad | 2.31 |
| rainfall | Lluvia | 1.99 |
| K | Potasio | 1.36 |
| temperature | Temperatura | 0.45 |
| ph | pH | 0.21 |

**Analogia cotidiana:** Es como probar a quitarle un ingrediente a la vez a un guiso para descubrir cuál le daba el sabor principal. Si al quitar el ajo el guiso sabe insípido, el ajo era importante.

**Por qué importa (reflexion critica):** SHAP es una explicacion indirecta y posterior (post-hoc). No da reglas escritas en lenguaje humano, solo numeros de importancia. Para un agronomo que necesita saber "¿por qué recomienda arroz y no maiz?", una respuesta del tipo "el Fosforo tuvo importancia 2.70" es insuficiente. Una regla difusa como "SI el Nitrógeno es Alto Y la Humedad es Alta ENTONCES Arroz" es directamente interpretable y validable en el campo.

### Hallazgo 4 — La evolución reduce reglas sin destruir la precisión (PyGAD)

Aunque ANFIS B alcanza Macro F1 0.9840 en Test, mantiene encendidas el 100% de sus 110 reglas y usa 19,430 parámetros entrenables. El Árbol de Decisión de la Fase 1 acierta con solo 34 hojas.

**Entrada:** ANFIS B con 110 reglas activas y un cromosoma de 183 genes (3 hiperparámetros + 70 parámetros de membresía + 110 interruptores de regla).
**Proceso:** PyGAD evalúa cada cromosoma solo en Validation con el fitness `0.75·F1 + 0.15·ahorro de reglas + 0.10·ahorro de parámetros`, usando torneo, elitismo 2, cruce uniforme y mutación adaptativa de 25% a 5%. El mejor cromosoma se reentrena 30 épocas y se evalúa una única vez en Test.
**Salida:** con 15 individuos y 15 generaciones (seed 42), sobreviven 43 de 110 reglas (−60.91%), los parámetros bajan de 19,430 a 7,638 y el Macro F1 en Test es 0.9703, solo 1.37 puntos por debajo del ANFIS B completo.

**Analogia cotidiana:** Un menú de restaurante con 50 platos. El chef nota que 30 nunca se piden y los quita del menú, dejando solo los 20 que realmente se venden. El menú sigue siendo un menú, pero más corto y fácil de leer.

**Meta cumplida en el Avance 2:** la meta era reducir al menos el 40% de reglas activas perdiendo menos de 2 puntos de Macro F1. La corrida preliminar la supera (−60.91% de reglas, −1.37 puntos). El barrido de 5 semillas con `pop=30` y `gen=50` queda para la entrega final.

---

## 3. Auditoria de Integridad: ¿Por qué las notas son tan altas sin haber "hecho trampa"?

El resultado de ANFIS B (0.9840 de F1 en Test) es alto y puede generar desconfianza. La Sección 7 de la libreta aplica cinco pruebas para descartar fuga de datos (data leakage) o errores de código.

### Prueba 1 — Cero filas duplicadas

**Entrada:** los archivos `data/train.csv`, `data/val.csv` y `data/test.csv`.
**Proceso:** se comparan todas las filas de las tres particiones, tanto dentro de cada una como entre ellas.
**Salida:**
- Filas repetidas dentro de Train: 0
- Filas repetidas dentro de Validation: 0
- Filas repetidas dentro de Test: 0
- Filas de Test identicas a Train: 0
- Filas de Test identicas a Validation: 0
- Filas de Validation identicas a Train: 0

**Conclusión:** Ninguna parcela aparece en dos particiones distintas. No hay fuga por duplicados.

### Prueba 2 — El techo lo pone el problema, no el modelo

**Entrada:** las variables de entrada de Train, Validation y Test, y las etiquetas reales.
**Proceso:** se entrena un modelo trivial (clase mayoritaria) y un modelo geometrico simple (1-NN, vecino más cercano) para medir qué tan separable es el problema por si solo.
**Salida:**
- Exactitud de clase mayoritaria en Test: 0.0455 (siempre decir el cultivo más frecuente)
- Exactitud de 1-NN en Test: 0.9864

**Analogia cotidiana:** Es como si los cultivos estuvieran en regiones tan distintas de un mapa que, para saber en qué región cae un punto nuevo, basta con mirar el punto más cercano. Eso significa que el problema tiene fronteras naturales bien definidas.

**Conclusión:** Que ANFIS B llegue a 0.9840 es coherente con la geometría del dataset, no un artefacto de código. De hecho, la MLP Base (0.9591) queda por debajo de este techo, lo que indica que esa red no aprovecha todo el potencial del problema; la ANN-3 seleccionada por Validation (0.9863) sí lo alcanza.

### Prueba 3 — Errores con sentido agronómico

**Entrada:** las predicciones de ANFIS B en las 440 parcelas de Test.
**Proceso:** se identifican las parcelas donde el modelo se equivocó y se comparan el cultivo real con el predicho.
**Salida:** ANFIS B comete solo 7 errores en Test, y ninguno es aleatorio:

| Cultivo real | Cultivo predicho | Veces |
|--------------|------------------|-------|
| rice | jute | 2 |
| watermelon | muskmelon | 2 |
| mothbeans | blackgram | 1 |
| mothbeans | lentil | 1 |
| coffee | maize | 1 |

**Interpretación:** `rice` y `jute` necesitan humedad y precipitación altas; `watermelon` y `muskmelon` son cucurbitáceas con necesidades similares; `mothbeans`, `blackgram` y `lentil` son legumbres con Nitrógeno y Potasio parecidos; `coffee` y `maize` comparten rangos de temperatura y pH. Los errores ocurren entre cultivos "hermanos" (solapamiento físico), no al azar.

**Conclusión:** Los errores son predecibles desde el conocimiento agronómico, lo cual refuerza la confianza en el modelo en lugar de debilitarla.

### Prueba 4 — Explicación de la brecha Validation (0.9591) vs. Test (0.9841)

**Entrada:** los resultados de ANFIS B en Validation y Test.
**Proceso:** se observa que Validation da Macro F1 0.9583 y Test da 0.9840, una diferencia de 2.57 puntos a favor de Test, cuando se esperaría que Validation fuera igual o mejor que Test.
**Salida:** ambos conjuntos tienen 20 muestras por cultivo (440 en total). Como cada cultivo tiene pocas muestras, unos pocos casos difíciles concentrados por azar en Validation (por ejemplo, `jute` con recall 0.80, `mothbeans` con 0.75, `watermelon` con 0.75) mueven el promedio global. En Test esos mismos cultivos mejoran (`jute` 1.00, `mothbeans` 0.90, `watermelon` 0.90).

**Analogia cotidiana:** Es como lanzar una moneda 20 veces. Puede salir cara 12 veces y cruz 8 por azar, incluso si la moneda es justa. Con 100 lanzamientos el resultado se acercaría más al 50-50. Con solo 20 muestras por cultivo, el azar tiene más influencia.

**Conclusión:** La diferencia es ruido de muestreo en muestras pequeñas, no sesgo ni fuga de datos.

### Prueba 5 — Verificación matemática de arquitectura (3e-7)

**Entrada:** una instancia de `ANFISNetwork` construida con las mismas reglas y campanas que el FIS Puro, pero sin entrenar.
**Proceso:** se comparan los puntajes (scores) de ANFIS sin entrenar contra los del FIS Puro en las 440 parcelas de Test.
**Salida:** la diferencia máxima de puntajes entre ambos es 0.0000003 (2.98e-07), y las predicciones son idénticas en todas las parcelas.

**Conclusión:** La estructura matemática de ANFIS en espacio logarítmico replica exactamente al FIS Puro antes de entrenar. Toda la mejora de 0.9214 a 0.9840 en el Sistema B proviene del aprendizaje de Adam, no de una distorsión arquitectónica.

---

## 4. Nuevos Conceptos Pedagógicos (Definición + Analogía)

### Ruido de muestreo en muestras pequeñas

**Definición:** Cuando un conjunto de datos es pequeño, el promedio de sus resultados puede moverse mucho por azar, sin que haya un cambio real en la calidad del modelo.

**Analogía:** Lanzar una moneda 20 veces puede dar 12 caras y 8 cruces solo por azar, aunque la moneda sea justa. Con 1000 lanzamientos el resultado se acerca más al 50-50.

**Por qué aplica:** Cada cultivo tiene solo 20 muestras en Validation y 20 en Test. Unos pocos casos difíciles concentrados por azar en Validation mueven el Macro F1 global sin que exista un problema real.

---

### Brecha de generalización (Train vs. Validation)

**Definición:** La diferencia entre el desempeño del modelo en los datos de entrenamiento y en los datos de validación. Una brecha grande indica que el modelo memorizó el entrenamiento en lugar de aprender patrones generales (sobreajuste).

**Analogía:** Un estudiante que saca 100 en los exámenes de práctica (que ya vio) pero solo 70 en el examen oficial (preguntas nuevas). La brecha de 30 puntos indica que memorizó en lugar de entender.

**Por qué aplica:** El Sistema C tiene una brecha de 3.71 puntos entre Train y Validation, la mayor de los tres sistemas, lo cual confirma sobreajuste.

---

### Referencia 1-NN (Vecino más cercano)

**Definición:** Un modelo trivial que, para cada parcela nueva, busca la parcela de entrenamiento más parecida y predice el mismo cultivo. Sirve como techo geometrico: si este modelo simple ya acierta mucho, el problema es fácil de separar por su naturaleza.

**Analogía:** Para adivinar en qué ciudad vive una persona, buscar la persona más parecida a ella en una lista y suponer que vive en la misma ciudad.

**Por qué aplica:** 1-NN acierta 0.9864 en Test, demostrando que las fronteras entre cultivos están bien definidas en los datos.

---

### Verificación de equivalencia en frío (ANFIS sin entrenar vs. FIS Puro)

**Definición:** Evaluar una instancia de ANFIS antes de cualquier entrenamiento y comparar sus predicciones con las del FIS Puro. Si coinciden, la arquitectura está bien construida y cualquier mejora posterior se atribuye únicamente al aprendizaje.

**Analogía:** Construir un reloj de pared y comprobar que marca la hora correcta antes de ponerle pilas. Si ya marca bien sin pilas, el mecanismo está bien armado.

**Por qué aplica:** La diferencia máxima de puntajes es 0.0000003, lo cual demuestra que ANFIS replica exactamente al FIS Puro sin entrenar.

---

### Confusión entre clases hermanas

**Definición:** Errores del modelo que ocurren entre clases con características muy parecidas, en lugar de errores al azar entre clases distintas.

**Analogía:** Confundir dos gemelos idénticos es más comprensible que confundir a un adulto con un bebé.

**Por qué aplica:** Los 7 errores de ANFIS B en Test ocurren entre cultivos con necesidades de suelo y clima casi idénticas (`rice`/`jute`, `watermelon`/`muskmelon`, legumbres entre sí).

---

Este documento es autocontenido y se basa exclusivamente en los archivos `results/avance2_*.csv`, `results/avance2_*.json`, `results/avance2_extracted_rules_B.txt` y la ejecución de `02_avance2_mlp_fis_anfis.ipynb`.
