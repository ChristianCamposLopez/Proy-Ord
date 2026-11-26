# Guía Metodológica y Protocolo Experimental

## Proyecto: Optimización Multiobjetivo de Redes Neuronales mediante Algoritmos Genéticos con pyGAD e Interpretabilidad (XAI) para Prescripción Agrícola

## 1. OBJETIVO DEL PROYECTO

Utilizar la biblioteca **pyGAD** para optimizar una Red Neuronal Artificial de tipo Perceptrón Multicapa (**MLP**) mediante un Algoritmo Genético, considerando de manera simultánea dos objetivos en conflicto:

1. **Maximizar el F1-Score Macro (o Accuracy)** sobre el conjunto de validación para la recomendación de 22 cultivos edafoclimáticos.
2. **Minimizar la cantidad de parámetros entrenables (TP)** de la red neuronal para reducir la complejidad del modelo y el costo computacional de inferencia.

Adicionalmente, se incorporará un **Módulo de Explicabilidad post-hoc mediante SHAP (SHapley Additive exPlanations)** para otorgar interpretabilidad técnica a la arquitectura "caja negra" optimizada.

---

## 2. ESPECIFICACIÓN DEL DATASET Y PREPROCESAMIENTO

### 2.1 Dataset Obligatorio
Se utilizará exclusivamente el **`Crop Recommendation Dataset`** (Kaggle/UCI).

* **Registros totales:** 2,200 muestras.
* **Clases ($N_c$):** 22 cultivos agrícolas (*rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee*).
* **Atributos de entrada ($N_{in}$):** 7 variables continuas ($N, P, K, \text{Temperatura}, \text{Humedad}, pH, \text{Precipitación}$).

### 2.2 Protocolo de División de Datos (Split Obligatorio)
De acuerdo con el estándar experimental del proyecto:
* **60% Entrenamiento (Train):** 1,320 muestras para ajustar los pesos del MLP via Backpropagation.
* **20% Validación (Validation):** 440 muestras utilizadas por el Algoritmo Genético (pyGAD) para calcular la función fitness de cada individuo.
* **20% Prueba (Test):** 440 muestras **reservadas exclusivamente para la evaluación final** de la red base (baseline) y la red optimizada ganadora.

*Las particiones deberán estratificarse por clase y mantenerse fijas durante todos los experimentos (`random_state=42`).*

---

## 3. ARQUITECTURA BASE (BASELINE OBLIGATORIO)

Todos los resultados obtenidos por el Algoritmo Genético deberán compararse contra la siguiente arquitectura estándar de referencia (Perceptrón Multicapa denso de 2 capas ocultas):

```python
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

# Hiperparámetros Baseline
LEARNING_RATE_BASE = 0.001
BATCH_SIZE_BASE = 32
OPTIMIZER_BASE = 'adam'

model_base = Sequential([
    Dense(64, activation='relu', input_shape=(7,)),
    Dropout(0.2),
    Dense(32, activation='relu'),
    Dense(22, activation='softmax')
])

model_base.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE_BASE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
```

---

## 4. ESPACIO DE BÚSQUEDA Y CODIFICACIÓN GENÉTICA

### 4.1 Variables a Optimizar mediante pyGAD
El algoritmo genético optimizará simultáneamente hiperparámetros de entrenamiento y variables estructurales del MLP:

* **Hiperparámetros de entrenamiento:**
  1. Tasa de aprendizaje (*Learning Rate* $\eta \in [0.0001, 0.01]$).
  2. Tamaño de lote (*Batch Size* $\in \{16, 32, 64, 128\}$).
  3. Optimizador ($0 = \text{Adam}, 1 = \text{RMSprop}, 2 = \text{SGD}$).
* **Parámetros estructurales:**
  4. Número de capas ocultas ($n\_dense\_layers \in \{1, 2, 3\}$).
  5. Neuronas Capa Oculta 1 ($16 \text{ a } 128$).
  6. Neuronas Capa Oculta 2 ($0 \text{ a } 64$).
  7. Neuronas Capa Oculta 3 ($0 \text{ a } 32$).
  8. Función de Activación ($0 = \text{ReLU}, 1 = \text{Tanh}, 2 = \text{LeakyReLU}$).
  9. Porcentaje de Dropout ($0.0 \text{ a } 0.5$).

### 4.2 Codificación del Cromosoma
Cada individuo se representará como un vector de genes discretos y continuos:

$$
\text{Cromosoma} = [\eta, \, \text{batch\_size}, \, \text{optimizer}, \, n\_layers, \, n_1, \, n_2, \, n_3, \, \text{activation}, \, \text{dropout}]
$$

*Ejemplo:* $[0.0025, \, 32, \, 0, \, 2, \, 48, \, 24, \, 0, \, 0, \, 0.15]$ (Red de 2 capas con 48 y 24 neuronas, ReLU, Adam, 15% dropout).

---

## 5. FUNCIÓN FITNESS MULTIOBJETIVO OBLIGATORIA

La función de aptitud evaluará a cada individuo equilibrando la precisión predictiva en validación y la parsimonia de la red (eficiencia en número de parámetros entrenables $TP$):

$$
\text{fitness} = w_1 \cdot \text{val\_accuracy} + w_2 \cdot \left(1 - \frac{TP - TP_{\min}}{TP_{\max} - TP_{\min}}\right)
$$

### Constantes y Valores Obligatorios:
* $w_1 = 0.70$ (Peso a la exactitud predictiva).
* $w_2 = 0.30$ (Peso a la minimización de parámetros).
* $TP_{\min} = 500$ (Parámetros mínimos aceptables para un MLP de 22 salidas).
* $TP_{\max} = 25,000$ (Parámetros máximos penalizados).
* Condición: $w_1 + w_2 = 1.0$.

*Nota: Si un individuo sobrepasa $TP_{\max}$ o presenta un comportamiento degenerado, la función fitness aplicará una penalización severa ($\text{fitness} = 0.0$).*

---

## 6. PROTOCOLO EXPERIMENTAL OBLIGATORIO

### Fase 1. Evaluación de la Red Base (Baseline)
1. Entrenar la arquitectura base durante **30 épocas** usando el conjunto `Train` y validando con `Validation`.
2. Registrar la curva de pérdida/exactitud.
3. Evaluar el modelo final sobre el conjunto reservado `Test`.

### Fase 2. Optimización evolutiva con pyGAD
1. Configuración mínima: **Población = 15 individuos**, **Generaciones = 15**.
2. **Entrenamiento Rápido por Individuo:** Durante la evaluación de fitness en la optimización, cada red se entrenará únicamente durante **5 épocas** usando `Train` y midiendo `val_accuracy` en `Validation`.
   * *Justificación:* Evaluar 5 épocas permite explorar eficientemente decenas de arquitecturas sin consumo excesivo de cómputo.
3. **El conjunto `Test` queda estrictamente prohibido durante esta fase.**

### Fase 3. Selección y Reentrenamiento del Mejor Individuo
1. Identificar el cromosoma que alcanzó el **máximo fitness** al finalizar las generaciones.
2. Reconstruir la arquitectura correspondiente a dicho individuo.
3. **Reentrenar la red ganadora desde cero durante 30 épocas completas** utilizando `Train` y `Validation`.

### Fase 4. Evaluación Final y Módulo XAI
1. Evaluar el modelo optimizado reentrenado sobre el conjunto `Test`.
2. Generar el reporte comparativo (Baseline vs. Modelo Optimizado).
3. **Análisis de Interpretabilidad SHAP:** Aplicar `shap.KernelExplainer` o `shap.DeepExplainer` sobre el subconjunto `Test` para extraer los gráficos *Summary Plot* y determinar la importancia global de cada una de las 7 variables edafoclimáticas.

---

## 7. MATRIZ Y TABLA COMPARATIVA OBLIGATORIA

La siguiente tabla deberá presentarse de manera obligatoria en el informe técnico:

| Métrica | Red Base (Baseline) | Red Optimizada (pyGAD) | Impacto / Variación (%) |
| :--- | :--- | :--- | :--- |
| **Accuracy en Test** | | | |
| **F1-Score Macro (Test)** | | | |
| **Parámetros Entrenables (TP)** | | | |
| **Capas Ocultas / Neuronas** | [64, 32] | Ej. [48, 24] | |
| **Hiperparámetros ($\eta$, Batch)** | $\eta=0.001$, Batch=32 | Ej. $\eta=0.0025$, Batch=64 | |
| **Tiempo de Inferencia (ms/muestra)** | | | |
| **Fitness Final Obtenido** | N/A | | |

---

## 8. PREGUNTAS DE ANÁLISIS CRÍTICO

El estudiante deberá responder de forma justificada y cuantitativa las siguientes interrogantes en su reporte:

1. **Compromiso Exactitud vs. Complejidad:** Si la red optimizada obtiene un $0.4\%$ menos de accuracy en Test que el Baseline, pero redujo los parámetros entrenables en un $60\%$, ¿cuál solución debería elegirse para un despliegue en dispositivos móviles o sensores de campo agrónomos? Justifique.
2. **Uso de Datos en Evaluación Evolutiva:** ¿Por qué no se debe incluir el conjunto `Test` durante el cálculo de la función fitness dentro del Algoritmo Genético? ¿Qué problema metodológico grave ocurriría si se hiciera?
3. **Épocas de Evaluación Rápida vs. Reentrenamiento:** ¿Por qué la metodología exige evaluar cada individuo del GA durante solo 5 épocas, pero reentrenar la solución ganadora durante 30 épocas?
4. **Interpretabilidad con XAI:** Con base en el análisis de SHAP obtenido, ¿cuáles son las 3 variables edafoclimáticas que mayor peso tienen en la prescripción del cultivo? ¿Coincide esta importancia con la lógica agronómica?
5. **Comportamiento del Espacio de Búsqueda:** Si la mutación en pyGAD genera individuos con menor fitness que sus padres, ¿por qué sigue siendo un operador indispensable en la optimización evolutiva?

---

## 9. ENTREGABLES DEL PROYECTO

1. **Código Fuente (`.ipynb` o `.py`):** Libreta totalmente ejecutable conteniendo la preparación de datos, la clase del GA con `pyGAD`, la construcción del MLP con Keras/TensorFlow, la evaluación final y los gráficos de SHAP.
2. **Reporte Técnico (`.pdf`):** Documento estructurado con Introducción, Metodología, Resultados, Gráficas de convergencia del GA, Matriz Comparativa, Análisis XAI y Conclusiones Críticas.
```

### Resumen de ajustes aplicados según el protocolo (Parcial 1):
- **Deep Learning Framework:** TensorFlow/Keras para la ANN + `pyGAD` para la neuroevolución.
- **División 60/20/20:** Cumple con la regla de Train, Validation (usado para Fitness) y Test (reservado para la evaluación final).
- **Evaluación Eficiente:** 5 épocas por individuo durante la fase evolutiva y 30 épocas para el reentrenamiento del modelo ganador.
- **Multiobjetivo:** Minimización del número de parámetros entrenables ($TP$) junto a la maximización de métricas predictivas.
- **Componente de Explicabilidad (XAI):** Módulo post-hoc con SHAP para resolver el dilema de caja negra y cumplir con el requisito de interpretabilidad.