# Guía Metodológica y Protocolo Experimental

## Proyecto: Sistema Inteligente e Interpretable para la Prescripción Agrícola mediante Sistemas Difusos Optimizado con pyGAD (Dataset: Crop Recommendation)

## 1. OBJETIVO DEL PROYECTO

Diseñar, optimizar y evaluar comparativamente un **Sistema de Inferencia Difuso Tipo Mamdani/Sugeno** para la clasificación e interpretabilidad de recomendación de cultivos a partir de variables edafoclimáticas.

La optimización se realizará de forma simultánea sobre:

1. Los parámetros geométricos (centros, anchuras y formas) de las **funciones de membresía (MFs)** de entrada y salida.

2. La **selección, supresión y ajuste de la base de reglas difusas** (matriz de activación binaria y asignación de consecuentes).

El propósito central es analizar cuantitativamente la relación de compromiso (*trade-off*) entre:

* **Desempeño de clasificación** (Exactitud, F1-Score Macro).

* **Parsimonia e interpretabilidad del sistema difuso** (Número de reglas activas retenidas y legibilidad lingüística).

* **Costo computacional** (Tiempo de optimización y tiempo de inferencia por muestra).

## 2. ESPECIFICACIÓN DEL DATASET Y PREPROCESAMIENTO

### 2.1 Dataset Obligatorio

Se utilizará exclusivamente el **`Crop Recommendation Dataset`** (UCI/Kaggle).

* **Registros totales:** 2,200 muestras.

* **Número de Clases (**$N_c$**):** 22 cultivos agrícolas (*rice, maize, chickpea, kidneybeans, pigeonpeas, mothbeans, mungbean, blackgram, lentil, pomegranate, banana, mango, grapes, watermelon, muskmelon, apple, orange, papaya, coconut, cotton, jute, coffee*).

* **Distribución:** Totalmente balanceado ($100$ muestras por cultivo).

### 2.2 Variables y Universos de Discurso ($U$)

Se prohíbe la adición o eliminación de atributos. Los universos de discurso $U$ deben permanecer fijos durante todo el proceso de optimización genético-difuso:

| Variable | Atributo | Universo de Discurso Fijo ($U$) | Unidad | 
| ----- | ----- | ----- | ----- | 
| **Entrada 1** | Nitrógeno ($N$) | $[0, 140]$ | $\text{kg/ha}$ | 
| **Entrada 2** | Fósforo ($P$) | $[5, 145]$ | $\text{kg/ha}$ | 
| **Entrada 3** | Potasio ($K$) | $[5, 205]$ | $\text{kg/ha}$ | 
| **Entrada 4** | Temperatura ($T$) | $[8.0, 45.0]$ | $^\circ\text{C}$ | 
| **Entrada 5** | Humedad Relativa ($H$) | $[14.0, 100.0]$ | $\%$ | 
| **Entrada 6** | $pH$ del suelo ($pH$) | $[3.5, 10.0]$ | Adimensional | 
| **Entrada 7** | Precipitación ($R$) | $[20.0, 300.0]$ | $\text{mm}$ | 
| **Salida (**$Y$**)** | Tipo de Cultivo | $[1, 22]$ (Etiquetas ordinales mermadas a clases) | Categoría | 

### 2.3 Partitioning y Protocolo de Validación

* **Train / Test Split:** 80% Entrenamiento ($1,760$ muestras) y 20% Prueba ($440$ muestras).

* **Estratificación:** Asignación homogénea de clases en ambos subconjuntos.

* **Semilla fija de partición:** `random_state = 42`.

---

## 3. CONFIGURACIONES DIFUSAS Y ESTRUCTURA DE REGLAS

### 3.1 Estructura Semántica de las Reglas Difusas

Las reglas que entran en juego en la base de conocimientos siguen la estructura canónica difusa tipo Mamdani de 7 antecedentes y 1 consecuente:

$$\text{Regla } k: \text{\textbf{SI }} (N \text{ es } A_1^k) \text{ Y } (P \text{ es } A_2^k) \text{ Y } (K \text{ es } A_3^k) \text{ Y } (T \text{ es } A_4^k) \text{ Y } (H \text{ es } A_5^k) \text{ Y } (pH \text{ es } A_6^k) \text{ Y } (R \text{ es } A_7^k) \text{\textbf{ ENTONCES }} Y \text{ es } C^k$$

Donde:
* $A_j^k$ representa el término lingüístico asignado a la variable de entrada $j$ (ej. *Bajo, Medio, Alto*).
* $C^k \in \{1, 2, \dots, 22\}$ es la clase de cultivo prescrita por la regla $k$.

### 3.2 Configuraciones Difusas Obligatorias (Baselines)

Cada equipo deberá diseñar, optimizar y comparar **tres arquitecturas difusas** con diferente resolución granular y base de reglas iniciales:

| Configuración | Términos Lingüísticos por Entrada | Términos Salida | Máximo Teórico de Reglas ($N_{max}$) | Reglas Candidatas Iniciales ($N_{init}$) |
| ----- | ----- | ----- | ----- | ----- |
| **Controlador/Sistema A** | 3 Términos (Bajo, Medio, Alto) | 22 Clases | $3^7 = 2,187$ | 66 reglas (Extraídas por Medoides/FCM por clase) |
| **Controlador/Sistema B** | 5 Términos (Muy Bajo, Bajo, Medio, Alto, Muy Alto) | 22 Clases | $5^7 = 78,125$ | 110 reglas (5 prototipos $\times 22$ clases) |
| **Controlador/Sistema C** | 7 Términos (NVB, NB, NM, ZE, PM, PB, PVB) | 22 Clases | $7^7 = 823,543$ | 154 reglas (7 prototipos $\times 22$ clases) |

### 3.3 Reglas Difusas Ejemplares Iniciales en Juego

A modo de ilustración de la base de conocimientos inicial (extraída de los datos o definidas por agronómicamente):

* **Regla 1 (Arroz / Rice):**
  > **SI** Nitrógeno es *Alto* **Y** Fósforo es *Medio* **Y** Potasio es *Medio* **Y** Temperatura es *Media* **Y** Humedad es *Alta* **Y** $pH$ es *Neutro/Medio* **Y** Precipitación es *Muy Alta* **ENTONCES** Cultivo es **Arroz**.

* **Regla 2 (Garbanzo / Chickpea):**
  > **SI** Nitrógeno es *Bajo* **Y** Fósforo es *Alto* **Y** Potasio es *Alto* **Y** Temperatura es *Baja* **Y** Humedad es *Baja* **Y** $pH$ es *Neutro/Medio* **Y** Precipitación es *Baja* **ENTONCES** Cultivo es **Garbanzo**.

* **Regla 3 (Café / Coffee):**
  > **SI** Nitrógeno es *Alto* **Y** Fósforo es *Medio* **Y** Potasio es *Medio* **Y** Temperatura es *Media* **Y** Humedad es *Alta* **Y** $pH$ es *Ligeramente Ácido* **Y** Precipitación es *Alta* **ENTONCES** Cultivo es **Café**.

---

## 4. RESTRICCIONES EXPERIMENTALES OBLIGATORIAS

El incumplimiento de cualquiera de las siguientes restricciones **invalidará** los resultados:

1. **Uso Exclusivo de pyGAD:** La optimización evolutiva debe implementarse únicamente con la librería `pygad`.

2. **Invarianza de Universos de Discurso:** Queda estrictamente prohibido el escalamiento dinámico de límites o ajuste automático de rangos durante la ejecución del GA.

3. **Mantenimiento de Validez Semántica (Reparación de Cromosomas):**
   * Ningún centro de función de membresía puede salirse del rango $[U_{min}, U_{max}]$.
   * Las anchuras ($\sigma$ o $w$) deben ser estrictamente positivas ($\sigma > 0$).
   * Se deben evitar funciones degeneradas o solapamientos nulos mediante penalización explícita.

4. **Prohibición de Ruido Artificial:** No se permite agregar ruido ni valores atípicos artificiales al dataset durante el benchmark.

---

## 5. ESTRUCTURA DEL CROMOSOMA Y FUNCIÓN FITNESS EN PYGAD

### 5.1 Codificación del Cromosoma

El cromosoma en `pyGAD` estará vectorizado en tres secciones continuas/discretas:

$$
\text{Cromosoma} = [\underbrace{\theta_{MF\_in}}_{\text{Parámetros MFs Entrada}}, \, \underbrace{\theta_{MF\_out}}_{\text{Parámetros MFs Salida}}, \, \underbrace{R_{active}}_{\text{Vector Binario de Reglas}}]
$$

* **Sección A (**$\theta_{MF\_in}$**):** Vértices/centros y desviaciones de las MFs de las 7 variables.
* **Sección B (**$\theta_{MF\_out}$**):** Parámetros o etiquetas consecuentes del sistema difuso.
* **Sección C (**$R_{active}$**):** Vector genético discreto $\{0, 1\}$ donde $1$ activa la regla difusa específica y $0$ la desactiva (supresión evolutiva de reglas redundantes o ruidosas).

### 5.2 Función Fitness Multiobjetivo

Se define una función de aptitud que maximiza la precisión sintáctica y penaliza la complejidad estructural (parsimonia) para garantizar la **interpretabilidad por diseño**:

$$
f_{fitness} = w_1 \cdot \text{F1-Score Macro} + w_2 \cdot \left(1 - \frac{N_{reglas\_activas}}{N_{reglas\_totales}}\right) - w_3 \cdot P_{invalid}
$$

**Constantes y Pesos Obligatorios:**
* $w_1 = 0.85$ (Peso al desempeño predictivo/F1-Score).
* $w_2 = 0.15$ (Peso a la parsimonia e interpretabilidad por reducción de reglas).
* $w_3 = 100.0$ (Factor de penalización $P_{invalid}$ por cromosomas degenerados).
* Condición estricta: $w_1 + w_2 = 1.0$.

---

## 6. PROTOCOLO EXPERIMENTAL Y REPETIBILIDAD

1. **Configuración Mínima de pyGAD:**
   * Tamaños de Población ($sol\_per\_pop$) $\ge 30$.
   * Número de Generaciones ($num\_generations$) $\ge 50$.
   * Operadores: Cruce uniforme; Mutación gaussiana/aleatoria adaptable.

2. **Repetibilidad:**
   * Cada experimento (Sistema A, B y C) debe ejecutarse **obligatoriamente 5 veces independientes** utilizando semillas aleatorias distintas (`random_seed` $\in \{10, 20, 30, 40, 50\}$).
   * Se deben reportar la **media (**$\mu$**)** y la **desviación estándar (**$\sigma$**)** de todas las métricas evaluadas.

---

## 7. MATRIZ DE RESULTADOS OBLIGATORIA

La siguiente tabla comparativa debe incluirse de manera obligatoria en el informe final, indicando explícitamente qué reglas sobrevivieron tras el proceso evolutivo:

| Métrica | Sistema A (3 Términos) | Sistema B (5 Términos) | Sistema C (7 Términos) | 
| ----- | ----- | ----- | ----- | 
| **Fitness Promedio (**$\mu \pm \sigma$**)** |  |  |  | 
| **Fitness Máximo Alcanzado** |  |  |  | 
| **Exactitud (Accuracy) Test (%)** |  |  |  | 
| **F1-Score Macro Test** |  |  |  | 
| **Reglas Activas Finales (**$\mu$**)** |  |  |  | 
| **Detalle de Reglas Activas Seleccionadas** | Ej.<br>1. Regla 2 (Garbanzo)<br>2. Regla 5 (Algodón)<br>3. Regla 12 (Arroz)<br>4. Etc. | Ej.<br>1. Regla 1 (Arroz)<br>2. Regla 8 (Manzana)<br>3. Regla 14 (Café)<br>4. Etc. | Ej.<br>1. Regla 3 (Maíz)<br>2. Regla 9 (Uva)<br>3. Regla 22 (Papaya)<br>4. Etc. |
| **Porcentaje de Reducción de Reglas (%)** |  |  |  | 
| **Nº de Parámetros Optimizados (Genes)** |  |  |  | 
| **Tiempo de Optimización GA (s)** |  |  |  | 
| **Tiempo de Inferencia por Muestra (ms)** |  |  |  | 
| **Uso Aproximado de Memoria (MB)** |  |  |  | 

---

## 8. PREGUNTAS DE ANÁLISIS CRÍTICO (EVALUACIÓN DE DISCUSIÓN)

1. Si el sistema de 7 términos obtiene el mayor F1-score pero requiere un tiempo de optimización 8 veces superior al de 3 términos, ¿cuál representa la mejor solución técnica en un entorno agrícola embebido?

2. ¿Aumentar el número de términos lingüísticos garantiza siempre una mejora en la interpretabilidad de las reglas difusas? Argumente el concepto de *overfitting* de funciones de membresía.

3. Analice el efecto de la supresión de reglas por el GA: Si la desactivación del 40% de las reglas mantiene el F1-Score inalterado, ¿qué conclusiones se obtienen sobre la redundancia del conocimiento experto o las reglas redundantes?

4. Compare la complejidad computacional en tiempo de inferencia ($\text{ms/muestra}$) frente al número de reglas activas reales retenidas por el cromosoma evolutivo.

5. Analice las reglas difusas que fueron eliminadas por el GA frente a las que permanecieron activas: ¿Qué patrones edafoclimáticos resultaron ser los más determinantes para la clasificación?

---

## 9. ESTRUCTURA DEL ENTREGABLE FINAL

1. **Introducción:** Fundamentos de Lógica Difusa Mamdani/Sugeno, Algoritmos Genéticos con pyGAD e interpretabilidad en agricultura inteligente.

2. **Metodología:** Definición de MFs, variables edafoclimáticas, codificación del cromosoma, reglas difusas analizadas, penalizaciones y función fitness multiobjetivo.

3. **Resultados:** Curvas de convergencia evolutiva (Generación vs. Fitness), matrices de confusión, gráfico de solapamiento de MFs optimizadas y la Tabla Obligatoria de Resultados con desglose de reglas activas.

4. **Discusión:** Análisis crítico guiado por las preguntas de la Sección 8.

5. **Conclusiones y Trabajo Futuro:** Compromiso entre rendimiento e interpretabilidad (*trade-off*).