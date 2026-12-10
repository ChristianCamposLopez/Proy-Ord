# CONTEXT.md — Proyecto Final: Computación Flexible (Crop Recommendation)

## 1. Objetivo y Regla Rectora (Rúbrica Oficial)
Integrar obligatoriamente las **tres áreas de la Computación Flexible** en un sistema unificado para recomendación interpretable de cultivos:
1. **Redes Neuronales**
2. **Sistemas Difusos**
3. **Algoritmos Genéticos (`pygad`)**

### Modelos Obligatorios a Evaluar y Comparar en `Test`
1. **Modelo Base (Baselines):** Árbol de Decisión de 34 hojas (`F1 = 0.986`, cota de referencia de complejidad) y Random Forest (`F1 = 0.998`).
2. **Red Neuronal Independiente (MLP):** Arquitectura densa estándar sin lógica difusa.
3. **Sistema Difuso Puro (FIS):** Sistemas A (3 términos), B (5 términos) y C (7 términos) sin ajuste neuronal.
4. **Sistema Híbrido sin Optimización (ANFIS):** Neuro-difuso entrenado únicamente por gradiente (`Adam`) con todas sus reglas activas.
5. **Sistema Híbrido Optimizado con GA (ANFIS + PyGAD):** Arquitectura neuro-difusa con hiperparámetros, geometría de MFs y selección/poda de reglas optimizadas evolutivamente.

---

## 2. Dataset, Universos de Discurso y Partición
- **Dataset:** *Crop Recommendation Dataset* (2,200 registros, 22 clases balanceadas de 100 muestras, sin nulos ni duplicados).
- **Universos de Discurso Fijos ($U$):**
  - `N`: $[0, 140]$ kg/ha
  - `P`: $[5, 145]$ kg/ha
  - `K`: $[5, 205]$ kg/ha
  - `temperature`: $[8.0, 45.0]$ °C
  - `humidity`: $[14.0, 100.0]$ %
  - `ph`: $[3.5, 10.0]$
  - `rainfall`: $[20.0, 300.0]$ mm
- **Partición Fija (`random_state=42`, estratificada):**
  - `Train`: 60% (1,320 muestras)
  - `Validation`: 20% (440 muestras) — **único conjunto permitido para calcular el fitness en PyGAD**.
  - `Test`: 20% (440 muestras) — **strictly forbidden** durante entrenamiento, selección o evolución genética.
- **Regla de Escalamiento:**
  - **FIS y ANFIS:** Usar las 7 variables en sus **unidades físicas originales** dentro de $U$ para mantener la interpretabilidad agronómica.
  - **MLP y Baselines:** Usar `MinMaxScaler` ajustado exclusivamente sobre `Train`.

---

## 3. Especificación Técnica de Cada Componente

### A. Red Neuronal Independiente (MLP)
- Arquitectura: `Dense(64, ReLU) -> Dropout(0.2) -> Dense(32, ReLU) -> Dense(22, Softmax)`.
- Entrenamiento: 30 épocas, `Adam(lr=0.001)`, `batch_size=32`, `CrossEntropyLoss`.
- Evaluar también con `SHAP` (`KernelExplainer` / `DeepExplainer`) en `Test` para contrastar explicabilidad *post-hoc* vs. reglas difusas nativas.

### B. Sistemas Difusos (Granularidades A, B y C)
Implementar 3 configuraciones con funciones Gaussianas $\mu_{ij}(x_i) = \exp\left(-\frac{(x_i - c_{ij})^2}{2\sigma_{ij}^2}\right)$ e inicialización de reglas mediante **Fuzzy C-Means (FCM) / K-Medoids por clase** (prohibido usar rejilla completa $3^7, 5^7, 7^7$):
- **Sistema A (3 términos: Bajo, Medio, Alto):** `66` reglas iniciales (3 prototipos $\times$ 22 cultivos).
- **Sistema B (5 términos: Muy Bajo, Bajo, Medio, Alto, Muy Alto):** `110` reglas iniciales (5 prototipos $\times$ 22 cultivos).
- **Sistema C (7 términos: NVB, NB, NM, ZE, PM, PB, PVB):** `154` reglas iniciales (7 prototipos $\times$ 22 cultivos).

### C. Sistema Híbrido (ANFIS Multiclase en PyTorch)
Implementar un ANFIS Takagi-Sugeno-Kang vectorizado en CPU con 22 salidas paralelas + `Softmax`:
1. **Capa 1 (Fuzzificación):** MFs Gaussianas parametrizadas por $(c_{ij}, \sigma_{ij})$.
2. **Capa 2 (Reglas):** Fuerza de disparo $w_r = \prod_{i=1}^7 \mu_{i,r}(x_i)$ (calcular en espacio logarítmico o con normalización temprana para evitar *underflow*).
3. **Capa 3 (Máscara de Poda y Normalización):** $\bar{w}_r = \frac{m_r w_r}{\sum_k m_k w_k + \epsilon}$, donde $m_r \in \{0, 1\}$.
4. **Capas 4 y 5 (Consecuentes y Logits):** Salidas Sugeno de orden 0 u orden 1 por cultivo $z_c = \sum_r \bar{w}_r f_{r,c}(x)$ entrenadas con `Adam` y `CrossEntropyLoss`.

### D. Optimización Evolutiva (`pygad`)
- **Cromosoma (3 bloques):**
  1. *Hiperparámetros de entrenamiento:* `learning_rate` $\in [10^{-4}, 10^{-2}]$, `batch_size` $\in \{16, 32, 64, 128\}$, regularización L2.
  2. *Geometría de MFs:* Centros $c_{ij} \in [U_{min}, U_{max}]$ y desviaciones $\sigma_{ij} > 0$.
  3. *Selección/Poda de reglas:* Vector binario $R_{active} \in \{0, 1\}^{N_{init}}$.
- **Reparación y Penalización:**
  - Garantizar orden monotónico de centros por variable ($c_{i,1} < c_{i,2} < \dots < c_{i,K}$), $c_{ij} \in [U_{min}, U_{max}]$, $\sigma_{ij} \ge \sigma_{\min}$ y $\sum m_r \ge 1$.
  - Si un cromosoma viola restricciones estructurales o degenera, aplicar penalización $-100.0 \cdot P_{invalid}$.
- **Función Fitness Multiobjetivo (evaluada en `Validation`):**
  $$\text{fitness} = w_1 \cdot F1_{\text{val}} + w_2 \cdot \left(1 - \frac{R_{\text{activas}}}{R_{\text{totales}}}\right) + w_3 \cdot \left(1 - \frac{TP - TP_{\min}}{TP_{\max} - TP_{\min}}\right) - 100.0 \cdot P_{invalid}$$
  *(Usar $w_1 = 0.75, w_2 = 0.15, w_3 = 0.10$ y realizar barrido de pesos para construir el frente de Pareto).*
- **Protocolo de Ejecución y Repetibilidad:**
  - Configuración GA: `sol_per_pop >= 30`, `num_generations >= 50` (o mínimo `15x15` para pruebas rápidas de Avance 2), cruce uniforme y mutación adaptativa.
  - Durante la evolución, entrenar cada individuo **5 a 8 épocas rápidas** en `Train` y evaluar en `Validation`.
  - Al finalizar, reentrenar el mejor cromosoma desde cero durante **30 épocas completas** antes de evaluar en `Test`.
  - Ejecutar **5 corridas independientes** con semillas `{10, 20, 30, 40, 50}` y reportar $\mu \pm \sigma$.

---

## 4. Artefactos de Salida Requeridos por el Código
1. **Tablas Comparativas en `Test` ($\mu \pm \sigma$):** Accuracy, Macro F1-Score, Reglas activas finales, % reducción de reglas, Parámetros entrenables ($TP$), Tiempo de optimización GA (s) y Tiempo de inferencia (ms/muestra) para los 5 modelos y las 3 granularidades (A, B, C).
2. **Gráficas:**
   - Curvas de convergencia del fitness en PyGAD (Generación vs. Fitness).
   - Frente de Pareto (`Macro F1` vs. `Reglas Activas`, señalando la referencia de 34 hojas del Árbol de Decisión).
   - MFs antes y después de la optimización genética (verificando solapamiento y no *overfitting*).
   - `SHAP Summary Plot` del MLP y matrices de confusión.
3. **Extracción de Conocimiento:** Imprimir en texto legible las reglas difusas activas sobrevivientes más relevantes por cultivo (ej. `SI N es Alto Y Humedad es Alta Y Precipitación es Muy Alta ENTONCES Arroz`).

---

## 5. Aclaraciones Técnicas del Avance 2 (resumen de hallazgos)

### 5.1 Origen de ANFIS
ANFIS **no se construye sobre la red neuronal MLP seleccionada (ANN-3)**. Se construye sobre el **FIS Puro generado con K-Means por cultivo**: las reglas difusas iniciales y sus campanas Gaussianas provienen de `src/fis_sugeno.py`; ANFIS las envuelve en una red de 5 capas para entrenar centros, anchos y consecuencias con `Adam`.

### 5.2 Funciones de activación usadas
- **MLP Base:** `ReLU` en capas ocultas, `Softmax` en salida (22 cultivos).
- **Variante ganadora (ANN-3 / MLP Optimizada):** `LeakyReLU` en capas ocultas, `BatchNorm1d`, `Softmax` en salida.
- Otras variantes probadas: `GELU`, `ReLU`, `ELU` implícitas según arquitectura.

### 5.3 Hallazgo del Dropout
La MLP Base usa `Dropout(0.2)` (20 % de neuronas apagadas). Durante el Avance 2 se encontró que este valor era **demasiado restrictivo** y limitaba la capacidad de aprendizaje. Al reducirlo a **0.10** (o eliminarlo en ANN-1), el Macro F1 en Test subió de **0.9587 a 0.9863** (ANN-3). Para problemas tabulares pequeños y limpios, menos dropout permite que la red aprenda patrones más ricos.

### 5.4 Ausencia de desfuzzificación en Sugeno
El proyecto usa sistemas **Takagi-Sugeno (Sugeno)**, no Mamdani. Cada regla entrega un puntaje numérico directo por cultivo. Por lo tanto **no hay paso de desfuzzificación** (no hay conjuntos difusos que convertir a un número único): se suman los puntajes de las reglas activas y se elige el cultivo con mayor puntaje. Se habla de **inferencia** o **agregación ponderada**, no de desfuzzificación.

### 5.5 Origen de los rangos $U$
Los universos de discurso (rangos $U$) son fijos y provienen del análisis del dataset de 2,200 parcelas: mínimo y máximo observado por variable, expresados en unidades físicas reales (kg/ha, °C, %, pH, mm). No se normalizan ni escalan para FIS/ANFIS, para mantener la interprétabilidad agronómica.

### 5.6 Parámetros vs Hiperparámetros
- **Parámetros:** valores que el modelo aprende durante el entrenamiento (pesos de la red, centros y anchos de campanas, consecuencias de reglas).
- **Hiperparámetros:** ajustes configurados por el humano antes de entrenar (tasa de aprendizaje, número de reglas, épocas, tamaño de lote, pesos del fitness).