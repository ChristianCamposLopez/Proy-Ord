# Arquitectura Matemática y Decisiones de Diseño

Este documento detalla los fundamentos matemáticos, de estabilidad numérica y de diseño evolutivo implementados en el sistema híbrido neuro-difuso genético para recomendación de cultivos.

---

## 1. Partición, Universos de Discurso y Clustering Inicial (`src/data_loader.py`, `src/fis_sugeno.py`)

- **Aislamiento de datos:** Partición estratificada `60/20/20` (`random_state=42`): `Train` (1,320), `Validation` (440) y `Test` (440) sobre 22 cultivos balanceados.
  - `MinMaxScaler` se ajusta exclusivamente sobre `Train` y se utiliza únicamente para el `MLP` independiente.
  - `FIS` y `ANFIS` operan directamente sobre las 7 variables en sus **unidades físicas originales** dentro de los universos fijos $U_i = [U_{i,\min}, U_{i,\max}]$:
    `N` $[0, 140]$, `P` $[5, 145]$, `K` $[5, 205]$, `temperature` $[8.0, 45.0]$, `humidity` $[14.0, 100.0]$, `ph` $[3.5, 10.0]$, `rainfall` $[20.0, 300.0]$.
- **Cero explosión combinatoria (clustering por clase):**
  - En lugar de rejillas completas ($3^7, 5^7, 7^7$), se ejecuta `KMeans(n_clusters=K)` por cada una de las 22 clases exclusivamente sobre `Train`, produciendo `66` reglas iniciales en **Sistema A** ($K=3$), `110` en **Sistema B** ($K=5$) y `154` en **Sistema C** ($K=7$).
  - **Normalización temporal de distancia:** Como `rainfall` ($\Delta = 280$) y `K` ($\Delta = 200$) poseen varianzas órdenes de magnitud superiores a `ph` ($\Delta = 6.5$), las muestras se normalizan temporalmente por el ancho $(U_{\max} - U_{\min})$ durante el cálculo euclidiano de `KMeans` y los centroides resultantes se proyectan de vuelta a unidades físicas originales antes de asignar el término lingüístico más cercano.
- **Funciones de Membresía (MFs) iniciales:** Gaussianas uniformemente espaciadas en $U_i$ con desviación inicial proporcional al ancho del universo:
  $$\sigma_{ij}^{(0)} = \frac{U_{i,\max} - U_{i,\min}}{2K}$$

---

## 2. Estabilidad Numérica en 7D y Arquitectura ANFIS (`src/fis_sugeno.py`, `src/anfis_pytorch.py`)

1. **Cálculo de fuerzas de disparo en espacio logarítmico:**
   - El producto directo de 7 Gaussianas $w_r(x) = \prod_{i=1}^7 \mu_{i, t_{r,i}}(x_i)$ tiende a sufrir *underflow* en aritmética de punto flotante cuando un punto cae en las colas de varias variables.
   - Tanto `PureSugenoFIS` como `ANFISNetwork` evalúan log-membresías:
     $$\log \mu_{ij}(x_i) = -\frac{(x_i - c_{ij})^2}{2\sigma_{ij}^2}, \qquad \log w_r(x) = \sum_{i=1}^7 \log \mu_{i, t_{r,i}}(x_i)$$
   - Tras filtrar las reglas podadas ($m_r = 0$) mediante indexado directo de reglas activas (`active_idx`), la normalización $\bar{w}_r(x)$ se realiza con `softmax` ($\exp(\log w_r - \operatorname{logsumexp}_k \log w_k)$), garantizando estabilidad numérica exacta y gradientes bien condicionados.

2. **Normalización interna de premisas y consecuentes Sugeno orden 1:**
   - Aunque la interfaz externa de `ANFISNetwork` recibe entradas en unidades físicas originales y expone $(c_{ij}, \sigma_{ij})$ en unidades físicas, los parámetros entrenables de premisa se representan internamente en $[0, 1]$ (`centers_norm`, `sigmas_norm`) respecto a $[U_{\min}, U_{\max}]$.
   - De forma análoga, los consecuentes lineales Takagi-Sugeno de orden 1 por cada clase $c \in \{0,\dots,21\}$ evalúan:
     $$f_{r,c}(x) = b_{r,c} + \sum_{i=1}^7 a_{r,c,i} \cdot \tilde{x}_i, \qquad \tilde{x}_i = \frac{x_i - U_{i,\min}}{U_{i,\max} - U_{i,\min}}$$
   - Esto equilibra las magnitudes de los gradientes de `Adam` entre variables de distinta escala (`ph` vs. `rainfall`) sin alterar la semántica agronómica de las reglas ni de las MFs.
   - Los sesgos $b_{r, c_r}$ se inicializan en `+1.0` sobre la clase prototipo $c_r$ de cada regla para partir desde la solución del FIS puro.

---

## 3. Hallazgo Empírico de Sobreajuste: Sistema B vs. Sistema C

Al evaluar `ANFIS sin GA` (30 épocas, `Adam`, `batch_size=32`, `lr=0.01`, `weight_decay=1e-4`) con todas las reglas activas se observó una caída de desempeño al pasar de 5 a 7 términos lingüísticos:

| Configuración | Reglas | Parámetros ($TP$) | Val Macro F1 | Test Accuracy | Test Macro F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FIS Puro (B)** | 110 | 0 | 0.9170 | 0.9227 | 0.9214 |
| **FIS Puro (C)** | 154 | 0 | 0.9540 | 0.9455 | 0.9442 |
| **ANFIS sin GA (B)** | 110 | 19,430 | **0.9583** | **0.9841** | **0.9840** |
| **ANFIS sin GA (C)** | 154 | 27,202 | 0.9364 | 0.9682 | 0.9682 |

- **Interpretación:** En el FIS puro (sin pesos lineales aprendidos), una mayor granularidad (C) describe mejor las fronteras de clase (`0.9442` vs. `0.9214`). Sin embargo, al habilitar los consecuentes lineales Sugeno orden 1 con únicamente `1,320` muestras de entrenamiento (`60` muestras por cultivo), el Sistema C incrementa en `+7,772` el número de parámetros entrenables (`27,202` vs. `19,430`) con particiones más estrechas, provocando sobreajuste en `Train` y menor generalización tanto en `Validation` (`-0.0219`) como en `Test` (`-0.0158`).
- **Implicación:** Este resultado justifica directamente la incorporación de `PyGAD` para podar reglas redundantes y regularizar el sistema.

---

## 4. Optimización Evolutiva y Reparación Monotónica (`src/ga_optimizer.py`)

- **Cromosoma de 3 bloques:**
  1. *Hiperparámetros (3 genes):* $\log_{10}(\text{lr}) \in [-4, -2]$, índice de `batch_size` $\in \{0, 1, 2, 3\}$ ($\{16, 32, 64, 128\}$) y $\log_{10}(\text{weight\_decay}) \in [-6, -2]$.
  2. *Geometría difusa ($2 \cdot 7 \cdot K$ genes):* centros $c_{ij} \in [U_{i,\min}, U_{i,\max}]$ y desviaciones $\sigma_{ij} \in [0.02 W_i, 0.50 W_i]$.
  3. *Poda de reglas ($R$ genes):* máscara binaria $m_r \in \{0, 1\}$.
- **Reparación estructural y penalización:**
  - `repair_monotonic_centers` ordena los centros por variable y garantiza una separación mínima estricta $c_{i,j} \ge c_{i,j-1} + 0.02 W_i$ dentro de $[U_{i,\min}, U_{i,\max}]$; `on_generation` persiste la reparación sobre la población para que el cruce uniforme y la mutación adaptativa preserven particiones lingüísticas válidas.
  - Si un cromosoma crudo tiene $\sum m_r = 0$, valores `NaN`/`Inf` o viola monotonicidad post-reparación, se aplica penalización $-100.0 \cdot P_{\text{invalid}}$ (y se activa al menos 1 regla).
- **Evaluación en `Validation` y reentrenamiento final:**
  - Durante la evolución, cada individuo entrena los consecuentes durante `6` épocas rápidas (`~0.27–0.30 s` en CPU con reglas completas, menor conforme se poda) y se evalúa estrictamente en `Validation`:
    $$\text{fitness} = w_1 \cdot F1_{\text{val}} + w_2 \cdot \left(1 - \frac{R_{\text{activas}}}{R_{\text{totales}}}\right) + w_3 \cdot \left(1 - \frac{TP_{\text{activos}}}{TP_{\text{totales}}}\right) - 100.0 \cdot P_{\text{invalid}}$$
  - Al terminar, el mejor cromosoma se reentrena desde cero durante `30` épocas en `Train` antes de evaluarse una única vez en `Test`.
