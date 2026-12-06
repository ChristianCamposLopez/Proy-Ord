# 05. Glosario de Parámetros y Variables del Sistema

Este documento explica la diferencia entre parámetros e hiperparámetros, cómo se cuentan los parámetros entrenables en MLP y ANFIS, y detalla las 7 variables físicas, las constantes del experimento y los genes del cromosoma de PyGAD.

No se asume conocimiento previo.

---

## 1. Diferencia entre parámetros e hiperparámetros

| Concepto | Qué es (cotidiano) | ¿Quién lo define? | Cuándo se define | Ejemplo en este proyecto |
|----------|-------------------|-------------------|------------------|------------------------|
| Hiperparámetro | Ajuste que el humano configura antes de entrenar | El investigador | Antes de comenzar | Tasa de aprendizaje, número de reglas, épocas |
| Parámetro | Valor que el modelo aprende solo durante el entrenamiento | El modelo automático | Durante el entrenamiento | Pesos de la red neuronal, centros de las campanas |

**Analogía de la vida diaria:** En una escuela, el hiperparámetro es el plan de estudios (qué materias, cuántas horas, qué libros). Los parámetros son lo que cada alumno aprende efectivamente de esas materias. El alumno no elige el plan de estudios; lo recibe y aprende dentro de él.

---

## 2. Cómo se cuentan los parámetros entrenables

### 2.1 MLP (Red Neuronal Independiente)

La arquitectura del MLP es:

```
Entrada (7) → Dense(64) → Dropout(0.2) → Dense(32) → Dense(22) → Salida
```

Cada capa `Dense` tiene pesos y bias. El conteo es:

| Capa | Pesos | Bias | Subtotal |
|------|-------|------|----------|
| Entrada → 64 neuronas | 7 × 64 = 448 | 64 | 512 |
| 64 → 32 neuronas | 64 × 32 = 2,048 | 32 | 2,080 |
| 32 → 22 neuronas | 32 × 22 = 704 | 22 | 726 |
| **Total** | | | **3,318** |

El valor real reportado en `results/avance2_mlp_metrics.json` es **3,318 parámetros entrenables**.

**Forma del kernel denso y memoria.** En una capa `Linear`, la matriz de pesos (kernel denso) tiene forma `entrada × salida`. Para la MLP Base: `7×64`, `64×32` y `32×22`. No existe un kernel espacial como en una CNN. La memoria aproximada se calcula como `(parámetros + buffers) × 4 bytes / 1024`, porque cada valor `float32` ocupa 4 bytes; para la MLP Base son ≈ 13 KB.

### 2.2 ANFIS (Red Neuro-Difusa)

En ANFIS los parámetros entrenables son de dos tipos:

1. **Parámetros premisa (campanas difusas):** centros (c) y desviaciones (σ) para cada variable y cada término.
   - Conteo total: 7 variables × K términos × 2 (c y σ) = 14K
   - Sistema A (3 términos): 7 × 3 × 2 = 42
   - Sistema B (5 términos): 7 × 5 × 2 = 70
   - Sistema C (7 términos): 7 × 7 × 2 = 98

2. **Parámetros consecuentes (pesos de las reglas):** para cada regla activa y cada cultivo.
   - Orden 1 (usado en el proyecto): cada regla tiene (7 variables + 1 bias) × 22 cultivos = 176 pesos por regla.
   - Sistema A (66 reglas): 66 × 176 = 11,616 + 42 = 11,658
   - Sistema B (110 reglas): 110 × 176 = 19,360 + 70 = 19,430
   - Sistema C (154 reglas): 154 × 176 = 27,104 + 98 = 27,202

Estos valores coinciden exactamente con los reportados en `results/anfis_no_ga_metrics.json`:

| Sistema | Reglas activas | Parámetros entrenables |
|---------|---------------|------------------------|
| ANFIS sin GA (A) | 66 | 11,658 |
| ANFIS sin GA (B) | 110 | 19,430 |
| ANFIS sin GA (C) | 154 | 27,202 |

Cuando el algoritmo genético poda reglas (apaga algunas), los parámetros consecuentes de esas reglas dejan de contar. En la corrida de la libreta del Avance 2, ANFIS + PyGAD en Sistema B con 43 reglas activas reportó 7,638 parámetros (frente a 19,430 sin podar). La corrida de humo `--quick` de `src/` reportó 45 reglas y 7,990 parámetros; no es el resultado que se presenta.

**Matiz importante:** esos 7,638 se descomponen en **70 parámetros de premisas** (7 variables × 5 términos × 2) más **7,568 consecuentes** (43 reglas × 22 clases × 8 coeficientes). Durante el GA las premisas están congeladas (`freeze_premises=True`), así que Adam solo ajusta los 7,568 consecuentes. El proyecto mantiene 7,638 como conteo estructural para comparar con ANFIS sin GA, que usa la misma fórmula.

**Pregunta de reflexión:** ¿Por qué ANFIS tiene tantos más parámetros que el MLP (19,430 vs 3,318 en Sistema B)? Porque ANFIS guarda un conjunto de pesos por cada regla activa, y hay 110 reglas. A pesar de tener más parámetros, ANFIS sigue siendo interpretable porque sus reglas se pueden leer en lenguaje humano.

---

## 3. Las 7 variables físicas del suelo y clima

### 3.1 ¿Se seleccionan solo las variables más importantes del Avance 1?

**No. Se usan las 7 variables directamente.**

El análisis exploratorio del Avance 1 (notebook `01_entrega1_EDA_modelos_base.ipynb`) calculó la importancia por permutación para modelos base como Random Forest, SVM y Regresión Logística. Ese análisis mostró que variables como `humidity`, `N` y `rainfall` tienden a tener mayor importancia en esos modelos convencionales, mientras que `ph` y `temperature` tienen menor importancia.

Sin embargo, en este proyecto **no se descarta ninguna variable**. Se usan las 7 variables de entrada directamente en todos los modelos (FIS, ANFIS y MLP), por las siguientes razones:

1. **Restricción de interpretabilidad (requerimientos.md):** Las variables deben conservar su significado semántico. Eliminar variables basándose en importancia estadística opaca dificultaría que un agrónomo verifique las reglas difusas.

2. **Enfoque del sistema híbrido:** El valor del proyecto está en que todas las 7 variables participen en las reglas lingüísticas, permitiendo leer decisiones como "SI Humedad es Alta Y Lluvia es Muy Alta ENTONCES Arroz".

3. **Consistencia entre modelos:** Usar las mismas 7 variables en todos los modelos permite una comparación justa y directa de métricas.

**Resultado de permutación del Avance 1 (referencia, no se usa para filtrar):**

| Variable | Random Forest | SVM (RBF) | Regresión Logística |
|----------|--------------|-----------|---------------------|
| humidity | 0.3115 | 0.4333 | 0.3877 |
| N | 0.1966 | 0.3485 | 0.3570 |
| rainfall | 0.1670 | 0.3717 | 0.3304 |
| K | 0.1579 | 0.2498 | 0.2654 |
| P | 0.1244 | 0.2411 | 0.3277 |
| temperature | 0.0095 | 0.0590 | 0.1266 |
| ph | 0.0071 | 0.0181 | 0.0336 |

Aunque `ph` y `temperature` muestran menor importancia en modelos base, se mantienen en el sistema porque aportan información agronómica relevante y son necesarias para reglas completas e interpretables.

### 3.2 Tabla de las 7 variables

| Variable | Unidad física | Rango U (mínimo, máximo) | Función agronómica |
|----------|--------------|--------------------------|-------------------|
| N (Nitrógeno) | kg/ha | [0.0, 140.0] | Nutriente esencial para el crecimiento foliar y la formación de proteínas en las plantas |
| P (Fósforo) | kg/ha | [5.0, 145.0] | Participa en la transferencia de energía, el desarrollo radicular y la floración |
| K (Potasio) | kg/ha | [5.0, 205.0] | Regula el agua en la planta, fortalece tallos y mejora resistencia a enfermedades |
| temperature | °C | [8.0, 45.0] | Afecta la velocidad del metabolismo vegetal y la germinación de semillas |
| humidity | % | [14.0, 100.0] | Influye en la transpiración, el desarrollo foliar y la aparición de enfermedades fúngicas |
| ph | pH (sin unidad) | [3.5, 10.0] | Determina la disponibilidad de nutrientes en el suelo y la actividad microbiana |
| rainfall | mm | [20.0, 300.0] | Cantidad de agua disponible para el cultivo, clave para decidir riego o especies tolerantes a sequía |

**Pregunta de reflexión:** ¿Por qué se conservan las unidades físicas reales en FIS y ANFIS en lugar de escalarlas a [0,1]? Porque si escalas, una regla como "SI N es Alto (90 kg/ha)" se vuelve "SI N es Alto (0.64)", lo que un agricultor no puede interpretar en su campo.

---

## 4. Constantes fijas del experimento

| Constante | Valor | Descripción |
|-----------|-------|-------------|
| SEED | 42 | Semilla aleatoria fija para reproducibilidad de particiones y entrenamiento |
| Partición Train | 60% (1,320 muestras) | Datos para entrenar el modelo |
| Partición Validation | 20% (440 muestras) | Datos para ajustar hiperparametros y calcular fitness en PyGAD |
| Partición Test | 20% (440 muestras) | Datos ocultos, solo se usa una vez al final para reportar resultado final |
| Número de cultivos (clases) | 22 | Opciones de cultivo a predecir |
| Muestras por cultivo | 100 | Las clases están balanceadas |
| Total de registros | 2,200 | 22 cultivos × 100 muestras |
| Número de variables de entrada | 7 | N, P, K, temperature, humidity, ph, rainfall |
| Número de términos Sistema A | 3 | Bajo, Medio, Alto |
| Número de términos Sistema B | 5 | Muy Bajo, Bajo, Medio, Alto, Muy Alto |
| Número de términos Sistema C | 7 | NVB, NB, NM, ZE, PM, PB, PVB |
| Reglas iniciales Sistema A | 66 | 3 términos × 22 cultivos |
| Reglas iniciales Sistema B | 110 | 5 términos × 22 cultivos |
| Reglas iniciales Sistema C | 154 | 7 términos × 22 cultivos |
| Hojas del Árbol de Decisión referencia | 34 | Cota de complejidad para comparación |

---

## 5. Genes del Cromosoma de PyGAD

El cromosoma tiene 3 bloques y su estructura exacta está en `src/ga_optimizer.py`, clase `ChromosomeCodec`.

### Bloque 1: Hiperparámetros de entrenamiento (3 genes)

| Posición | Gen | Qué es | Rango o valores |
|----------|-----|--------|-----------------|
| Gen 0 | log10(lr) | Logaritmo base 10 de la tasa de aprendizaje | [-4.0, -2.0] → lr entre 1e-4 y 1e-2 |
| Gen 1 | batch_idx | Índice del tamaño de lote | {0, 1, 2, 3} → {16, 32, 64, 128} |
| Gen 2 | log10(weight_decay) | Logaritmo base 10 de la regularización L2 | [-6.0, -2.0] → entre 1e-6 y 1e-2 |

### Bloque 2: Geometría de las funciones de membresía

Para cada una de las 7 variables y cada término del sistema (K términos):

| Gen | Qué es | Rango |
|-----|--------|-------|
| Centro c_ij | Ubicación del pico de la campana para variable i, término j | [U_min_i, U_max_i] |
| Desviación σ_ij | Ancho de la campana para variable i, término j | [0.02 × ancho_U_i, 0.50 × ancho_U_i] |

Total de genes en este bloque: 7 variables × K términos × 2 (centro y sigma).

### Bloque 3: Máscara de poda de reglas (vector binario)

| Gen | Qué es | Valores |
|-----|--------|---------|
| m_r | Interruptor de la regla r | 0 = regla apagada, 1 = regla activa |

Total de genes en este bloque: N_reglas (66, 110 o 154 según el sistema).

### Tamaño total del cromosoma

| Sistema | Términos | Reglas | Genes bloque 1 | Genes bloque 2 | Genes bloque 3 | Total |
|---------|----------|--------|----------------|----------------|----------------|-------|
| A | 3 | 66 | 3 | 7 × 3 × 2 = 42 | 66 | 111 |
| B | 5 | 110 | 3 | 7 × 5 × 2 = 70 | 110 | 183 |
| C | 7 | 154 | 3 | 7 × 7 × 2 = 98 | 154 | 255 |

**Pregunta de reflexión:** ¿Por qué el bloque 3 tiene tantos genes como reglas? Porque cada regla tiene su propio interruptor independiente. Esto permite apagar reglas específicas sin cambiar el tamaño del cromosoma.

---

## 6. ¿Por qué no se cuentan los parámetros del FIS Puro?

El FIS Puro (`PureSugenoFIS`) tiene **0 parámetros entrenables**. Sus centros, anchos y consecuencias se fijan al inicio mediante K-Means y nunca cambian durante el entrenamiento. Es un sistema basado en reglas fijas, no en aprendizaje automático.

El siguiente documento (`06_glosario_funciones.md`) detalla cada clase y función de los 6 archivos en `src/`.
