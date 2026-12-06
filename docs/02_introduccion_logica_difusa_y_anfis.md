# 02. Introduccion a la Logica Difusa y ANFIS

Este documento explica desde cero la lógica difusa, los sistemas tipo Sugeno y el sistema neuro-difuso ANFIS, incluyendo sus 5 capas y los sistemas A, B y C del proyecto. No se asume ningún conocimiento previo.

---

## 1. De la lógica rígida a la Logica Difusa

### 1.1 El problema de los cortes bruscos

En la lógica tradicional, una afirmación es o verdadera (1) o falsa (0). No hay términos medios. Eso funciona para preguntas como "¿es mayor de 18 años?", pero falla en agricultura.

Imagina que quieres clasificar el Nitrógeno del suelo como "Bajo" o "Alto". Si pones el corte en 50 kg/ha:

- Una parcela con N = 49.9 se considera "Bajo".
- Una parcela con N = 50.1 se considera "Alto".

La diferencia entre ambas es mínima, pero la lógica rígida las trata como opuestos. En la vida real, el paso de "Bajo" a "Alto" es gradual, no brusco.

### 1.2 Grados de verdad entre 0 y 1

La **logica difusa** (Fuzzy Logic) permite que una afirmación sea verdadera en grado intermedio. En lugar de decir "N es Alto" con un sí o un no, decimos "N pertenece al conjunto Alto en un 70 por ciento".

**Analogia de la vida diaria:** Un regulador de luz (dimmer) en lugar de un interruptor. La luz no está solo encendida o apagada; puede estar al 20 por ciento, al 60 por ciento o al 90 por ciento.

### 1.3 Funciones de membresía

Una **función de membresía** es una curva que le dice, para cada valor numérico de una variable, cuánto pertenece a una etiqueta humana (como "Bajo", "Medio" o "Alto"). El resultado es un número entre 0 (no pertenece nada) y 1 (pertenece totalmente).

En este proyecto se usan **campanas Gaussianas**, con esta fórmula:

μ(x) = exp( - (x - c)² / (2 · σ²) )

Donde:
- x es el valor medido (por ejemplo, N = 80 kg/ha).
- c es el centro de la campana (el valor más representativo de la etiqueta).
- σ (sigma) es el ancho de la campana (qué tan rápido cae la membresía al alejarse del centro).
- μ es el grado de membresía, entre 0 y 1.

**Analogia de la vida diaria:** Clasificar la estatura de las personas. No hay un corte exacto donde alguien deja de ser "mediano" para volverse "alto"; hay una transición suave.

---

## 2. Universos de Discurso, Términos Lingüísticos y Sistemas A, B y C

### 2.1 Universo de Discurso (U)

El **universo de discurso** es el rango físico real de cada variable, en sus unidades originales (kg/ha, °C, %, pH, mm). Se conserva así para que las reglas sigan siendo legibles por un agrónomo.

Los universos fijos del proyecto (definidos en `src/data_loader.py`, diccionario `UNIVERSES`):

| Variable | Rango U (mínimo, máximo) | Unidad |
|----------|--------------------------|--------|
| N | [0.0, 140.0] | kg/ha |
| P | [5.0, 145.0] | kg/ha |
| K | [5.0, 205.0] | kg/ha |
| temperature | [8.0, 45.0] | °C |
| humidity | [14.0, 100.0] | % |
| ph | [3.5, 10.0] | pH |
| rainfall | [20.0, 300.0] | mm |

**Entrada:** Los 7 valores físicos de una parcela.
**Proceso:** Cada valor se compara contra las campanas de su variable dentro de su rango U.
**Salida:** Un grado de membresía para cada término lingüístico.
**Por qué existe:** Mantener unidades reales permite leer reglas como "SI N es Alto (90 kg/ha) Y Humedad es Alta ENTONCES Arroz".

### 2.2 Términos lingüísticos

Son las etiquetas humanas para cada variable. El proyecto define tres sistemas con distinta granularidad:

**Sistema A (3 términos):** Bajo, Medio, Alto.
**Sistema B (5 términos):** Muy Bajo, Bajo, Medio, Alto, Muy Alto.
**Sistema C (7 términos):** NVB, NB, NM, ZE, PM, PB, PVB (del más negativo al más positivo).

### 2.3 ¿Cuántas reglas tiene cada sistema?

Cada regla combina un término de cada una de las 7 variables y asigna un cultivo. Si se hiciera una rejilla completa (todos los términos con todos), el número de reglas explotaría:

- Sistema A: 3⁷ = 2,187 reglas (demasiadas para leer).
- Sistema B: 5⁷ = 78,125 reglas (imposible de interpretar).
- Sistema C: 7⁷ = 823,543 reglas (absurdo).

Para evitar esto, el proyecto **no usa rejilla completa**. En su lugar, genera reglas por cultivo usando agrupamiento (K-Means) sobre los datos de entrenamiento:

- **Sistema A:** 3 prototipos × 22 cultivos = **66 reglas**.
- **Sistema B:** 5 prototipos × 22 cultivos = **110 reglas**.
- **Sistema C:** 7 prototipos × 22 cultivos = **154 reglas**.

Cada regla dice algo como: "SI N es Alto Y P es Medio Y ... ENTONCES Arroz". Como hay 22 cultivos y cada uno tiene sus propios prototipos, el total es el número de términos por el número de cultivos.

**Pregunta de reflexion:** ¿Por qué no hacer una rejilla completa de 78,125 reglas? Porque ninguna persona podría leerlas ni validarlas. El objetivo es un sistema interpretable, no solo preciso.

---

## 3. De donde surgen las reglas: construccion paso a paso

Esta es la base de todo el sistema. Las reglas no se inventan ni se escriben a mano; se extraen automaticamente de los datos historicos de entrenamiento. A continuacion se explica exactamente como se construyen, porque es lo que permite que el sistema no sea una caja negra.

### 3.1 Paso 1: Usar solo los datos de Train

Las reglas se construyen exclusivamente con las 1,320 parcelas del conjunto de **Train** (60 por ciento del total). Nunca se usan los datos de Validation ni de Test para crear las reglas, porque eso seria fuga de datos y el sistema pareceria mejor de lo que realmente es.

### 3.2 Paso 2: Agrupar por cultivo (K-Means por clase)

Para cada uno de los 22 cultivos por separado, se toman las parcelas de Train que pertenecen a ese cultivo y se aplica el algoritmo **K-Means** para encontrar los prototipos representativos. El numero de prototipos por cultivo depende del sistema:

- Sistema A: 3 prototipos por cultivo (Bajo, Medio, Alto).
- Sistema B: 5 prototipos por cultivo (Muy Bajo, Bajo, Medio, Alto, Muy Alto).
- Sistema C: 7 prototipos por cultivo (NVB, NB, NM, ZE, PM, PB, PVB).

Por ejemplo, para el cultivo **Arroz** en el Sistema B, K-Means busca 5 parcelas de arroz que sean representativas de diferentes combinaciones de suelo y clima. Cada una de esas 5 parcelas prototypes se convierte en una regla.

### 3.3 Paso 3: Mapear prototipos a terminos linguisticos

Cada prototipo tiene 7 valores numericos (N, P, K, temperatura, humedad, pH, lluvia). Para cada variable, se busca el termino linguistico cuya campana gaussiana este mas cerca del valor del prototipo. Por ejemplo, si un prototipo de arroz tiene N = 90 kg/ha y la campana "Alto" de N esta centrada en 95, se asigna el termino "Alto" para esa variable.

Esto produce una regla como:

```
SI N es Alto Y P es Medio Y K es Medio Y Temperatura es Alta Y Humedad es Alta Y pH es Medio Y Lluvia es Muy Alta ENTONCES Arroz
```

### 3.4 Paso 4: Total de reglas

Como hay 22 cultivos y cada uno genera K prototipos (donde K es el numero de terminos del sistema), el total de reglas es:

- Sistema A: 22 cultivos × 3 terminos = **66 reglas**.
- Sistema B: 22 cultivos × 5 terminos = **110 reglas**.
- Sistema C: 22 cultivos × 7 terminos = **154 reglas**.

Todas las reglas son legibles en espanol y verificables por un agronomo. No hay reglas vacias ni combinaciones imposibles, porque solo se generan reglas que realmente ocurren en los datos de entrenamiento.

### 3.5 Paso 5: Ajuste con ANFIS (opcional)

En el FIS Puro, los centros y anchos de las campanas se quedan fijos tal como salieron de K-Means. En ANFIS, estos parametros se ajustan automaticamente con el algoritmo Adam durante el entrenamiento para mejorar la precision, pero las reglas siguen siendo las mismas (misma estructura SI ... ENTONCES ...), solo se afinan los numeros.

### 3.6 Paso 6: Poda con Algoritmo Genético (opcional)

El algoritmo genético puede apagar algunas de estas reglas si resulta que no son necesarias para predecir bien. El resultado final es un subconjunto de reglas activas, mas corto y mas facil de leer, sin cambiar la estructura de las reglas que se quedan.

**Pregunta de reflexion:** ¿Por que no escribir las reglas a mano basandonos en conocimiento agronomico existente? Porque los datos historicos contienen patrones complejos que un experto humano podria no notar, y K-Means los descubre automaticamente de forma objetiva.

---

## 4. Por qué se agrupa por cultivo (K-Means) en lugar de combinar todo

### 3.1 La explosión combinatoria

Si intentáramos combinar todos los términos de las 7 variables sin restricción, tendríamos decenas de miles de reglas. La mayoría no tendría sentido agronómico (por ejemplo, una regla que combina "N Muy Bajo" con "Lluvia Muy Alta" para un cultivo que nunca ocurre así).

### 3.2 Agrupamiento por clase

En lugar de eso, el proyecto toma las parcelas de entrenamiento de cada cultivo por separado y busca prototipos representativos con **K-Means** (un algoritmo que encuentra grupos densos en los datos).

Por ejemplo, para el cultivo Arroz con el Sistema B (5 términos), se buscan 5 prototipos de parcela de arroz. Cada prototipo se convierte en una regla: "SI N es tal Y P es tal ... ENTONCES Arroz".

Esto tiene dos ventajas:
1. Solo se generan reglas que realmente ocurren en los datos.
2. El número de reglas es manejable (66, 110 o 154).

**Analogia de la vida diaria:** En lugar de escribir todas las combinaciones posibles de ingredientes para 22 recetas, un chef anota solo las combinaciones que realmente usa en su cocina para cada plato.

---

## 4. Que es un Sistema Difuso Tipo Sugeno

### 4.1 FIS Puro (PureSugenoFIS)

Un **Sistema Difuso Tipo Sugeno** (Sugeno Fuzzy Inference System, FIS) es un conjunto de reglas "SI ... ENTONCES ..." donde la parte "ENTONCES" es un valor numérico directo, no una etiqueta difusa.

En este proyecto, la clase `PureSugenoFIS` (en `src/fis_sugeno.py`) implementa un sistema de **orden cero**: cada regla tiene una consecuencia fija (el cultivo al que pertenece) sin ajustar parámetros con datos.

**Cómo funciona (resumen):**
1. **Fuzzificación:** Convierte cada valor de entrada en grados de membresía para los términos de su variable.
2. **Evaluación de reglas:** Para cada regla, multiplica los grados de membresía de sus 7 condiciones (fuerza de disparo).
3. **Normalización y agregación:** Reparte proporcionalmente la fuerza entre todas las reglas activas y suma los puntajes por cultivo.
4. **Veredicto:** Elige el cultivo con mayor puntaje acumulado.

**Entrada:** 7 valores físicos de una parcela.
**Proceso:** Aplica las reglas difusas sin aprender (los centros y anchos de las campanas son fijos desde el inicio).
**Salida:** Un puntaje por cada uno de los 22 cultivos; se elige el de mayor puntaje.
**Por qué existe:** Es la línea de base de lógica difusa pura. Muestra qué tan bien funciona un sistema difuso sin ningún entrenamiento neuronal.

#### Nota importante: no hay desfuzzificación
Como este es un sistema **Sugeno** (no Mamdani), cada regla ya entrega un puntaje numérico directo por cultivo. **No hay paso de desfuzzificación** (no hay que convertir un conjunto difuso borroso en un número único). Se habla de **inferencia** o **agregación ponderada**, no de desfuzzificación.

### 4.2 Resultado del FIS Puro en Test

| Sistema | Términos | Reglas | Accuracy Test | Macro F1 Test | Parámetros |
|---------|----------|--------|--------------|--------------|------------|
| A | 3 | 66 | 0.6705 | 0.6372 | 0 |
| B | 5 | 110 | 0.9227 | 0.9214 | 0 |
| C | 7 | 154 | 0.9455 | 0.9442 | 0 |

El FIS Puro no tiene parámetros entrenables (0), porque sus funciones de membresía y reglas se fijan al inicio y nunca cambian.

**Pregunta de reflexion:** El Sistema C (7 términos) es más preciso que el Sistema A (3 términos), pero tiene más del doble de reglas. ¿Vale la pena la complejidad extra por una mejora de 0.6372 a 0.9442 en F1?

---

## 5. Que es ANFIS y cómo funcionan sus 5 capas

### 5.1 La idea de ANFIS

**ANFIS** (Adaptive Neuro-Fuzzy Inference System) es el matrimonio entre una red neuronal y un sistema difuso. Conserva las reglas difusas legibles (SI ... ENTONCES ...), pero usa aprendizaje automático para ajustar las campanas (centros y anchos) y los puntajes de cada regla con datos reales.

En este proyecto, la clase `ANFISNetwork` (en `src/anfis_pytorch.py`) implementa un ANFIS vectorizado en PyTorch que funciona en CPU, usa las unidades físicas originales y evita errores de redondeo trabajando en espacio logarítmico.

### 5.2 Las 5 capas de ANFIS

A continuación se explica el flujo interno de una predicción, capa por capa, como una línea de ensamblaje:

#### Capa 1: Fuzzificación (traducción a campanas)

**Entrada:** Los 7 valores físicos de una parcela (vector de tamaño 7).
**Proceso:** Para cada variable y cada término, calcula el grado de membresía μ(x) usando la campana gaussiana con centro c y ancho σ. El resultado es una matriz de 7 variables × K términos.
**Salida:** Grados de membresía para cada variable-término.
**Por qué existe:** Traduce números crudos en conceptos lingüísticos ("N es Alto").

#### Capa 2: Reglas (fuerza de disparo en espacio logarítmico)

**Entrada:** Los grados de membresía de la Capa 1.
**Proceso:** Para cada regla, multiplica los 7 grados de membresía de sus condiciones. Para evitar que el resultado sea tan pequeño que la computadora lo redondee a cero (underflow), se trabaja con logaritmos: se suman los log-membresías en lugar de multiplicar los membresías.
**Salida:** Fuerza de disparo log(w_r) para cada regla.
**Por qué existe:** Con 7 variables multiplicadas, el resultado puede ser un número extremadamente pequeño. El espacio logarítmico lo evita.

#### Capa 3: Máscara de poda y normalización

**Entrada:** Fuerzas de disparo de la Capa 2 y la máscara de reglas activas m_r ∈ {0, 1}.
**Proceso:**
- Si una regla está podada (m_r = 0), su fuerza se anula.
- Las fuerzas restantes se normalizan: w̄_r = (m_r · w_r) / (Σ m_k · w_k + ε), de modo que sumen 1.
**Salida:** Fuerzas normalizadas w̄_r para las reglas activas.
**Por qué existe:** Permite apagar reglas innecesarias (poda) y convertir fuerzas en proporciones que suman 100 por ciento.

#### Capa 4: Consecuentes (respuesta lineal por cultivo)

**Entrada:** Fuerzas normalizadas de la Capa 3 y los pesos consecuentes de cada regla.
**Proceso:** Cada regla activa produce un puntaje por cada uno de los 22 cultivos. En el proyecto se usa orden 1 (respuesta lineal que combina las 7 variables normalizadas más un término independiente).
**Salida:** Puntaje por regla y cultivo.
**Por qué existe:** Traduce la activación de las reglas en una preferencia numérica por cada cultivo.

#### Capa 5: Suma y veredicto final

**Entrada:** Fuerzas normalizadas (Capa 3) y puntajes consecuentes (Capa 4).
**Proceso:** Suma ponderada: z_c = Σ_r w̄_r · f_{r,c}(x) para cada cultivo c. El resultado son los logits finales (uno por cultivo).
**Salida:** Los 22 logits; se elige el cultivo con mayor logit.
**Por qué existe:** Combina las opiniones de todas las reglas activas en una decisión final única.

---

## 6. Diferencia entre FIS Puro y ANFIS

| Característica | FIS Puro | ANFIS |
|----------------|----------|-------|
| Aprende de los datos | No | Sí (con Adam) |
| Ajusta campanas (c, σ) | No | Sí |
| Ajusta consecuencias | No | Sí |
| Reglas legibles | Sí | Sí |
| Parámetros entrenables | 0 | Miles |
| Precisión Test (Sistema B) | 0.9227 | 0.9841 |

ANFIS es más preciso porque adapta sus campanas y consecuencias a los datos reales, manteniendo las reglas difusas interpretables.

---

## 7. Resultado de ANFIS sin GA en Test

| Sistema | Reglas | Accuracy Test | Macro F1 Test | Parámetros | Inferencia (ms/muestra) |
|---------|--------|--------------|--------------|------------|-------------------------|
| ANFIS sin GA (A) | 66 | 0.9045 | 0.9018 | 11,658 | 0.001052 |
| ANFIS sin GA (B) | 110 | 0.9841 | 0.9840 | 19,430 | 0.001076 |
| ANFIS sin GA (C) | 154 | 0.9682 | 0.9682 | 27,202 | 0.002062 |

El Sistema B de ANFIS sin GA es el más preciso de los tres (F1 0.9840), pero usa todas las 110 reglas activas. El siguiente documento explica cómo el algoritmo genético reduce esas reglas sin perder mucha precisión.

---

Este documento cubre lógica difusa y ANFIS. El siguiente documento (`03_introduccion_algoritmos_geneticos.md`) explica la optimización evolutiva con PyGAD. La justificación de por qué el motor difuso se implementa en PyTorch/NumPy y no con `scikit-fuzzy` está en `docs/12_decision_skfuzzy_vs_pytorch.md`.
