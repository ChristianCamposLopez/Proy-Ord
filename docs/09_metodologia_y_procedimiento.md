# 09. Metodología y Procedimiento

Este documento explica paso a paso cómo se diseñó y construyó el proyecto con enfoque de ingeniería modular. No se asume conocimiento previo.

---

## 1. Hipótesis científica (H1)

**H1:** Reducir al menos el 40% de reglas activas del sistema ANFIS perdiendo menos del 2% en Macro F1-Score, gracias a la poda evolutiva con PyGAD.

En palabras cotidianas: Queremos que el sistema use menos reglas (para que sea más simple y fácil de leer) sin que pierda casi precisión. Si el sistema original usa 110 reglas y acierta el 98.4%, queremos que después de podar use como máximo 66 reglas (40% menos) y aún acierte al menos el 96.4% (menos del 2% de pérdida).

**Resultado preliminar (modo rápido, Sistema B):**
- Reglas iniciales: 110
- Reglas activas después de GA: 45
- Reducción: 59.09% (supera el objetivo del 40%)
- Macro F1 Test: 0.9615 (frente a 0.9840 sin GA, una pérdida de 2.25 puntos porcentuales, ligeramente por encima del umbral del 2% en este modo rápido)

Este resultado es preliminar. Las 5 corridas completas con semillas {10, 20, 30, 40, 50} darán el valor definitivo con μ ± σ.

**Pregunta de reflexión:** ¿Vale la pena perder un poco de precisión para tener un sistema mucho más simple y legible? Para un agricultor que necesita entender por qué se recomienda un cultivo, la respuesta suele ser sí.

---

## 2. Por qué se separó el código en módulos independientes

En lugar de escribir un único archivo gigante con todo el código, el proyecto se dividió en 6 módulos en `src/`, cada uno con una responsabilidad clara:

| Módulo | Responsabilidad | Por qué existe separado |
|--------|----------------|------------------------|
| `data_loader.py` | Carga y partición de datos, universos U, escalado | Es el punto único de entrada a los datos. Todos los demás módulos dependen de él. |
| `mlp_standalone.py` | Red neuronal MLP + SHAP | Línea de base de red neuronal pura. Independiente de la lógica difusa. |
| `fis_sugeno.py` | Sistemas difusos puros A, B, C | Línea de base de lógica difusa sin entrenamiento. |
| `anfis_pytorch.py` | Red neuro-difusa ANFIS | El cerebro híbrido. Depende de `fis_sugeno.py` para inicializar reglas. |
| `ga_optimizer.py` | Optimizador evolutivo PyGAD | Depende de `anfis_pytorch.py` y `explainability.py`. Orquesta la evolución. |
| `explainability.py` | Gráficas, reglas legibles, Frente de Pareto | Genera todos los artefactos de salida y explicabilidad. |

**Ventajas de este diseño:**
1. Cada módulo puede probarse por separado (`python -m src.data_loader`, `python -m src.mlp_standalone`, etc.).
2. Si se quiere cambiar el optimizador genético por otro, solo se toca `ga_optimizer.py`.
3. Si se quiere agregar una nueva granularidad de sistema (por ejemplo, 9 términos), solo se toca `SYSTEM_CONFIGS` en `fis_sugeno.py`.
4. El código es más fácil de leer, mantener y documentar.

**Analogía de la vida diaria:** Es como construir una casa con habitaciones separadas (cocina, baño, dormitorio) en lugar de un espacio abierto sin paredes. Cada habitación tiene un propósito y puedes renovar una sin afectar a las demás.

---

## 3. Decisiones técnicas clave resueltas durante el desarrollo

### 3.1 Conservar unidades físicas reales en ANFIS

**Decisión:** FIS y ANFIS usan las 7 variables en sus unidades físicas originales (kg/ha, °C, %, pH, mm) dentro de los universos U fijos. Solo MLP y modelos clásicos usan `MinMaxScaler` a [0, 1].

**Por qué:** Si se escalan las variables, una regla como "SI N es Alto (90 kg/ha)" se vuelve "SI N es Alto (0.64)", lo que un agricultor no puede interpretar en su campo. La interpretabilidad agronómica es un requisito del proyecto.

**Impacto:** ANFIS funciona con números más grandes y en rangos diferentes por variable, lo que requiere un escalado interno para que los gradientes de Adam sean estables. En `ANFISNetwork`, los centros y sigmas se almacenan normalizados a [0, 1] internamente pero se convierten a unidades físicas para el cálculo de membresía.

### 3.2 Evitar underflow numérico con espacio logarítmico

**Decisión:** En la Capa 2 de ANFIS, las fuerzas de disparo se calculan sumando log-membresías en lugar de multiplicar membresías, y se normaliza con `softmax` sobre los logits.

**Por qué:** Multiplicar 7 probabilidades pequeñas (por ejemplo, 0.3 × 0.4 × 0.5 × 0.2 × 0.6 × 0.3 × 0.7) da un número extremadamente pequeño que la computadora puede redondear a cero (underflow). Trabajar en espacio logarítmico convierte el producto en una suma, que es numéricamente estable.

**Analogía de la vida diaria:** Es como intentar pesar una gota de agua en una báscula de baño: el resultado es cero porque es demasiado pequeño. Pero si usas una báscula de joyería, puedes medirla con precisión.

### 3.3 Entrenar con 6 épocas rápidas en evolución y 30 épocas al final

**Decisión:** Durante la evolución genética, cada individuo se entrena solo 6 épocas rápidas en Train para calcular su fitness en Validation. Al finalizar, el mejor cromosoma se reentrena desde cero durante 30 épocas completas antes de evaluar en Test.

**Por qué:** Evaluar a 30 individuos por 50 generaciones con 30 épocas cada uno sería extremadamente lento. Las 6 épocas son suficientes para comparar qué individuos son mejores. Las 30 épocas finales aseguran que el modelo ganador alcance su mejor precisión real antes del examen final.

**Analogía de la vida diaria:** Es como hacer pruebas rápidas de muchos prototipos de coche (6 vueltas al circuito) para elegir el mejor, y luego darle al coche ganador una puesta a punto completa (30 vueltas) antes de la carrera oficial.

### 3.4 Automatizar corridas multi-semilla con uv

**Decisión:** Todas las experimentos se ejecutan con `uv run python -m src.<modulo>` y el optimizador genético soporta 5 semillas independientes {10, 20, 30, 40, 50} para reportar μ ± σ.

**Por qué:** Un resultado de una sola corrida puede ser por azar. Ejecutar 5 veces con semillas diferentes y reportar el promedio y la desviación estándar da confianza en que el resultado es estable y no un accidente.

---

## 4. Estructura del desarrollo por bloques

| Bloque | Objetivo | Archivos principales | Estado |
|--------|----------|---------------------|--------|
| Fase 1 | EDA, universos U, modelos base | `01_entrega1_EDA_modelos_base.ipynb` | Completado |
| Bloque 1 | Carga de datos + MLP + SHAP | `data_loader.py`, `mlp_standalone.py` | Completado |
| Bloque 2 | FIS Puro + ANFIS sin GA | `fis_sugeno.py`, `anfis_pytorch.py` | Completado |
| Bloque 3 | PyGAD + reentrenamiento + evaluación Test | `ga_optimizer.py`, `explainability.py` | Completado (modo rápido) |
| Bloque 4 | 5 semillas, barrido Pareto, .ipynb final | Corridas completas pendientes | Pendiente (meta final) |

---

## 5. Flujo de trabajo recomendado para reproducir el proyecto

1. Sincronizar entorno: `uv sync`
2. Verificar datos: `uv run python -m src.data_loader`
3. Ejecutar MLP: `uv run python -m src.mlp_standalone`
4. Ejecutar FIS Puro: `uv run python -m src.fis_sugeno`
5. Ejecutar ANFIS sin GA: `uv run python -m src.anfis_pytorch`
6. Ejecutar GA (modo rápido): `uv run python -m src.ga_optimizer --quick`
7. Ejecutar GA (completo): `uv run python -m src.ga_optimizer --systems A B C --seeds 10 20 30 40 50 --pop 30 --gen 50`
8. Generar gráficas XAI y Pareto: `uv run python -m src.explainability`

---

## 6. Requisitos de repeticion

- **SEED fijo:** 42 para todas las particiones y entrenamientos.
- **Partición fija:** 60/20/20 estratificada, archivos `train.csv`, `val.csv`, `test.csv` en `data/`.
- **Test aislado:** Nunca se usa durante entrenamiento, selección o evolución.
- **5 semillas GA:** {10, 20, 30, 40, 50} para el resultado final con μ ± σ.
- **Pesos Pareto:** Barrido de `w1,w2,w3` para construir el frente de Pareto.

---

El siguiente documento (`10_analisis_critico_y_sintesis.md`) presenta un cuestionario de reflexión y una síntesis analítica del proyecto.
