# 12. Decisión técnica: por qué el proyecto no usa `scikit-fuzzy`

**Estado:** aceptada.
**Alcance:** motor de inferencia difusa (FIS Puro y ANFIS), función de aptitud del algoritmo genético y utilidades de explicabilidad.
**Fecha de la revisión:** diciembre de 2026.

---

## 1. Contexto

El proyecto resuelve una clasificación multiclase con 7 variables físico-climáticas y 22 cultivos. Sobre ese problema conviven tres granularidades difusas:

| Sistema | Términos por variable | Reglas | Parámetros ANFIS |
|---------|-----------------------|--------|------------------|
| A | 3 | 66 | 11,658 |
| B | 5 | 110 | 19,430 |
| C | 7 | 154 | 27,202 |

El motor actual se apoya en:

- **PyTorch** para el ANFIS (`src/anfis_pytorch.py`): premisas gaussianas, consecuentes lineales de orden 1 y 22 logits con `Softmax`.
- **NumPy vectorizado** para el FIS Puro Tipo Sugeno de orden 0 (`src/fis_sugeno.py`).
- **PyGAD** para la optimización evolutiva (`src/ga_optimizer.py`), con un cromosoma de 183 genes (3 hiperparámetros + 70 parámetros de membresía + 110 interruptores de regla).

La pregunta que resuelve este documento es si conviene sustituir total o parcialmente ese motor por `scikit-fuzzy` (`skfuzzy`), y por qué la respuesta es **no**.

---

## 2. Decisión

**Se mantiene la implementación en PyTorch/NumPy. `scikit-fuzzy` no se incorpora como dependencia del proyecto.**

La única integración híbrida que se considera viable, y que tampoco se adopta por defecto, es:

1. `skfuzzy.cluster.cmeans` como alternativa documentada a `KMeans` para generar prototipos por cultivo (66, 110 y 154 reglas).
2. `skfuzzy.membership.gaussmf` como oráculo de pruebas unitarias de las funciones de membresía, nunca dentro del grafo de entrenamiento.

Ninguna de las dos aporta una mejora medible al resultado actual; ambas quedan como opciones de contingencia.

---

## 3. Motivos

### 3.1 `skfuzzy.control` implementa Mamdani, no Takagi-Sugeno multiclase

`skfuzzy.control` construye sistemas Mamdani: las reglas producen conjuntos difusos y la salida se obtiene por defusificación sobre el conjunto agregado (`centroid`, `bisector`, `mom`, etc.). El proyecto necesita otra cosa:

- Cada regla aporta un vector de 22 logits (`f_r(x) = a_r · x + b_r`).
- La salida es `logits = Σ w̄_r · f_r(x)`, con `w̄_r = softmax_r(log w_r)`.
- La decisión es `argmax` sobre esos logits.

Ese esquema TSK no existe de forma nativa en `skfuzzy.control`: no hay consecuentes crisp lineales ni normalización por regla. Implementarlo obligaría a construir 110 objetos `Consequent` y a hacer la agregación a mano, es decir, a reescribir el modelo actual con una API menos adecuada.

Una revisión reciente del ecosistema (2026) lo confirma: `scikit-fuzzy` ofrece inferencia Mamdani, operaciones de conjuntos y clustering, pero **no estimadores TSK entrenables por gradiente**.

### 3.2 `skfuzzy.gaussmf` rompe el grafo de `autograd`

`skfuzzy.membership.gaussmf` opera con arreglos NumPy y devuelve NumPy. Si se usa en la Capa 1 del ANFIS:

```python
# Lo que habría que hacer para usar skfuzzy en PyTorch
mu = skfuzzy.gaussmf(x.detach().numpy(), c, sigma)   # se pierde el grafo
mu_t = torch.from_numpy(mu)                          # nodo nuevo, sin gradiente
```

Con eso, `loss.backward()` ya no puede calcular `∂L/∂c_ij` ni `∂L/∂σ_ij`; `Adam` solo actualizaría los consecuentes. Para recuperar el entrenamiento de premisas habría que:

- calcular derivadas manuales de la gaussiana, o
- aproximar el gradiente por diferencias finitas sobre 70 parámetros (unas 71 pasadas por cada paso de optimización), o
- registrar una función `autograd.Function` propia.

Las tres opciones reimplementan exactamente la fórmula que hoy escribe PyTorch en una línea y que entrena con retropropagación automática.

### 3.3 Estabilidad numérica: la Capa 2 necesita espacio logarítmico

La fuerza de disparo es un producto de 7 membresías:

```
w_r = Π_i μ_{i,r}(x_i)
```

La implementación actual evita el subdesbordamiento sumando logaritmos:

```python
log_mu = -0.5 * ((x - c) / sigma) ** 2
log_w = log_mu.sum(dim=1)          # producto convertido en suma
w_bar = torch.softmax(log_w, 1)    # normalización estable
```

`skfuzzy` no ofrece una variante logarítmica. Si se implementa TSK en NumPy con producto de 7 gaussianas:

| Desviación típica `z` | μ(z) | Producto de 7 (float32) |
|-----------------------|------|--------------------------|
| 4 | 3.4e-4 | 4.6e-25 |
| 6 | 1.5e-8 | 1.7e-55 (subdesborda) |
| 10 | 1.9e-22 | 9e-153 |

Con `float32` el producto cae por debajo de `1e-38` con desviaciones moderadas; si todas las reglas subdesbordan, la normalización produce `0/0`. La alternativa de usar la t-norma `min` de Mamdani para evitarlo cambia la semántica del modelo: ya no sería el ANFIS del proyecto.

### 3.4 Costo dentro del bucle evolutivo de PyGAD

La función de aptitud entrena un candidato y se invoca cientos de veces por corrida. Medición real en el Sistema B (pop=15, gen=15, 6 épocas): **225 evaluaciones en 141.41 s** en la última corrida (134–141 s según la máquina), es decir, **≈0.63 s por evaluación**.

Proyección con la configuración estándar (pop=30, gen=50, 5 semillas):

| Configuración | Evaluaciones | Tiempo estimado |
|---------------|--------------|-----------------|
| B, una semilla | 1,500 | ~15 min |
| A + B + C, una semilla | 4,500 | ~45 min |
| A + B + C, 5 semillas | 22,500 | ~4 h |
| Añadiendo 4 juegos de pesos (Pareto) | 90,000 | ~16 a 18 h |

Con `skfuzzy.control` el costo se dispara por dos razones:

- `ControlSystemSimulation` evalúa **muestra a muestra**; no hay inferencia por lotes. Con 440 muestras y 1,500 candidatos son 660,000 simulaciones por sistema y semilla solo para inferir.
- Cada cromosoma exige reconstruir objetos `Antecedent`, `Rule` y `Consequent`. Con 110 reglas y 7 antecedentes por regla, son decenas de miles de objetos Python por corrida.

Si a eso se le suman diferencias finitas para 70 premisas (×71 pasadas), el entrenamiento deja de ser viable en CPU.

### 3.5 Mantenibilidad y paridad con `src/`

- `scikit-fuzzy` **no está instalado** en el entorno del proyecto ni declarado en `pyproject.toml`. Incorporarlo cambia el lockfile, el CI y la reproducibilidad documentada.
- La libreta y `src/` comparten hoy la misma lógica (verificado a nivel de AST). Migrar solo una parte crearía dos implementaciones divergentes del mismo modelo.
- El código actual son unas 200 líneas concentradas en `ANFISNetwork`, `PureSugenoFIS` y `ChromosomeCodec`; ya está probado, auditado y es el que produce los resultados del informe.

---

## 4. Tabla comparativa

| Criterio | `scikit-fuzzy` | Implementación actual | Decisión |
|----------|----------------|------------------------|----------|
| TSK/ANFIS nativo (22 logits + softmax) | No; solo Mamdani con defusificación por área | Sí; consecuentes lineales y softmax por regla | Mantener actual |
| Entrenamiento por gradiente de `c_ij`, `σ_ij` | No; NumPy sin `autograd` | Sí; `nn.Parameter` + `Adam` + `backward()` | Mantener actual |
| Estabilidad de la Capa 2 | Sin log-space; riesgo de underflow | Log-μ + `softmax` | Mantener actual |
| Inferencia por lotes (440 muestras) | Bucle Python por muestra | Vectorizada; 0.0012 ms/muestra en ANFIS B | Mantener actual |
| Costo en el fitness del GA | Prohibitivo (reconstrucción de reglas y simulaciones) | ≈0.63 s/evaluación medido | Mantener actual |
| Poda binaria por cromosoma | Base de reglas estática; reconstrucción costosa | `rule_mask` tensor + `gather` de reglas activas | Mantener actual |
| Frente de Pareto por pesos | No aplica | Trivial: `w1, w2, w3` en la función de fitness | Mantener actual |
| Dependencias | Añade `scikit-fuzzy` | Stack cerrado y reproducible | Mantener actual |
| `cmeans` para prototipos | Sí, nativo | `KMeans` por cultivo (determinista con `seed + clase`) | Híbrido opcional |
| Visualización de MFs | Equivalente (matplotlib) | Ya integrada con la paleta del proyecto | Mantener actual |
| Oráculo de pruebas de `gaussmf` | Útil | — | Híbrido opcional |

---

## 5. Dónde sí aportaría valor (y por qué no se adopta)

### 5.1 `skfuzzy.cluster.cmeans`

**Viable.** Sustituir `KMeans` por *fuzzy c-means* en `generate_rules_by_clustering` es posible y barato: 22 llamadas por sistema (una por cultivo), con costo despreciable frente a las horas del GA.

**Por qué no se adopta por defecto:** el pipeline no usa las membresías suaves; solo necesita los centroides para asignar cada prototipo al término lingüístico más cercano. `cmeans` devuelve el mismo tipo de centroide y la discretización posterior borra la diferencia. Añadir la dependencia no cambia el número de reglas ni la precisión esperada.

**Cuándo reconsiderarlo:** si se quisiera modelar pertenencia difusa de un prototipo a varios términos (en lugar de `argmin`), o si se busca una comparación académica explícita entre `KMeans` y `cmeans`.

### 5.2 FIS Puro (A, B, C)

**No viable tal cual.** El FIS Puro es TSK de orden 0 (consecuente constante por regla). `skfuzzy.control` no lo representa de forma nativa; además, su simulación por muestra sería cientos de veces más lenta que el `predict_scores` vectorizado actual.

**Alternativa de bajo riesgo:** usar `skfuzzy` solo para verificar numéricamente las MFs y comparar predicciones en un puñado de muestras, nunca como motor de evaluación.

### 5.3 Visualización y auditoría de MFs

**No aporta.** `skfuzzy` no tiene utilidades de graficado superiores a matplotlib. Las figuras actuales (antes/después de PyGAD, fondo blanco, acentos Gruvbox) ya cumplen el requisito y están integradas con el estilo del cuaderno.

---

## 6. Evidencia en el código y en el entorno

| Elemento | Ubicación | Observación |
|----------|-----------|-------------|
| Inferencia logarítmica | `ANFISNetwork.forward` en `02_avance2_mlp_fis_anfis.ipynb` (Sección 4) | `log_mu`, `log_w`, `softmax` |
| FIS Puro vectorizado | `PureSugenoFIS.predict_scores` (Sección 3) | Producto en log + `scipy.special.softmax` |
| Máscara de poda | `ANFISNetwork.forward`, `rule_mask` | `nonzero` + `gather` de reglas activas |
| Cromosoma y reparación | `ChromosomeCodec` (Sección 5) | 183 genes, reparación monótona |
| Tiempo del GA | `results/avance2_ga_metrics.json` | `ga_time_s = 141.41` (B, pop=15, gen=15) |
| Dependencia ausente | `pyproject.toml` y entorno `.venv` | `scikit-fuzzy` no declarado ni instalado |

---

## 7. Consecuencias

1. **No hay cambios de dependencias ni del lockfile.** El proyecto sigue instalándose con `uv sync` sin paquetes adicionales.
2. **La libreta y `src/` conservan la misma lógica.** Cualquier corrección futura se aplica una vez y se replica en ambos lugares.
3. **El costo del barrido final queda acotado.** Las horas del proyecto se invierten en las 5 semillas y el frente de Pareto, no en reescribir el motor difuso.
4. **La decisión es reversible con condiciones claras** (ver sección 8).

---

## 8. Cuándo revisar esta decisión

Se reconsideraría la migración solo si se cumple alguna de estas condiciones:

- Aparece una versión de `scikit-fuzzy` con TSK nativo, consecuentes lineales y compatibilidad con `autograd` o JAX.
- El proyecto pasa de inferencia offline a un despliegue Mamdani puro donde la defusificación por área sea un requisito del cliente.
- Se necesita una base de reglas Mamdani para una interfaz de experto y el modelo TSK se conserva en paralelo como motor de cálculo.

Mientras no ocurra nada de eso, migrar solo añadiría dependencia, lentitud y duplicación.

---

## 9. Deuda técnica relacionada (independiente de la librería)

La auditoría del cuaderno detectó puntos que **no se resuelven cambiando de motor** y que deben atenderse antes de la entrega final:

| Hallazgo | Impacto | Acción |
|----------|---------|--------|
| Reglas duplicadas por colapso de prototipos | A: 39/66 únicas; B: 86/110; C: 128/154 | Deduplicar en `generate_rules_by_clustering` (ablación) |
| Cultivos sin regla activa tras la poda | `jute` y `rice` con 0 reglas directas | Penalización de cobertura en el fitness |
| Falta `μ ± σ` | Una sola semilla (42) en todo el cuaderno | Barrido de 5 semillas con partición fija |
| Falta frente de Pareto real | Solo una dispersión reglas–F1 de una corrida | Barrido de pesos y filtro de no dominados |
| Conteo de parámetros del GA | 7,638 reportados; 7,568 realmente entrenables (70 premisas congeladas) | `active_trainable_params(freeze_premises=True)` |
| Caché de fitness redondeada a 3 decimales | Posibles colisiones entre cromosomas | Clave con `tobytes()` |
| Reparación posterior a la evaluación | `best_fitness_val` puede no corresponder a los genes reentrenados | Reevaluar el mejor cromosoma reparado |
| Etiquetas de reglas contradictorias | `clase_consecuente=coffee` con `ENTONCES banana` | Distinguir `clase_inicial` y `clase_aprendida` |

El detalle de estos hallazgos está en `docs/11_hallazgos_auditoria_avance2.md`.

---

## 10. Referencias internas

- `docs/02_introduccion_logica_difusa_y_anfis.md`: construcción del FIS y del ANFIS.
- `docs/03_introduccion_algoritmos_geneticos.md`: cromosoma, fitness y operadores de PyGAD.
- `docs/06_glosario_funciones.md`: funciones de `src/anfis_pytorch.py`, `src/fis_sugeno.py` y `src/ga_optimizer.py`.
- `docs/07_flujo_del_codigo.md`: pipeline y ejecución reproducible.
- `docs/11_hallazgos_auditoria_avance2.md`: auditoría de resultados y deuda técnica.

---

## Qué aprendimos de los experimentos y por qué importa

Los experimentos confirman nuestra hipótesis inicial: el rendimiento de una red neuronal no depende solo de cuántas neuronas tiene, sino de cómo se configura su entrenamiento. En nuestro caso, la red inicial (`MLP Base`, con 3,318 parámetros) obtuvo un **Macro F1 de 0.9452** en validación (`0.9587` en prueba). Al quitarle el `Dropout` y ajustar la velocidad de aprendizaje sin cambiar su tamaño (`ANN-1`), su puntaje en validación subió a **0.9682**. Esto demuestra que, en tablas de datos relativamente pequeñas y limpias, apagar neuronas al azar frenaba el aprendizaje.

Cuando probamos una red más profunda y estabilizada (`ANN-3`, con 12,534 parámetros), el modelo alcanzó un **Macro F1 de 0.9863 en prueba** (`98.64%` de aciertos), igualando a los árboles de decisión (`0.9862`) y superando al sistema neuro-difuso (`ANFIS+PyGAD`, `0.9703`). Por otro lado, la versión ligera `ANN-6` logró **0.9659 en validación** usando casi un **40% menos de parámetros** (`2,038`), ideal si buscamos ahorrar memoria.

Sin embargo, acertar más no siempre lo es todo: una red neuronal funciona como una "caja negra" y necesita herramientas externas (como SHAP) para explicar sus decisiones. En cambio, el sistema difuso (`FIS Sistema B`) y su versión optimizada con algoritmos genéticos (`ANFIS+PyGAD`, que redujo el sistema a **43 reglas claras**) razonan usando medidas reales del campo (`kg/ha`, `°C`, `%`, `pH`, `mm`). Por ejemplo, en el caso difícil de la muestra `#134`, el sistema difuso mostró un empate casi exacto entre *mothbeans* (`0.4394`) y *blackgram* (`0.4389`), dos leguminosas muy parecidas en clima y suelo. Poder ver qué reglas se activaron y por qué dudó el modelo hace que los sistemas difusos sean la mejor opción cuando necesitamos explicar y auditar cada recomendación agrícola.

