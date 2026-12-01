# 10. Analisis Critico y Sintesis

Este documento contiene dos partes: una Parte A con 18 preguntas de reflexión y respuestas detalladas, y una Parte B con una síntesis analítica e implicaciones prácticas. No se asume conocimiento previo.

---

## Parte A. Cuestionario de Reflexion y Analisis Critico (18 preguntas)

### 1. ¿Por qué elegir un modelo con menos reglas aunque tenga 0.5% menos de exactitud?

**Respuesta:** Porque el objetivo del proyecto no es solo acertar, sino también explicar. Un sistema con 45 reglas puede leerse y validarse por un agrónomo; un sistema con 110 reglas es demasiado largo para revisar en el campo. Perder 0.5% de precisión (por ejemplo, pasar de 0.9840 a 0.9615 en Macro F1 en el modo rápido de src/) es un precio razonable a cambio de una regla setenta veces más corta y fácil de auditar. En la libreta final del Avance 2 se llegó a 43 reglas con pérdida de solo 1.37 puntos (F1 0.9703).

**Pregunta para el lector:** ¿Prefieres un médico que acierte el 99% pero no te explique por qué, o uno que acierte el 96% y te muestre la regla exacta que usó?

### 2. ¿Por qué Test nunca entra en PyGAD?

**Respuesta:** Porque si el algoritmo genético pudiera ver Test durante la evolución, encontraría reglas que memorizan Test en lugar de aprender patrones generales. El resultado en Test sería artificialmente alto y no se generalizaría a parcelas nuevas. Test es el examen final: solo se usa una vez, con el mejor modelo ya definido.

**Pregunta para el lector:** ¿Qué pasaría si un estudiante pudiera ver las preguntas del examen final antes de estudiar? ¿Su calificación reflejaría lo que realmente aprendió?

### 3. ¿Por qué entrenar 6 épocas en evolución y 30 épocas al final?

**Respuesta:** Las 6 épocas son solo para comparar candidatos rápidamente durante la evolución. Entrenar a 30 individuos por 50 generaciones con 30 épocas cada uno sería demasiado lento. Las 30 épocas finales son para que el mejor cromosoma alcance su mejor precisión real antes de la evaluación en Test.

**Pregunta para el lector:** ¿Por qué no usar siempre 30 épocas en la evolución? ¿Qué problema de tiempo crearía?

### 4. ¿Por qué la mutación puede empeorar un individuo temporalmente pero es indispensable?

**Respuesta:** La mutación introduce cambios aleatorios que pueden romper un buen diseño a corto plazo, pero también permite escapar de soluciones mediocres (mínimos locales). Sin mutación, el algoritmo solo combinaría lo que ya tiene y podría quedarse atrapado en un diseño suboptimal.

**Analogía de la vida diaria:** Es como probar un ingrediente nuevo en una receta. A veces el plato sale peor, pero otras veces descubres una combinación que mejora el resultado original.

### 5. ¿Por qué el Sistema C de 7 términos puede sobreajustar frente al Sistema B de 5 términos?

**Respuesta:** El Sistema C tiene 154 reglas frente a 110 del Sistema B. Más reglas significa más capacidad para memorizar detalles específicos de los datos de entrenamiento, incluyendo ruido. Esto puede dar mejor precisión en Train pero peor en Test (sobreajuste). De hecho, en los resultados reales, el Sistema C de ANFIS sin GA tiene F1 0.9682, menor que el Sistema B con 0.9840.

**Pregunta para el lector:** ¿Más complejidad siempre significa mejor precisión? ¿Por qué o por qué no?

### 6. ¿Cuál es la diferencia entre FIS Puro y ANFIS?

**Respuesta:** El FIS Puro tiene reglas fijas que no cambian con los datos (0 parámetros entrenables). ANFIS ajusta sus campanas y consecuencias con datos reales usando aprendizaje automático (miles de parámetros). ANFIS es más preciso pero más complejo.

**Resultado real:** FIS Puro Sistema B tiene F1 0.9214; ANFIS sin GA Sistema B tiene F1 0.9840.

### 7. ¿Qué significa que ANFIS sea un sistema neuro-difuso?

**Respuesta:** Es la combinación de una red neuronal y un sistema difuso. Conserva las reglas difusas legibles (SI ... ENTONCES ...) pero usa el entrenamiento neuronal para ajustar los centros, anchos y consecuencias de esas reglas.

### 8. ¿Por qué se usa K-Means por cultivo en lugar de una rejilla completa de reglas?

**Respuesta:** Una rejilla completa de todos los términos de las 7 variables generaría miles o millones de reglas (por ejemplo, 5⁷ = 78,125 para el Sistema B), imposibles de leer. K-Means por cultivo genera solo reglas que realmente ocurren en los datos: 5 términos × 22 cultivos = 110 reglas para el Sistema B.

### 9. ¿Qué mide el Frente de Pareto?

**Respuesta:** Muestra el equilibrio entre precisión (Macro F1 en Test) y complejidad (número de reglas activas). Los puntos en el frente son los que no son dominados por ningún otro: no hay otro modelo que sea a la vez más preciso y más simple.

**Referencia:** El Árbol de Decisión con 34 hojas y F1 0.9862 se marca como punto de referencia en el frente.

### 10. ¿Qué es la poda de reglas y cómo afecta al tamaño del modelo?

**Respuesta:** La poda apaga reglas innecesarias mediante interruptores 0/1 en el cromosoma del algoritmo genético. No cambia el tamaño del cromosoma, pero reduce el número de reglas activas. En el modo rápido de src/ del Sistema B, pasó de 110 reglas a 45 (reducción del 59.09%). Esto también reduce los parámetros entrenables (de 19,430 a 7,990). En la libreta final del Avance 2 se llegó a 43 reglas (reducción del 60.91%) con 7,638 parámetros.

### 11. ¿Qué es SHAP y para qué se usa en este proyecto?

**Respuesta:** SHAP es una técnica de auditoría que se ejecuta después de entrenar un modelo de caja negra (el MLP) para estimar cuán importante fue cada variable en sus decisiones. Se usa para contrastar la explicabilidad post-hoc del MLP contra las reglas difusas nativas de ANFIS, que son legibles por diseño.

**Resultado real:** Para el MLP, las 3 variables más importantes son P (Fósforo), N (Nitrógeno) y humidity (Humedad).

### 12. ¿Por qué se conserva la unidad física real en lugar de escalar a [0,1]?

**Respuesta:** Para que las reglas sigan siendo legibles. Una regla "SI N es Alto (90 kg/ha)" tiene sentido para un agricultor. Si se escala a [0,1], la regla sería "SI N es Alto (0.64)", lo que no tiene significado agronómico directo.

### 13. ¿Qué es el underflow y cómo se evita en ANFIS?

**Respuesta:** El underflow ocurre cuando multiplicar muchos números pequeños da un resultado tan pequeño que la computadora lo redondea a cero. En ANFIS se evita trabajando en espacio logarítmico (sumar log-membresías en lugar de multiplicar membresías) y normalizando con softmax.

### 14. ¿Cuántos cultivos hay y cómo están distribuidos?

**Respuesta:** Hay 22 cultivos, cada uno con exactamente 100 muestras. Las clases están balanceadas, lo que evita que el modelo se incline por los cultivos con más ejemplos.

### 15. ¿Cuál es la partición de datos y por qué es estratificada?

**Respuesta:** 60% Train (1,320), 20% Validation (440), 20% Test (440). Es estratificada porque cada cultivo aparece proporcionadamente en cada conjunto (aproximadamente 60, 20 y 20 muestras por cultivo). Esto evita que algún cultivo falte en un conjunto.

### 16. ¿Qué es la fuga de datos y cómo se previene en este proyecto?

**Respuesta:** Es que información de Test se filtre al entrenamiento. Se previene porque: (1) Test nunca se usa durante el entrenamiento ni la evolución, (2) el fitness de PyGAD se calcula solo en Validation, (3) el escalador se ajusta solo sobre Train, (4) la extracción de reglas usa Validation como referencia, nunca Test.

### 17. ¿Qué métricas se usan para evaluar el desempeño?

**Respuesta:** Accuracy, Precision, Recall, Macro F1-Score, Matriz de Confusión, Permutation Importance y SHAP. La métrica principal es Macro F1 porque equilibra precisión y recall y trata a todos los 22 cultivos por igual.

### 18. ¿Cuál es la hipótesis H1 y se cumple?

**Respuesta:** H1 dice: reducir al menos 40% de reglas activas perdiendo menos de 2% en Macro F1. En el modo rápido de src/ del Sistema B, se redujo 59.09% de reglas (cumple el 40%) pero la pérdida de F1 fue de 2.25 puntos (ligeramente por encima del 2%). En la libreta final del Avance 2 se redujo 60.91% de reglas con una pérdida de solo 1.37 puntos (F1 0.9703), cumpliendo plenamente H1. Las 5 corridas completas darán el resultado definitivo con μ ± σ.

### 19. Si el Sistema C tiene más reglas (154) y más parámetros (27,202) que el Sistema B (110 reglas, 19,430 parámetros), ¿por qué obtuvo peor desempeño en Test y qué evidencia demuestra que sufrió sobreajuste?

**Respuesta:** Más reglas dan más capacidad para memorizar detalles específicos del entrenamiento, incluido el ruido, lo que puede mejorar Train pero empeorar Test (sobreajuste). La evidencia real en los archivos de resultados es:

- F1 en Train (epoca 30): Sistema C = 0.9735, Sistema B = 0.9749 (similares)
- F1 en Validation (epoca 30): Sistema C = 0.9364, Sistema B = 0.9583 (C es peor)
- Brecha Train-Val: Sistema C = 3.71 pp, Sistema B = 1.65 pp (la brecha de C es más del doble)
- Mejor F1 en Validation: Sistema C lo alcanza en la epoca 3 y luego cae; Sistema B lo alcanza en la epoca 22

**Analogía cotidiana:** Es como un estudiante que se aprende de memoria los exámenes de práctica del año pasado. En esos exámenes saca 100, pero en el examen oficial con preguntas nuevas no sabe responder porque no entendió el tema, solo memorizó.

**Pregunta para el lector:** ¿Más complejidad siempre significa mejor precisión? ¿Por qué o por qué no?

### 20. Cuando un modelo obtiene 98.4 % de exactitud en Test, ¿cómo podemos demostrar científicamente que ese resultado es legítimo y no producto de una fuga de datos (data leakage)?

**Respuesta:** Se aplican cinco pruebas de auditoría documentadas en `docs/11_hallazgos_auditoria_avance2.md`:

1. **Cero filas duplicadas:** 0 registros repetidos dentro de Train, Validation y Test, y 0 coincidencias exactas entre particiones.
2. **Techo del problema (1-NN):** un modelo trivial de vecino más cercano acierta 0.9864 en Test, demostrando que las fronteras entre cultivos están bien definidas en los datos.
3. **Errores con sentido agronómico:** los 7 errores de ANFIS B en Test ocurren entre cultivos parecidos (`rice`/`jute`, `watermelon`/`muskmelon`, legumbres entre sí), no al azar.
4. **Ruido de muestreo:** cada cultivo tiene solo 20 muestras en Validation y 20 en Test; unos pocos casos difíciles concentrados por azar en Validation mueven el promedio sin sesgo real.
5. **Equivalencia en frío:** ANFIS sin entrenar replica al FIS Puro con una diferencia máxima de puntajes de 0.0000003, validando que la arquitectura es correcta.

**Analogía cotidiana:** Es como revisar una factura larga línea por línea antes de pagar. Que el total sea alto no significa que esté bien; hay que confirmar que cada cobro corresponde a un servicio real.

**Pregunta para el lector:** Si un modelo acierta el 100% en Test pero no pasa ninguna de estas cinco pruebas, ¿confiaría en su resultado para decisiones reales?

### 21. ¿Por qué ANFIS B obtuvo 0.9591 en Validation y 0.9841 en Test si ambos conjuntos tienen la misma dificultad promedio?

**Respuesta:** Ambos conjuntos tienen 440 parcelas con 20 muestras por cada uno de los 22 cultivos, y su distribución de dificultad es casi idéntica (la distancia promedio al vecino más cercano de Train es 0.0859 en Validation y 0.0866 en Test). La diferencia de 2.57 puntos en Macro F1 se explica por ruido de muestreo en muestras pequeñas: en Validation, algunos cultivos difíciles concentraron más errores (`jute` con recall 0.80, `mothbeans` con 0.75, `watermelon` con 0.75), mientras que en Test esos mismos cultivos mejoraron (`jute` 1.00, `mothbeans` 0.90, `watermelon` 0.90). Con solo 20 muestras por cultivo, unos pocos aciertos o errores mueven el promedio global.

**Analogía cotidiana:** Es como lanzar una moneda 20 veces. Puede salir cara 12 veces y cruz 8 por azar, aunque la moneda sea justa. Con 1000 lanzamientos el resultado se acerca más al 50-50.

**Pregunta para el lector:** ¿Por qué no es raro que Validation y Test den resultados diferentes aunque tengan la misma dificultad promedio?

### 22. Si Random Forest alcanza 0.9977 y ANFIS B alcanza 0.9840, ¿por qué seguimos prefiriendo evolucionar ANFIS B con PyGAD en lugar de quedarnos con Random Forest?

**Respuesta:** Porque el objetivo del proyecto no es solo acertar, sino también explicar. Random Forest es una caja negra: acierta el 99.77% pero no puede decirle a un agrónomo "por qué recomienda arroz y no maíz". ANFIS B conserva reglas escritas en lenguaje humano ("SI el Nitrógeno es Alto Y la Humedad es Alta ENTONCES Arroz") que un agricultor puede leer y validar en el campo. Además, el siguiente paso del proyecto es aplicar PyGAD para reducir al menos el 40% de las 110 reglas activas, acercándose a la simplicidad del Árbol de Decisión (34 hojas) sin destruir la precisión.

**Analogía cotidiana:** Prefieres un médico que acierte el 96% y te muestre la regla exacta que usó, a uno que acierte el 99% pero no te explique por qué.

**Pregunta para el lector:** ¿Confiaría más en un sistema que dice "planta arroz" sin explicar, o en uno que dice "planta arroz porque el nitrógeno y la humedad son altos"?

---

## Parte B. Sintesis Analítica e Implicaciones Prácticas

### 1. Rigor experimental

El proyecto sigue un protocolo estricto que garantiza resultados confiables:

- **Aislamiento de Test:** Los 440 registros de Test nunca se ven durante el entrenamiento, la selección de hiperparámetros ni la evolución genética. Solo se usan una vez al final, con el mejor modelo ya definido.
- **Partición fija y estratificada:** SEED = 42 y división 60/20/20 garantizan reproducibilidad y representación equilibrada de los 22 cultivos.
- **Estabilidad numérica:** El uso de espacio logarítmico en ANFIS evita el underflow al multiplicar 7 membresías Gaussianas.
- **Repeticion:** 5 corridas independientes con semillas {10, 20, 30, 40, 50} permiten reportar μ ± σ y distinguir resultados reales de resultados por azar.
- **Escalado controlado:** MinMaxScaler se ajusta solo sobre Train, evitando fuga de datos.

### 2. Demostración del equilibrio en el Frente de Pareto

El Frente de Pareto muestra que no hay un único "mejor modelo", sino una gama de opciones según qué se valore más:

- **Máxima precisión:** Random Forest (F1 0.9977) y ANFIS sin GA Sistema B (F1 0.9840), pero son modelos complejos y de caja negra o con muchas reglas.
- **Mejor equilibrio:** ANFIS + PyGAD reduce drásticamente el número de reglas (de 110 a 45 en el modo rápido de src/, y de 110 a 43 en la libreta final del Avance 2) con una pérdida moderada de precisión (de 0.9840 a 0.9615 en el modo rápido, y de 0.9840 a 0.9703 en la libreta final, solo 1.37 puntos).
- **Referencia de simplicidad:** El Árbol de Decisión con 34 hojas y F1 0.9862 marca la cota de complejidad aceptable.

**Pregunta para el lector:** ¿En qué punto del frente de Pareto se ubicaría una aplicación agrícola real en un dispositivo móvil con poca memoria y conexión a internet limitada?

### 3. Ventajas reales de modelos ligeros e interpretables

#### Para dispositivos de bajos recursos

Un modelo con menos reglas y menos parámetros requiere menos memoria y menos tiempo de procesamiento. Esto permite ejecutar la recomendación de cultivos en teléfonos inteligentes o sensores de campo sin necesidad de servidores potentes.

**Resultado real:** La inferencia del MLP toma 0.000383 ms por muestra, mientras que ANFIS + PyGAD toma 0.000794 ms. Ambos son extremadamente rápidos, pero el modelo podado usa menos memoria interna.

#### Para toma de decisiones transparentes en el campo

Un agricultor puede preguntar "¿por qué recomienda arroz y no maíz?" y obtener una respuesta en lenguaje humano: "SI el Nitrógeno es Alto Y la Humedad es Alta ENTONCES Arroz". Esto genera confianza y permite validar las recomendaciones con conocimiento agronómico previo.

**Pregunta para el lector:** ¿Confiaría más en un sistema que dice "planta arroz" sin explicar, o en uno que dice "planta arroz porque el nitrógeno y la humedad son altos"?

### 4. Limitaciones identificadas

1. **Pérdida de precisión al podar:** El modo rápido de src/ muestra una pérdida de 2.25 puntos en Macro F1 al reducir reglas del 110 al 45. En la libreta final del Avance 2 la pérdida es de solo 1.37 puntos (de 0.9840 a 0.9703 al pasar de 110 a 43 reglas). Las 5 corridas completas definirán si esta pérdida es aceptable.
2. **Tiempo de optimización:** El modo rápido de src/ toma 110.78 segundos. Las 5 corridas completas con 50 generaciones cada una tomarán considerablemente más tiempo.
3. **Dependencia de Validation:** La calidad del resultado depende de que Validation sea representativa de Test. Si la partición no es buena, el mejor cromosoma seleccionado podría no ser el mejor en Test.
4. **Interpretabilidad limitada de SHAP:** SHAP explica el MLP después de entrenar, pero no ofrece reglas tan claras como las difusas nativas de ANFIS.

### 5. Trabajo futuro

- Ejecutar las 5 corridas completas y reportar μ ± σ definitivo.
- Barrer más combinaciones de pesos Pareto para explorar mejor el frente.
- Probar otras funciones de membresía (triangulares, trapezoidales) además de Gaussianas.
- Integrar el sistema en una interfaz móvil para agricultores.
- Validar las reglas extraídas con agrónomos expertos en campo.

---

## Conclusión

Este proyecto demuestra que es posible construir un sistema de recomendación de cultivos que sea a la vez preciso e interpretable. Integrando Redes Neuronales, Lógica Difusa y Algoritmos Genéticos, se obtiene un modelo que puede explicar sus decisiones en lenguaje humano mientras mantiene una precisión competitiva. La poda evolutiva con PyGAD reduce drásticamente la complejidad sin destruir el desempeño, haciendo el sistema adecuado para dispositivos de bajos recursos y para decisiones transparentes en el campo agrícola.

El siguiente paso es completar el Bloque 4 (5 semillas, barrido de Pareto y .ipynb final) para consolidar todos los resultados antes de la entrega final del 10 de diciembre de 2026.
