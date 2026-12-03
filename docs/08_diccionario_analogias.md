# 08. Diccionario de Analogías Cotidianas

Este documento traduce cada concepto técnico del proyecto a situaciones de la vida diaria, organizadas en bloques temáticos. No se asume ningún conocimiento previo.

---

## Bloque 1: Preparación de datos y particiones

### Semilla 42

**Concepto técnico:** Un número fijo que inicializa el generador de números aleatorios para que las divisiones de datos y los entrenamientos sean siempre iguales y reproducibles.

**Analogía de la vida diaria:** Es como usar la misma receta con las mismas cantidades exactas cada vez que cocinas. Si cambias un poco la sal o el fuego, el plato sale distinto. La semilla 42 garantiza que cualquiera que repita el experimento obtenga exactamente las mismas parcelas en Train, Validation y Test.

**Por qué importa:** Sin semilla fija, dos personas ejecutando el mismo código podrían obtener particiones distintas y resultados diferentes, lo que impediría comparar experimentos.

### MinMaxScaler

**Concepto técnico:** Una herramienta que comprime todas las variables al rango [0, 1] restando el mínimo y dividiendo por el rango, ajustada solo sobre Train.

**Analogía de la vida diaria:** Imagina que mides la estatura de personas en metros y el peso en kilogramos. Los números de peso (50 a 120) son mucho más grandes que los de estatura (1.5 a 2.0). Si los sumas directamente, el peso domina. MinMaxScaler es como expresar todo como un porcentaje del máximo: la persona más pesada vale 1.0, la más liviana vale 0.0, y lo mismo para la estatura. Así ninguna variable domina por tener números grandes.

**Por qué importa:** Las redes neuronales aprenden mejor cuando todas las entradas están en una escala similar. Pero FIS y ANFIS no lo usan porque destruirían la interpretabilidad (una regla "N es Alto" en kg/ha deja de tener sentido si N se convierte en 0.64).

### Train / Validation / Test

**Concepto técnico:** División de los 2,200 registros en 60% (1,320) para entrenar, 20% (440) para ajustar y 20% (440) guardado para el examen final.

**Analogía de la vida diaria:** Estudias con tus apuntes (Train), haces exámenes de práctica con solucionario (Validation) para saber qué mejorar, y presentas el examen oficial sin haber visto las preguntas antes (Test).

**Por qué importa:** Si evalúas con los mismos datos con los que entrenaste, el modelo puede memorizar y parecer perfecto, pero fallar con datos nuevos.

### Fuga de datos (data leakage)

**Concepto técnico:** Que información de Test o Validation se filtre accidentalmente al entrenamiento, haciendo que el resultado parezca mejor de lo que realmente es.

**Analogía de la vida diaria:** Es como si un estudiante viera las preguntas del examen oficial antes de estudiar. Obtendría una calificación alta, pero no porque aprendió la materia, sino porque ya conocía las respuestas.

**Por qué importa:** En este proyecto, Test es estrictamente prohibido durante el entrenamiento, la selección y la evolución genética. Solo se usa una vez al final.

---

## Bloque 2: Redes Neuronales

### Neurona artificial

**Concepto técnico:** Una unidad de cálculo que recibe varias entradas, las multiplica por pesos, les suma un bias y pasa el resultado por una función de activación.

**Analogía de la vida diaria:** Un comité de 7 asesores. Cada asesor opina sobre una variable del suelo (nitrógeno, fósforo, etc.). Tú no escuchas a todos por igual: le das más importancia al asesor del nitrógeno y menos al del pH. Sumas todas las opiniones ponderadas y decides si siembra o no.

### Pesos

**Concepto técnico:** Números que indican cuán importante es cada entrada para cada neurona. Se aprenden durante el entrenamiento.

**Analogía de la vida diaria:** En un equipo de fútbol, el entrenador le da más peso a la opinión del capitán que a la de un jugador nuevo. Los pesos son esas importancias relativas.

### Matriz de pesos (kernel denso)

**Concepto técnico:** En una capa densa, la matriz que conecta cada neurona de entrada con cada neurona de salida. Su forma es `entrada × salida`. No es un kernel espacial como el de una CNN.

**Analogía de la vida diaria:** Es una tabla de conexiones entre dos filas de personas: cada persona de la fila A le pasa un valor a cada persona de la fila B, con un peso distinto. Si hay 7 personas en A y 64 en B, la tabla tiene 7×64 casillas.

**Por qué importa:** Permite describir el tamaño real de una capa densa sin confundirlo con una ventana de convolución 3×3, que no existe en una MLP.

### Épocas

**Concepto técnico:** Una pasada completa por todos los datos de entrenamiento. El MLP usa 30 épocas.

**Analogía de la vida diaria:** Leer un libro completo una vez es una época. Si lo lees 30 veces, cada vez notas detalles que antes se te pasaron.

### Batch size

**Concepto técnico:** Cuántas parcelas se procesan a la vez antes de ajustar los pesos. El MLP usa 32.

**Analogía de la vida diaria:** Un profesor corrige exámenes de 32 en 32. Después de cada lote, ajusta su criterio de calificación antes de seguir con el siguiente lote.

### Costo computacional (memoria, entrenamiento e inferencia)

**Concepto técnico:** Medidas del precio de un modelo: cuántos valores guarda (memoria), cuánto tarda en entrenar y cuánto tarda en predecir una muestra.

**Analogía de la vida diaria:** Un auto no se elige solo por su velocidad máxima; también importan el consumo, el espacio que ocupa y el tiempo de respuesta. Un modelo con 0,9863 de F1 pero 50 MB puede no caber en un dispositivo pequeño; uno de 51 KB sí.

**Por qué importa:** El proyecto busca un sistema desplegable y explicable, no solo el número más alto. ANN-3 es un buen equilibrio: precisión alta con un costo pequeño.

### Tasa de aprendizaje (learning rate)

**Concepto técnico:** Qué tan grande es cada paso de ajuste de los pesos. El MLP usa 0.001.

**Analogía de la vida diaria:** Es como girar el mando de una ducha para ajustar la temperatura. Un giro grande (tasa alta) cambia la temperatura rápido pero puede pasarse del punto ideal. Un giro pequeño (tasa baja) tarda más pero es más preciso.

### Dropout

**Concepto técnico:** Durante el entrenamiento, apaga aleatoriamente el 20% de las neuronas para obligar a la red a no depender de una sola vía.

**Analogía de la vida diaria:** Un equipo de trabajo donde, en cada reunión, el 20% de los miembros falta al azar. Esto obliga a los demás a aprender a hacer el trabajo sin depender de una sola persona, evitando que el equipo colapse si alguien falta.

### Overfitting (sobreajuste)

**Concepto técnico:** Cuando el modelo memoriza los datos de entrenamiento en lugar de aprender patrones generales, y falla con datos nuevos.

**Analogía de la vida diaria:** Un estudiante que se aprende de memoria las respuestas exactas de los exámenes de práctica del año pasado. Obtiene 100 en esos exámenes, pero en el examen oficial con preguntas nuevas no sabe qué responder.

### Underfitting (subajuste)

**Concepto técnico:** Cuando el modelo es demasiado simple para capturar los patrones de los datos, y falla tanto en entrenamiento como en datos nuevos.

**Analogía de la vida diaria:** Un estudiante que solo memoriza el título de cada lección pero no lee el contenido. No entiende nada y falla en todo.

### Caja negra

**Concepto técnico:** Un modelo que acierta pero no puede explicar por qué tomó cada decisión. El MLP es una caja negra.

**Analogía de la vida diaria:** Un chef que te da un platillo delicioso pero se niega a darte la receta. Sabes que está bueno, pero no sabes por qué ni cómo reproducirlo.

---

## Bloque 3: Lógica Difusa y ANFIS

### Lógica rígida vs. lógica difusa

**Concepto técnico:** La lógica tradicional dice que algo es verdadero (1) o falso (0). La lógica difusa permite grados intermedios entre 0 y 1.

**Analogía de la vida diaria:** Un interruptor de luz tradicional solo tiene dos estados: encendido o apagado. Un regulador (dimmer) permite que la luz esté al 20%, 60% o 90%. La lógica difusa es el dimmer del razonamiento.

### Campanas Gaussianas

**Concepto técnico:** Curvas en forma de campana que indican cuánto pertenece un valor numérico a una etiqueta humana (Bajo, Medio, Alto). Tienen un centro (c) y un ancho (σ).

**Analogía de la vida diaria:** Clasificar la estatura de las personas. No hay un corte exacto donde alguien deja de ser "mediano" para volverse "alto". Hay una transición suave: alguien de 1.70 m es un poco mediano y un poco alto al mismo tiempo.

### Centro (c) de la campana

**Concepto técnico:** El valor más representativo de una etiqueta lingüística. Donde la membresía es 1.0 (máxima).

**Analogía de la vida diaria:** Si dices "temperatura agradable", el centro podría ser 22 °C. A esa temperatura, la membresía en "agradable" es máxima.

### Desviación σ (ancho) de la campana

**Concepto técnico:** Qué tan rápido cae la membresía al alejarse del centro. Un sigma pequeño significa que la etiqueta es muy específica; un sigma grande significa que abarca muchos valores.

**Analogía de la vida diaria:** Si dices "cerca de casa", un sigma pequeño significa a una cuadra; un sigma grande significa a cinco kilómetros.

### Agrupamiento por cultivo (K-Means por clase)

**Concepto técnico:** Generar reglas iniciales buscando prototipos representativos de cada cultivo por separado, en lugar de combinar todos los términos de todas las variables.

**Analogía de la vida diaria:** En lugar de escribir todas las combinaciones posibles de ingredientes para 22 recetas, un chef anota solo las combinaciones que realmente usa en su cocina para cada plato.

### Espacio logarítmico vs. underflow

**Concepto técnico:** Al multiplicar 7 probabilidades pequeñas, el resultado puede ser tan pequeño que la computadora lo redondea a cero (underflow). Trabajar en espacio logarítmico convierte multiplicaciones en sumas, evitando el problema.

**Analogía de la vida diaria:** Es como intentar pesar una gota de agua en una báscula de baño: el resultado es cero porque es demasiado pequeño. Pero si usas una báscula de joyería (espacio logarítmico), puedes medirla con precisión.

### Consecuentes Sugeno

**Concepto técnico:** En un sistema Tipo Sugeno, cada regla tiene una consecuencia numérica directa (un puntaje por cultivo) en lugar de una etiqueta difusa.

**Analogía de la vida diaria:** Un jurado donde cada regla da una calificación del 0 al 10 a cada cultivo, y al final se promedian las calificaciones según qué tanto aplicaba cada regla.

---

## Bloque 4: Algoritmos Genéticos y Evaluación

### Cromosoma

**Concepto técnico:** La lista completa de genes que representa un diseño del sistema ANFIS: hiperparámetros, geometría de campanas y máscara de reglas.

**Analogía de la vida diaria:** Una receta completa que incluye el fuego y el tiempo (hiperparámetros), las cantidades de cada ingrediente (geometría MF) y qué ingredientes dejar fuera (máscara de reglas).

### Gen

**Concepto técnico:** Cada número o interruptor individual dentro del cromosoma.

**Analogía de la vida diaria:** Cada ingrediente o instrucción dentro de la receta. Por ejemplo, "tasa de aprendizaje" es un gen; "interruptor de regla #45" es otro gen.

### Elitismo

**Concepto técnico:** Conservar a los 2 mejores individuos de cada generación intactos para la siguiente, para que el mejor resultado nunca se pierda.

**Analogía de la vida diaria:** En un concurso de semillas, guardas las 2 mazorcas más grandes sin tocarlas, para asegurarte de que sus genes pasen a la próxima cosecha.

### Mutación adaptativa

**Concepto técnico:** Cambios aleatorios en algunos genes de los descendientes. La tasa empieza en 25% y baja a 5% al final de la evolución.

**Analogía de la vida diaria:** Al principio pruebas cambios grandes en la receta (cambiar el tipo de harina). Al final haces ajustes finos (añadir un poco más de sal).

### Reparación de cromosoma

**Concepto técnico:** Corregir valores absurdos antes de evaluar: ordenar centros de menor a mayor, respetar límites físicos, asegurar al menos una regla activa.

**Analogía de la vida diaria:** Si una receta dice "hornear a -5 grados", la reparamos a "hornear a 180 grados" porque -5 no tiene sentido físico. Si una regla dice "usar 0 ingredientes", la reparamos para que use al menos uno.

### Poda de reglas

**Concepto técnico:** Apagar reglas innecesarias mediante interruptores 0/1 en el cromosoma, sin cambiar el tamaño del cromosoma.

**Analogía de la vida diaria:** Un menú de restaurante con 50 platos. El chef se da cuenta de que 30 nunca se piden y los quita del menú, dejando solo los 20 que realmente se venden. El menú sigue siendo un menú, pero más corto y fácil de leer.

### Frente de Pareto

**Concepto técnico:** La línea que muestra el mejor equilibrio posible entre acertar mucho (Macro F1) y usar pocas reglas. Los puntos en la línea no son dominados por ningún otro punto.

**Analogía de la vida diaria:** Elegir un coche equilibrando precio y consumo de gasolina. Buscas el punto dulce donde no pagas de más ni pierdes calidad. Los coches en el frente de Pareto son los que no hay otro que sea a la vez más barato y más eficiente.

### SHAP

**Concepto técnico:** Técnica que se ejecuta después de entrenar un modelo de caja negra para estimar cuán importante fue cada variable en sus decisiones.

**Analogía de la vida diaria:** Probar a quitarle un ingrediente a la vez a un guiso para descubrir cuál era el que le daba el sabor principal.

### Permutation Importance

**Concepto técnico:** Técnica de auditoría que mezcla aleatoriamente una variable y mide cuánto cae el desempeño del modelo. Si al mezclar "N" el Accuracy cae mucho, entonces N es importante.

**Analogía de la vida diaria:** Mezclar las cartas de una baraja y ver si el truco de magia sigue funcionando. Si deja de funcionar al mezclar una carta en particular, esa carta era clave.

---

## Bloque 5: Auditoría y resultados del Avance 2

### Ruido de muestreo en muestras pequeñas

**Concepto técnico:** Cuando un conjunto de datos es pequeño, el promedio de sus resultados puede moverse mucho por azar, sin que haya un cambio real en la calidad del modelo.

**Analogía de la vida diaria:** Lanzar una moneda 20 veces puede dar 12 caras y 8 cruces solo por azar, aunque la moneda sea justa. Con 1000 lanzamientos el resultado se acerca más al 50-50.

**Por qué aplica:** Cada cultivo tiene solo 20 muestras en Validation y 20 en Test. Unos pocos casos difíciles concentrados por azar en Validation mueven el Macro F1 global sin que exista un problema real.

---

### Brecha de generalización (Train vs. Validation)

**Concepto técnico:** La diferencia entre el desempeño del modelo en los datos de entrenamiento y en los datos de validación. Una brecha grande indica que el modelo memorizó el entrenamiento en lugar de aprender patrones generales (sobreajuste).

**Analogía de la vida diaria:** Un estudiante que saca 100 en los exámenes de práctica (que ya vio) pero solo 70 en el examen oficial (preguntas nuevas). La brecha de 30 puntos indica que memorizó en lugar de entender.

**Por qué aplica:** El Sistema C de ANFIS tiene una brecha de 3.71 puntos entre Train y Validation, la mayor de los tres sistemas, lo cual confirma sobreajuste.

---

### Cultivos hermanos (solapamiento físico)

**Concepto técnico:** Errores del modelo que ocurren entre cultivos con necesidades de suelo y clima casi idénticas, en lugar de errores al azar entre clases distintas.

**Analogía de la vida diaria:** Confundir dos gemelos idénticos es más comprensible que confundir a un adulto con un bebé.

**Por qué aplica:** Los 7 errores de ANFIS B en Test ocurren entre cultivos parecidos: `rice` confundido con `jute`, `watermelon` con `muskmelon`, y legumbres (`mothbeans` con `blackgram` y `lentil`) entre sí.

---

### Prueba de equivalencia en frío (ANFIS sin entrenar vs. FIS Puro)

**Concepto técnico:** Evaluar una instancia de ANFIS antes de cualquier entrenamiento y comparar sus predicciones con las del FIS Puro. Si coinciden, la arquitectura está bien construida y cualquier mejora posterior se atribuye únicamente al aprendizaje, no a una distorsión del código.

**Analogía de la vida diaria:** Construir un reloj de pared y comprobar que marca la hora correcta antes de ponerle pilas. Si ya marca bien sin pilas, el mecanismo está bien armado.

**Por qué aplica:** En el Avance 2, ANFIS sin entrenar replica al FIS Puro con una diferencia máxima de puntajes de 0.0000003 en Test, demostrando que la arquitectura es correcta.

---

Este documento completa las analogías del proyecto. El siguiente documento (`09_metodologia_y_procedimiento.md`) explica cómo se diseñó y construyó el proyecto con enfoque de ingeniería modular.
