# 01. Introduccion al Aprendizaje Automático y las Redes Neuronales

Este documento explica desde cero los conceptos de aprendizaje automático, los modelos clásicos de referencia, la red neuronal MLP y la division de datos del proyecto. No se asume ningun conocimiento previo de programacion, matematicas ni Inteligencia Artificial.

---

## 1. Que es el Aprendizaje Automático y que problema resuelve este proyecto

### 1.1 Programar reglas fijas versus enseñar con ejemplos

Imagina que quieres decirle a una computadora cual de 22 cultivos (arroz, cafe, maiz, manzana, garbanzo, entre otros) crecera mejor en una parcela.

La forma tradicional de programar seria escribir reglas fijas a mano, por ejemplo:

```
SI Nitrogeno mayor a 80 AND Humedad mayor a 70 ENTONCES Arroz
SI Temperatura menor a 15 ENTONCES Manzana
```

Este enfoque falla porque la agricultura no tiene bordes netos. Un cultivo puede crecer bien con humedad del 68 por ciento o del 72 por ciento, y escribir todas las combinaciones posibles a mano es imposible.

El Aprendizaje Automático (Machine Learning, ML) resuelve esto de otra manera: en lugar de escribir reglas, le mostramos a la computadora 2,200 parcelas reales ya clasificadas. Cada parcela tiene 7 mediciones de suelo y clima y el cultivo que efectivamente crecio ahi. La computadora aprende sola patrones a partir de esos ejemplos.

### 1.2 El dataset del proyecto

El archivo de entrada es `data/Crop_recommendation.csv`. Contiene:

- 2,200 filas (una por parcela real).
- 7 columnas de entrada (variables o features): Nitrogeno (N), Fosforo (P), Potasio (K), Temperatura, Humedad, pH y Lluvia.
- 1 columna de salida (variable objetivo o target): el nombre del cultivo, entre 22 opciones.
- Cada cultivo tiene exactamente 100 muestras (las clases estan balanceadas).
- No hay valores vacios ni filas duplicadas.

### 1.3 Las 7 variables de entrada

| Variable | Que mide | Unidad fisica |
|----------|----------|---------------|
| N | Nitrogeno del suelo | kg/ha |
| P | Fosforo del suelo | kg/ha |
| K | Potasio del suelo | kg/ha |
| temperature | Temperatura del aire | grados Celsius |
| humidity | Humedad relativa del aire | porcentaje |
| ph | Acidez o alcalinidad del suelo | pH (sin unidad) |
| rainfall | Lluvia acumulada | milimetros |

Estas 7 variables son las "entradas" que el modelo recibe para decidir el cultivo.

---

## 2. Como funciona cada modelo clasico del Bloque 1

Antes de construir el sistema hibrido, el proyecto compara contra modelos clasicos (linea de base o baselines). Estos sirven como referencia de cuanto aciertan metodos convencionales sin logica difusa ni evolucion genetica.

### 2.1 Regresion Logistica

**Que es:** Es un modelo que aprende a separar opciones trazando fronteras lineales entre las variables de entrada. A pesar de su nombre, se usa para clasificar (decidir entre opciones), no para predecir numeros continuos.

**Entrada:** Los 7 valores de la parcela.
**Proceso:** Combina las 7 variables con pesos aprendidos y aplica una funcion que convierte el resultado en una probabilidad entre 0 y 1 para cada cultivo.
**Salida:** El cultivo con mayor probabilidad.
**Por que existe:** Es el modelo mas simple de referencia. Sirve para saber si los modelos mas complejos realmente mejoran algo o si una linea recta ya basta.

### 2.2 k-NN (k Nearest Neighbors)

**Que es:** Es un modelo que, para predecir el cultivo de una parcela nueva, busca las k parcelas mas parecidas de su historia de entrenamiento y elige el cultivo mas frecuente entre esas vecinas.

**Entrada:** Los 7 valores de la parcela nueva.
**Proceso:** Calcula la distancia entre la parcela nueva y todas las parcelas de entrenamiento, selecciona las k mas cercanas y vota.
**Salida:** El cultivo mas votado entre las vecinas.
**Por que existe:** No aprende una formula; solo recuerda ejemplos. Es intuitivo pero lento al predecir porque compara contra todo el historial.

### 2.3 SVM (Support Vector Machine)

**Que es:** Es un modelo que busca la frontera mas amplia posible que separe bien a los distintos cultivos en el espacio de las 7 variables.

**Entrada:** Los 7 valores de la parcela.
**Proceso:** Encuentra una superficie de separacion que deje el mayor margen libre entre cultivos distintos.
**Salida:** El lado de la frontera donde cae la parcela nueva.
**Por que existe:** Funciona bien cuando las clases se separan con fronteras claras, pero no explica sus decisiones con reglas humanas.

### 2.4 Arbol de Decisión (34 hojas)

**Que es:** Es un modelo que hace una serie de preguntas de si o no en cascada. Cada pregunta divide los datos en dos ramas hasta llegar a una decision final.

**Entrada:** Los 7 valores de la parcela.
**Proceso:** En el nodo raiz pregunta por la variable que mejor separa los cultivos. Según la respuesta, baja por una rama y hace otra pregunta, y asi sucesivamente hasta llegar a una hoja que dice el cultivo.
**Salida:** El cultivo escrito en la hoja final.
**Por que existe:** Es muy interpretable porque se puede leer como un cuestionario. En este proyecto el arbol de referencia tiene **34 hojas**, lo que sirve como cota de complejidad: un modelo mas complejo que 34 hojas ya esta empezando a memorizar en lugar de generalizar.

**Pregunta de reflexion:** ¿Por que limitarse a 34 hojas? Porque un arbol con 500 hojas podria acertar en las parcelas de entrenamiento pero fallar en parcelas nuevas (eso se llama sobreajuste o overfitting).

### 2.5 Random Forest

**Que es:** Es un conjunto de muchos arboles de decision (en este proyecto se usan varios cientos) que votan entre si. Cada arbol se entrena con una parte diferente de los datos y las columnas.

**Entrada:** Los 7 valores de la parcela.
**Proceso:** Cada arbol vota un cultivo. El cultivo con mas votos gana.
**Salida:** El cultivo mas votado.
**Por que existe:** Al promediar muchos arboles, se reducen los errores individuales y se obtiene una precision muy alta (en este proyecto F1 de 0.9977 en Test), pero se pierde interpretabilidad: no se puede leer una sola regla clara porque hay cientos de arboles votando.

**Pregunta de reflexion:** Si Random Forest acierta casi siempre, ¿para que complicarse con un sistema hibrido difuso? La respuesta esta en la interpretabilidad: Random Forest no puede decirle al agricultor "si el nitrogeno es alto y la humedad es alta entonces planta arroz". Solo dice "arroz" sin explicar por que.

---

## 3. Que es una Red Neuronal Artificial (ANN / MLP)

### 3.1 La neurona artificial

Una neurona artificial es una unidad de calculo muy simple. Recibe varios numeros de entrada, los multiplica cada uno por un peso (un numero que indica cuanto importa esa entrada), les suma una bias (un numero de ajuste) y pasa el resultado por una funcion de activacion que decide si "se dispara" o no.

**Analogia de la vida diaria:** Imagina un comite de 7 asesores. Cada asesor te da un opinion sobre una variable del suelo (nitrogeno, temperatura, etc.). Tu no escuchas a todos por igual: le das mas importancia al asesor del nitrogeno y menos al del pH. Sumas todas las opiniones ponderadas y decides si siembra o no.

### 3.2 El MLP (Perceptron Multicapa)

El MLP del proyecto, definido en `src/mlp_standalone.py` como la clase `CropMLP`, tiene esta arquitectura:

```
Entrada (7 variables) 
    → Dense(64, ReLU) → Dropout(0.2) → Dense(32, ReLU) → Dense(22, Softmax) → Salida (22 cultivos)
```

**Capa 1 (Dense 64, ReLU):** Recibe los 7 valores de entrada y los transforma en 64 numeros intermedios usando la funcion ReLU (que deja los positivos tal cual y pone los negativos en cero).
**Capa 2 (Dropout 0.2):** Durante el entrenamiento, apaga aleatoriamente el 20 por ciento de las neuronas para obligar a la red a no depender de una sola via y evitar que memorice los datos de entrenamiento.
**Capa 3 (Dense 32, ReLU):** Transforma los 64 numeros en 32 numeros intermedios.
**Capa 4 (Dense 22):** Produce un puntaje por cada uno de los 22 cultivos (estos puntajes se llaman logits).
**Salida (Softmax):** Convierte los 22 puntajes en probabilidades que suman 100 por ciento. El cultivo con mayor probabilidad es la prediccion.

**Entrada:** Los 7 valores de la parcela (escalados entre 0 y 1).
**Proceso:** Pasa los datos por las 4 capas, multiplicando por pesos aprendidos.
**Salida:** Una probabilidad para cada uno de los 22 cultivos.
**Por que existe:** Es la linea de base de red neuronal independiente. Sirve para comparar cuánto gana o pierde el sistema hibrido ANFIS+GA respecto a una red neuronal pura sin logica difusa.

### 3.3 Componentes clave del entrenamiento

| Concepto | Que es en palabras simples | Valor en este proyecto |
|----------|---------------------------|------------------------|
| Peso | Numero que indica cuan importante es una entrada para una neurona | Aprendido automaticamente por el modelo |
| Optimizador Adam | Algoritmo que ajusta los pesos poco a poco para reducir el error | `torch.optim.Adam` |
| Funcion de perdida CrossEntropyLoss | Mide que tan lejos estan las predicciones del cultivo real | `nn.CrossEntropyLoss()` |
| Tasa de aprendizaje (lr) | Que tan grande es cada paso de ajuste de los pesos | 0.001 (1e-3) |
| Epocha | Una pasada completa por todos los datos de entrenamiento | 30 epochas |
| Batch size | Cuantas parcelas se procesan a la vez antes de ajustar pesos | 32 |
| Dropout | Apaga aleatoriamente neuronas durante el entrenamiento para evitar memorizar | 0.2 (20 por ciento) |

**Entrenamiento:** La red hace una prediccion, compara con el cultivo real usando CrossEntropyLoss, calcula el error y el optimizador Adam ajusta los pesos para reducir ese error. Esto se repite 30 veces (30 epochas) sobre los 1,320 datos de entrenamiento.

### 3.4 El problema de la caja negra

El MLP acierta mucho (Accuracy de 0.9591 y Macro F1 de 0.9587 en Test), pero es una **caja negra**: no puede explicar por que eligio un cultivo en particular. Los pesos son millones de numeros sin significado humano.

Para intentar entenderlo, el proyecto usa **SHAP** (SHapley Additive exPlanations), una tecnica que se ejecuta despues de entrenar para estimar que tan importante fue cada variable en las decisiones del modelo.

**Resultado SHAP del MLP (orden de importancia):**
1. P (Fosforo): 2.70
2. N (Nitrogeno): 2.52
3. humidity (Humedad): 2.31
4. rainfall (Lluvia): 1.99
5. K (Potasio): 1.36
6. temperature (Temperatura): 0.45
7. ph: 0.21

Esto significa que el MLP depende mucho mas del fosforo, el nitrogeno y la humedad que del pH o la temperatura. Pero esto es una estimacion externa, no una regla legible del modelo mismo.

**Pregunta de reflexion:** Si un modelo acierta el 96 por ciento pero no sabe explicar por que, ¿es suficiente para que un agricultor confíe en su recomendacion?

---

## 4. El dataset y la division 60 / 20 / 20 (Train / Validation / Test)

### 4.1 Por que dividir los datos

Si entrenas y evaluas con los mismos datos, el modelo puede simplemente memorizarlos y parecer perfecto, pero fallar con datos nuevos. Para evitar eso, se separan los 2,200 registros en tres grupos:

- **Train (60 por ciento, 1,320 parcelas):** Se usa para entrenar el modelo. Ajusta los pesos de la red neuronal y las reglas difusas.
- **Validation (20 por ciento, 440 parcelas):** Se usa durante el desarrollo para ajustar hiperparametros y decidir el mejor modelo. En el optimizador genetico PyGAD, este es el unico conjunto permitido para calcular el fitness.
- **Test (20 por ciento, 440 parcelas):** Se guarda bajo llave y solo se usa una vez, al final, para reportar el resultado final. **Nunca se toca durante el entrenamiento ni la evolucion genetica.**

**Analogia de la vida diaria:** Estudias con tus apuntes (Train), haces examenes de practica con solucion (Validation) y presentas el examen oficial sin haber visto las preguntas antes (Test).

### 4.2 Particion estratificada y semilla fija

La division es **estratificada**, lo que significa que cada uno de los 22 cultivos aparece proporcionadamente en Train, Validation y Test (aproximadamente 60, 20 y 20 muestras por cultivo en cada conjunto). Se usa una **semilla fija (SEED = 42)** para que la division sea siempre la misma y los resultados sean reproducibles.

### 4.3 Escalado (normalizacion) y fuga de datos

Hay dos formas de tratar las 7 variables segun el modelo:

**Para FIS y ANFIS:** Se usan las unidades físicas reales (kg/ha, °C, %, pH, mm) tal cual están en el universo de discurso U. Esto es esencial para que las reglas sigan siendo legibles (por ejemplo, "N es Alto" sigue teniendo sentido en kg/ha).

**Para MLP y modelos clásicos (Regresión Logística, k-NN, SVM, Árbol, Random Forest):** Se aplica `MinMaxScaler`, que comprime todas las variables al rango [0, 1]. El escalador se **ajusta solo sobre Train** y luego se aplica igual a Validation y Test.

**Entrada:** Datos crudos de Train, Validation y Test.
**Proceso:** Se calculan el minimo y el maximo de cada variable solo en Train. Luego cada valor se transforma como (valor - min) / (max - min).
**Salida:** Datos en el rango [0, 1] para modelos que los necesitan.
**Por que existe:** Las redes neuronales aprenden mejor cuando todas las entradas estan en una escala similar. Sin embargo, escalar destruiría la interpretabilidad de ANFIS, por eso FIS y ANFIS no lo usan.

### 4.4 Fuga de datos (data leakage)

La fuga de datos ocurre cuando informacion del conjunto Test (o Validation) se filtra accidentalmente al entrenamiento, haciendo que el resultado parezca mejor de lo que realmente es. Ejemplos de fuga:

- Calcular el minimo y maximo del escalador usando Test junto con Train.
- Usar Test para elegir el mejor hiperparametro durante el entrenamiento.
- Dejar que el optimizador genetico calcule su fitness con datos de Test.

En este proyecto, Test es estrictamente prohibido durante el entrenamiento, la seleccion y la evolucion genetica. Solo se usa una vez al final, con el mejor modelo ya definido.

**Pregunta de reflexion:** ¿Que pasaría si el optimizador genetico pudiera "ver" Test durante la evolucion? Podría encontrar reglas que memorizan Test en lugar de generalizar, y el resultado final seria falso.

---

## 5. Como se mide el desempeño

### 5.1 Accuracy (Exactitud)

Es la proporcion de predicciones correctas sobre el total. Si de 440 parcelas de Test acierta 434, el Accuracy es 0.9864.

**Limitacion:** Si hay muchos mas cultivos de un tipo que de otro, un modelo que siempre predice el cultivo comun puede tener un Accuracy alto sin ser util. Como aquí las clases están balanceadas (100 muestras cada una), Accuracy es una metrica valida pero no suficiente por sí sola.

### 5.2 Precision y Recall

- **Precision:** De todos los cultivos que el modelo predijo como "Arroz", ¿cuantos eran realmente Arroz?
- **Recall:** De todos los cultivos que realmente eran Arroz, ¿cuantos logro predecir el modelo como "Arroz"?

Un modelo puede tener alta precision (cuando dice Arroz, casi siempre es Arroz) pero bajo recall (deja pasar muchos Arroz sin detectarlos), o viceversa.

### 5.3 Macro F1-Score

El F1-Score es el promedio armonico de Precision y Recall. El **Macro F1** calcula el F1 para cada uno de los 22 cultivos por separado y luego promedia esos 22 valores, dando el mismo peso a cada cultivo sin importar cuantas muestras tenga.

Es la metrica principal de este proyecto porque equilibra precision y recall y trata a todos los cultivos por igual.

### 5.4 Matriz de Confusión

Es una tabla de 22 x 22 donde las filas son los cultivos reales y las columnas son las predicciones. La diagonal muestra los aciertos y las casillas fuera de la diagonal muestran los errores (por ejemplo, predecir Maiz cuando realmente era Arroz).

Permite ver visualmente entre qué cultivos se confunde el modelo.

### 5.5 Permutation Importance

Es una tecnica de auditoría para modelos de caja negra. Consiste en mezclar aleatoriamente una variable de entrada y medir cuánto cae el desempeño del modelo. Si al mezclar "N" el Accuracy cae mucho, entonces N es importante.

**Analogia de la vida diaria:** Quitarle un ingrediente a la vez a un guiso para descubrir cuál le daba el sabor principal.

### 5.6 SHAP (SHapley Additive exPlanations)

SHAP mide la contribución de cada variable a la predicción de cada parcela individual. Al promediar los valores absolutos de SHAP sobre todo Test, se obtiene una importancia global por variable.

Ya se mostró arriba la tabla SHAP del MLP: P, N y humidity son las tres variables más importantes.

**Pregunta de reflexion:** SHAP y Permutation Importance se aplican después de entrenar. ¿Sustituyen la necesidad de un modelo interpretable por diseño, como el sistema difuso de este proyecto?

---

## 6. Resumen de métricas en Test (línea de base)

Estos son los valores reales obtenidos en este proyecto, para referencia:

| Modelo | Accuracy Test | Macro F1 Test | Parámetros | Inferencia (ms/muestra) |
|--------|--------------|--------------|------------|-------------------------|
| Árbol de Decisión (34 hojas) | 0.9864 | 0.9862 | - | 0.0004 |
| Random Forest | 0.9977 | 0.9977 | - | 0.1985 |
| MLP Standalone | 0.9591 | 0.9587 | 3,318 | 0.000383 |

El Árbol de Decisión con 34 hojas es la referencia de complejidad. Random Forest es el más preciso pero es una caja negra. El MLP es más simple que Random Forest pero sigue siendo una caja negra.

---

Este documento cubre los fundamentos de aprendizaje automático y redes neuronales. El siguiente documento (`02_introduccion_logica_difusa_y_anfis.md`) explica la lógica difusa y el sistema ANFIS.
