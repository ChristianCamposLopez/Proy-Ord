# 13. Origen de las reglas difusas: K-Means paso a paso

Este documento explica **de dónde salen exactamente** las reglas `SI ... ENTONCES ...` de los sistemas difusos y qué características tienen. No se escriben a mano: se generan con **K-Means por cultivo** sobre el conjunto de Train. El clustering vive en `cluster_crop_centroids` (`src/fis_sugeno.py`), la extracción de centroides y las figuras en el módulo `src/kmeans_rules.py`, y el mismo proceso se reproduce en la sección **3.0** del cuaderno `02_avance2_mlp_fis_anfis.ipynb`.

---

## 1. La idea en una frase

Para cada cultivo se buscan `K` prototipos representativos de sus parcelas. Cada prototipo se traduce al término lingüístico más cercano de cada variable y se convierte en una regla cuyo consecuente es ese cultivo.

**Analogía:** es como agrupar las fotos de un mismo cultivo en `K` montones por similitud de suelo y clima. Luego, para cada montón, se describe su "perfil típico" con palabras: `N es Bajo`, `Humedad es Alta`, etc. Ese perfil es la regla.

---

## 2. Algoritmo exacto

### Paso 1 — Separar por cultivo

Se toman solo las parcelas de **Train** del cultivo `c`. En esta partición hay **60 muestras por cultivo** (22 cultivos × 60 = 1,320 filas de Train).

**¿Por qué 60?** El dataset original tiene 2,200 parcelas: 100 por cada uno de los 22 cultivos. La partición estratificada 60/20/20 asigna 60 a Train, 20 a Validation y 20 a Test por cultivo. Por eso K-Means ve exactamente 60 parcelas de café, 60 de arroz, etc. El 60 no es un número mágico: es el 60 % de las 100 parcelas disponibles.

### Paso 2 — Normalizar por el universo `U`

Cada variable se divide por su rango físico para que todas pesen igual:

```
x_norm = (x - U_min) / (U_max - U_min)
```

Sin esto, `rainfall` (0–300 mm) dominaría sobre `ph` (3.5–10) solo por tener números más grandes.

### Paso 3 — K-Means con `K` clústeres

Se agrupan las 60 parcelas normalizadas en `K` grupos:

```python
km = KMeans(n_clusters=K, n_init=10, random_state=SEED + cls)
km.fit(X_cls_norm)
```

- `K` = número de términos del sistema: 3 (A), 5 (B) o 7 (C).
- `n_init=10` repite la inicialización 10 veces y conserva la mejor.
- `random_state = SEED + clase` hace reproducible cada cultivo.

Cada centroide `μ_k` es un prototipo del cultivo en el espacio normalizado. Se devuelve a unidades físicas:

```
centroide_fisico = U_min + μ_k · (U_max - U_min)
```

**Las cifras del centroide no son métricas de calidad.** `N=108`, `P=31`, `Humedad=66`, etc. son los valores físicos promedio del prototipo, no Accuracy ni F1. La calidad del modelo se mide aparte, con Accuracy y Macro F1.

### Paso 4 — Traducir el centroide a términos lingüísticos

Para cada variable `i` se busca el centro de campana `c_ij` más cercano al valor del centroide:

```
termino_i = argmin_j | c_ij - centroide_fisico_i |
```

Ese índice `j` es el término lingüístico (`Muy Bajo`, `Bajo`, `Medio`, `Alto`, `Muy Alto` en el Sistema B).

### Paso 5 — Construir la regla

El vector de 7 términos forma el antecedente y el cultivo es el consecuente:

```
SI N es Medio Y P es Bajo Y K es Bajo Y Temperatura es Medio
   Y Humedad es Alto Y pH es Medio Y Precipitación es Bajo
ENTONCES coffee
```

Con 22 cultivos y `K` términos se generan exactamente `22 × K` reglas:

| Sistema | Términos `K` | Reglas | Patrones únicos | Duplicadas |
|---|---:|---:|---:|---:|
| A | 3 | 66 | 28 | 57.6 % |
| B | 5 | 110 | 86 | 21.8 % |
| C | 7 | 154 | 128 | 16.9 % |

**Por qué hay duplicadas:** dos o más clústeres del mismo cultivo pueden caer en el mismo término para las 7 variables. Entonces producen el mismo antecedente y la misma conclusión. No es un error: es redundancia que el algoritmo genético puede podar. El Sistema A tiene más duplicados porque solo tiene 3 términos y menos combinaciones posibles.

---

## 3. Figuras del cuaderno

Las **22 figuras por cultivo**, las dos vistas generales (K-Means y reglas), las dos figuras globales (base de reglas y frecuencia de términos) y la tabla de centroides se generan en la sección **3.0** y se guardan en `figures/avance2/` y `results/`.

### 3.1 Una figura independiente por cultivo

Hay una figura por cada uno de los 22 cultivos, con el patrón:

`figures/avance2/avance2_fis_kmeans_<cultivo>.png`

Además, `figures/avance2/avance2_fis_kmeans_all_crops.png` reúne la proyección K-Means de los 22 cultivos en una sola imagen para compararlos de un golpe. Es la única figura de K-Means que se muestra dentro del cuaderno; las 22 individuales se generan en código.

`figures/avance2/avance2_fis_kmeans_rules_all_crops.png` es la vista complementaria: en lugar de la dispersión, muestra una rejilla con la tabla de términos de cada cultivo, coloreada por término lingüístico. Sirve para leer de un golpe **todas las reglas de los 22 cultivos**.

Cada cultivo tiene su propia figura con dos paneles:

- **Izquierda:** dispersión PCA de las 60 parcelas de Train, coloreadas por el clúster que les asignó K-Means; cada ★ marca el centroide proyectado.
- **Derecha:** tabla de términos.
  - **Filas (`C1`–`C5`):** cada fila es un centroide y genera una regla.
  - **Columnas:** las 7 variables agronómicas.
  - **Celdas:** el término lingüístico que le corresponde a ese centroide en esa variable.

La dispersión es una proyección 2D de las 7 variables, así que los clústeres pueden solaparse visualmente; el agrupamiento real ocurre en 7 dimensiones. Los valores físicos de cada centroide están en `results/avance2_fis_centroids_B.csv`.

Así cada cultivo se lee de forma aislada y corresponde a las reglas de ese cultivo; las dos vistas generales sirven para comparar los 22 agrupamientos y las reglas de un golpe.

**¿Qué son `C1`–`C5`?** Son los **5 centroides** —también llamados clústeres o prototipos— que K-Means encontró dentro de las 60 parcelas de ese cultivo. No son cultivos ni muestras: son los 5 “perfiles típicos” de café, arroz, etc. El número es solo un identificador; `C1` no es mejor que `C5`. Cada centroide genera una regla con el mismo consecuente (el cultivo), pero con antecedentes distintos.

### 3.2 Cómo se lee la tabla de cada cultivo

En `coffee`, por ejemplo, el panel izquierdo muestra sus 60 parcelas de Train agrupadas en 5 colores y los 5 centroides como ★; el panel derecho traduce esos centroides a términos. El valor físico que respalda cada término está en el CSV: `C1` tiene `N=Alto (108 kg/ha)`, `P=Bajo (31)`, `K=Bajo (30)`, `Temperatura=Medio (25)`, `Humedad=Medio (66)`, `pH=Medio (7)` y `Precipitación=Medio (174)`. Esa fila genera la regla `R1`.

En `coffee`, `C1` y `C4` producen la misma regla, y `C2` y `C5` también; solo `C3` cambia `N` a `Medio`. Por eso `coffee` tiene 3 reglas únicas de 5.

### 3.3 Base completa de reglas

`figures/avance2/avance2_fis_rule_base.png`

Heatmap de las **110 reglas del Sistema B** (filas) × 7 variables (columnas). Cada fila es una regla; el color es el término lingüístico. Las líneas blancas separan los bloques de 5 reglas de cada cultivo.

Sirve para ver de un golpe:

- qué términos usa cada cultivo;
- que hay 5 reglas por cultivo;
- que muchas reglas comparten términos (por eso hay duplicados);
- que ciertas variables se concentran en pocos términos.

### 3.4 Frecuencia de términos

`figures/avance2/avance2_fis_rule_terms.png`

Siete gráficos de barras, uno por variable, con cuántas de las 110 reglas usan cada término.

| Variable | Término más frecuente | Reglas | Porcentaje |
|---|---|---:|---:|
| N | Bajo | 44 | 40 % |
| P | Bajo | 46 | 42 % |
| K | Muy Bajo | 51 | 46 % |
| Temperatura | Medio | 79 | 72 % |
| Humedad | Alto | 37 | 34 % |
| pH | Medio | 77 | 70 % |
| Precipitación | Bajo | 58 | 53 % |

**Lectura agronómica:** el dataset está muy concentrado. La temperatura y el pH casi siempre caen en `Medio`, y el potasio se mueve entre `Muy Bajo` y `Bajo`. Eso explica por qué el sistema difuso necesita sobre todo distinguir cultivos por humedad, precipitación y nutrientes, no por temperatura o pH.

### 3.5 Tabla completa de centroides

`results/avance2_fis_centroids_B.csv`

Una fila por regla (**110 filas**), con:

- `cultivo` y `grupo` (`C1`–`C5`);
- los 7 valores físicos del centroide;
- el término lingüístico asignado a cada variable (`termino_N`, `termino_P`, …);
- la regla completa en texto (`regla`).

Es la forma más directa de revisar **todos** los centroides, no solo los cuatro cultivos de las figuras. Las 110 filas contienen 86 reglas únicas: las 24 restantes son duplicados por clústeres que caen en los mismos términos.

---

## 4. Relación con las funciones de membresía

Las reglas se generan con las **campanas iniciales uniformes** de `build_uniform_mfs`:

- centros equidistantes dentro de `U`;
- ancho inicial `σ = (U_max - U_min) / (2K)`.

Después:

- **FIS Puro:** conserva esas campanas y solo usa las reglas.
- **ANFIS sin GA:** ajusta centros y anchos con Adam durante 30 épocas.
- **ANFIS + PyGAD:** puede mover centros y anchos, y además apaga reglas con la máscara binaria.

Por eso el origen de la regla es K-Means, pero la geometría final de las campanas puede cambiar según el modelo.

---

## 5. Cómo reproducirlo

En el cuaderno, la sección 3.0 ejecuta todo y guarda las figuras. El código mínimo es:

```python
from src.fis_sugeno import build_uniform_mfs, generate_rules_by_clustering
from src.data_loader import load_data

X_tr, y_tr, _, _, _, _, le, _ = load_data(scale=False)
centers, sigmas = build_uniform_mfs(num_terms=5)
antecedentes, clases_regla = generate_rules_by_clustering(
    X_tr, y_tr, num_terms=5, centers=centers, num_classes=22, seed=42
)
print(antecedentes.shape)  # (110, 7)
print(clases_regla.shape)  # (110,)
```

Cada fila de `antecedentes` tiene 7 índices de término (0 a 4). Cada posición de `clases_regla` indica el cultivo consecuente.

---

## 6. Limitaciones y notas críticas

| Limitación | Efecto | Mitigación |
|---|---|---|
| K-Means asume grupos esféricos | Puede partir grupos alargados | `n_init=10` y varios términos; es una aproximación interpretable |
| Varios clústeres producen el mismo antecedente | Reglas duplicadas | El GA puede podarlas; se reporta el conteo de patrones únicos |
| Los términos son ejes independientes | No captura interacciones explícitas | Las reglas combinan las 7 variables con `Y` |
| Depende de la partición Train | Otra partición puede cambiar los centroides | Semilla fija y partición 60/20/20 documentada |
| K-Means no optimiza F1 | Las reglas iniciales no son las mejores posibles | ANFIS ajusta y PyGAD poda y mueve la geometría |

---

## 7. Artefactos relacionados

| Archivo | Contenido |
|---|---|
| `figures/avance2/avance2_fis_kmeans_<cultivo>.png` | Dispersión PCA de K-Means (parcelas + centroides) y tabla 5×7 de términos (22 archivos, uno por cultivo) |
| `figures/avance2/avance2_fis_kmeans_all_crops.png` | Vista general: proyección K-Means de los 22 cultivos en una sola imagen |
| `figures/avance2/avance2_fis_kmeans_rules_all_crops.png` | Vista general: matriz de términos (reglas) de los 22 cultivos |
| `figures/avance2/avance2_fis_rule_base.png` | Base completa de 110 reglas del Sistema B |
| `figures/avance2/avance2_fis_rule_terms.png` | Frecuencia de términos por variable |
| `results/avance2_fis_centroids_B.csv` | 110 centroides con valores físicos, términos y regla completa |
| `figures/avance2/avance2_fis_mfs_sys_{A,B,C}.png` | Campanas iniciales de cada sistema |
| `results/avance2_fis_metrics.csv` | Métricas de los FIS Puro |
| `results/avance2_extracted_rules_B.txt` | Reglas legibles después de la poda del GA |
| `src/fis_sugeno.py` | Implementación de `generate_rules_by_clustering` |

---

Este documento complementa `docs/03_introduccion_algoritmos_geneticos.md` (cómo se podan las reglas) y `docs/05_glosario_parametros.md` (cómo se cuentan los parámetros).
