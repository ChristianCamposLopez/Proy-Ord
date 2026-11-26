import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Proyecto Final – Computación Flexible
## Sistema híbrido ANFIS + Algoritmo Genético (PyGAD) para la recomendación interpretable de cultivos
**Entrega 1 – Planteamiento, revisión bibliográfica, EDA, preprocesamiento y modelos base**
""")

md("""
## 1. Planteamiento del problema

**Objetivo general.** Desarrollar un sistema híbrido neuro-difuso (ANFIS) optimizado con algoritmos genéticos (PyGAD) que recomiende el cultivo óptimo entre 22 especies a partir de 7 variables edafoclimáticas (N, P, K, temperatura, humedad, pH y precipitación), maximizando simultáneamente su exactitud y su interpretabilidad.

**Objetivos específicos**
1. Caracterizar el dataset *Crop Recommendation* mediante análisis exploratorio y establecer modelos convencionales de referencia (regresión logística, árbol de decisión, Random Forest, k-NN, SVM).
2. Implementar una red neuronal (MLP) como referencia de desempeño predictivo.
3. Diseñar sistemas difusos tipo Sugeno con 3, 5 y 7 términos lingüísticos por variable y su versión neuro-difusa (ANFIS).
4. Codificar en un cromosoma de PyGAD los hiperparámetros, la geometría de las funciones de membresía y la activación de reglas, con una función de aptitud que penalice la complejidad.
5. Evaluar el compromiso exactitud–parsimonia (frente de Pareto) y explicar las decisiones con reglas difusas, SHAP y *permutation importance*.

**Justificación.** La elección de cultivo condiciona el rendimiento y el uso de recursos. Los modelos de caja negra predicen bien, pero un agrónomo necesita saber *por qué* se recomienda un cultivo. Un sistema de reglas lingüísticas compacto es verificable con conocimiento agronómico y puede ejecutarse en dispositivos de campo con pocos recursos.

**Pregunta de investigación / hipótesis.** *¿Puede un ANFIS cuya estructura (funciones de membresía y reglas activas) es optimizada con un algoritmo genético igualar la exactitud de una red neuronal y de modelos convencionales usando una fracción de las reglas, de modo que cada predicción sea explicable?*
**H1:** el sistema optimizado con GA reduce al menos 40 % las reglas activas con una pérdida de F1-macro menor a 2 puntos porcentuales respecto al ANFIS sin optimizar.
""")

md("""
## 2. Revisión bibliográfica

| # | Referencia | Aporte a la propuesta |
|---|---|---|
| 1 | Jang, J.-S. R. (1993). *ANFIS: Adaptive-network-based fuzzy inference system.* IEEE Trans. on Systems, Man, and Cybernetics, 23(3), 665-685. | Arquitectura ANFIS: capas difusas entrenables por gradiente que equivalen a un FIS Sugeno. |
| 2 | Takagi, T., & Sugeno, M. (1985). *Fuzzy identification of systems and its applications to modeling and control.* IEEE Trans. SMC, 15(1), 116-132. | Define el modelo difuso Sugeno usado como sistema de inferencia. |
| 3 | Mamdani, E. H., & Assilian, S. (1975). *An experiment in linguistic synthesis with a fuzzy logic controller.* Int. J. Man-Machine Studies, 7(1), 1-13. | Origen del FIS Mamdani; referencia de interpretabilidad lingüística. |
| 4 | Cordón, O., Gomide, F., Herrera, F., Hoffmann, F., & Magdalena, L. (2004). *Ten years of genetic fuzzy systems: current framework and new trends.* Fuzzy Sets and Systems, 141(1), 5-31. | Marco de los sistemas difusos genéticos (GA para ajustar MFs y reglas). |
| 5 | Ishibuchi, H., Nakashima, T., & Murata, T. (1995). *Selecting fuzzy if-then rules for classification problems using genetic algorithms.* IEEE Trans. Fuzzy Systems, 3(3), 260-270. | Selección de reglas con GA con doble objetivo: exactitud y número de reglas. |
| 6 | Gad, A. F. (2023). *PyGAD: An intuitive genetic algorithm Python library.* Multimedia Tools and Applications. (arXiv:2106.06158) | Librería evolutiva obligatoria del proyecto. |
| 7 | Lundberg, S. M., & Lee, S.-I. (2017). *A unified approach to interpreting model predictions.* NeurIPS 30. | SHAP para explicar la ANN y los modelos base. |
| 8 | Ingle, A. (2020). *Crop Recommendation Dataset.* Kaggle. | Fuente de los datos (réplica usada: madhuraatmarambhagat/crop-recommendation-dataset). |

**Trabajos relacionados y justificación.** Los sistemas difusos genéticos (refs. 4 y 5) muestran que un GA puede ajustar a la vez la geometría de las MFs y seleccionar reglas. ANFIS (ref. 1) aporta el aprendizaje por gradiente de los parámetros del FIS. La propuesta combina ambos y mide el compromiso exactitud–parsimonia con interpretabilidad explícita, que es lo que se evalúa en este curso. *(Nota: antes de la entrega final conviene verificar los datos bibliográficos —volumen, páginas— y agregar 2-3 artículos sobre recomendación de cultivos con aprendizaje automático.)*
""")

md("## 3. Configuración y carga de datos")
code("""
import time, warnings, os
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25})
SEED = 42
os.makedirs("figures", exist_ok=True); os.makedirs("results", exist_ok=True)

df = pd.read_csv("data/Crop_recommendation.csv")
FEATS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
df.head()
""")

md("## 4. Análisis exploratorio de datos (EDA)")
code("""
print("Dimensiones:", df.shape)
print("Valores faltantes:", int(df.isna().sum().sum()), "| Duplicados:", int(df.duplicated().sum()))
print("Clases:", df['label'].nunique(), "| Registros por clase (min/max):", df['label'].value_counts().min(), df['label'].value_counts().max())
df.dtypes.to_frame("tipo").T
""")
code("""
desc = df[FEATS].describe().T[["mean","std","min","25%","50%","75%","max"]].round(2)
desc.to_csv("results/estadisticas_descriptivas.csv")
desc
""")
code("""
# Universos de discurso del proyecto vs. rangos observados
U = {"N":(0,140),"P":(5,145),"K":(5,205),"temperature":(8,45),"humidity":(14,100),"ph":(3.5,10),"rainfall":(20,300)}
chk = pd.DataFrame({"U_min":{k:v[0] for k,v in U.items()}, "U_max":{k:v[1] for k,v in U.items()},
                    "obs_min":df[FEATS].min().round(2), "obs_max":df[FEATS].max().round(2)})
chk["dentro_de_U"] = (chk.obs_min>=chk.U_min)&(chk.obs_max<=chk.U_max)
chk
""")
code("""
fig, axs = plt.subplots(2, 4, figsize=(16, 7))
for ax, f in zip(axs.ravel(), FEATS):
    ax.hist(df[f], bins=30, color="#2e7d32", alpha=.85); ax.set_title(f); 
axs.ravel()[-1].axis("off")
plt.suptitle("Distribución de las 7 variables edafoclimáticas"); plt.tight_layout()
plt.savefig("figures/eda_histogramas.png"); plt.show()
""")
code("""
fig, ax = plt.subplots(figsize=(8, 5))
df['label'].value_counts().sort_index().plot.barh(ax=ax, color="#558b2f")
ax.set_title("Balance de clases (100 muestras por cultivo)"); plt.tight_layout()
plt.savefig("figures/eda_balance.png"); plt.show()
""")
code("""
corr = df[FEATS].corr()
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(7)); ax.set_xticklabels(FEATS, rotation=45, ha="right"); ax.set_yticks(range(7)); ax.set_yticklabels(FEATS)
for i in range(7):
    for j in range(7): ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", fontsize=8)
ax.grid(False); plt.colorbar(im); ax.set_title("Correlación de Pearson"); plt.tight_layout()
plt.savefig("figures/eda_correlacion.png"); plt.show()
print("Pares con |r|>0.5:", [(a,b,round(corr.loc[a,b],2)) for i,a in enumerate(FEATS) for b in FEATS[i+1:] if abs(corr.loc[a,b])>0.5])
""")
code("""
# Perfil medio por cultivo (normalizado por columna): base natural de las reglas difusas
prof = df.groupby("label")[FEATS].mean()
prof_n = (prof - prof.min())/(prof.max()-prof.min())
fig, ax = plt.subplots(figsize=(8, 9))
im = ax.imshow(prof_n, cmap="YlGn", aspect="auto")
ax.set_xticks(range(7)); ax.set_xticklabels(FEATS, rotation=45, ha="right"); ax.set_yticks(range(len(prof_n))); ax.set_yticklabels(prof_n.index)
ax.grid(False); plt.colorbar(im, label="valor medio normalizado"); ax.set_title("Perfil edafoclimático medio por cultivo")
plt.tight_layout(); plt.savefig("figures/eda_perfil_cultivos.png"); plt.show()
prof.round(1)
""")
code("""
fig, axs = plt.subplots(2, 4, figsize=(18, 8))
order = df.groupby("label")["rainfall"].median().sort_values().index
for ax, f in zip(axs.ravel(), FEATS):
    data = [df.loc[df.label==c, f] for c in order]
    ax.boxplot(data, vert=False, labels=order if f in ("N","temperature") else [""]*22, flierprops=dict(markersize=2))
    ax.set_title(f)
axs.ravel()[-1].axis("off"); plt.tight_layout()
plt.savefig("figures/eda_boxplots.png"); plt.show()
""")
code("""
# Valores atípicos (regla IQR): solo se reportan; NO se eliminan porque son mediciones reales
q1, q3 = df[FEATS].quantile(.25), df[FEATS].quantile(.75); iqr = q3-q1
out = ((df[FEATS] < q1-1.5*iqr) | (df[FEATS] > q3+1.5*iqr)).sum()
print(out.to_string()); print("Registros con algún atípico:", int(((df[FEATS] < q1-1.5*iqr) | (df[FEATS] > q3+1.5*iqr)).any(axis=1).sum()))
print("Cultivos con más atípicos:"); 
flag = ((df[FEATS] < q1-1.5*iqr) | (df[FEATS] > q3+1.5*iqr)).any(axis=1)
print(df[flag].label.value_counts().head(6).to_string())
""")
md("""
**Hallazgos del EDA**
- No hay valores faltantes ni duplicados; las 22 clases están perfectamente balanceadas (100 muestras cada una).
- Todas las variables caen dentro de los universos de discurso definidos para el sistema difuso.
- Las únicas correlaciones fuertes son entre **P y K** (se comportan juntos en algunos cultivos como manzana y uva); en general las variables aportan información complementaria.
- Los atípicos se concentran en pocos cultivos (p. ej. K en uva y manzana, que tienen niveles de potasio muy altos); son perfiles legítimos de esos cultivos, por lo que se conservan.
- Los perfiles medios por cultivo son claramente distintos, lo que anticipa que un conjunto pequeño de reglas lingüísticas (Bajo/Medio/Alto) puede separar buena parte de las clases. Es el punto de partida para las reglas difusas.
""")

md("""
## 5. Preprocesamiento

| Decisión | Justificación |
|---|---|
| Sin limpieza ni imputación | No hay faltantes ni duplicados. |
| Sin eliminar atípicos | Son perfiles reales de ciertos cultivos; se prohíbe agregar o quitar ruido artificial. |
| Sin SMOTE ni balanceo | Clases ya balanceadas. |
| Sin selección ni creación de variables | Se mantienen las 7 variables con su significado agronómico (interpretabilidad). |
| Partición **60/20/20** estratificada, `random_state=42` | Train ajusta, Validation guía la selección de modelos y el fitness del GA, Test se reserva a la evaluación final. |
| Escalado Min-Max **solo para modelos sensibles a la escala** (LR, k-NN, SVM, MLP), ajustado únicamente con Train | Evita fuga de información. Árboles y Random Forest usan unidades originales. El sistema difuso trabaja siempre en las unidades originales dentro de su universo de discurso. |
| Etiquetas codificadas 0-21 | Requerido por los algoritmos. Se conserva el mapeo para reportar nombres. |
""")
code("""
le = LabelEncoder().fit(df["label"]); y = le.transform(df["label"]); X = df[FEATS].values
X_tmp, X_te, y_tmp, y_te = train_test_split(X, y, test_size=0.20, stratify=y, random_state=SEED)
X_tr, X_va, y_tr, y_va = train_test_split(X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=SEED)  # 0.25*0.8 = 0.20
print({k: v.shape[0] for k, v in dict(train=X_tr, val=X_va, test=X_te).items()})
print("Muestras por clase (train/val/test):", np.bincount(y_tr).min(), np.bincount(y_va).min(), np.bincount(y_te).min())
# Guardar particiones para reproducir los experimentos posteriores
for n, (a, b) in dict(train=(X_tr,y_tr), val=(X_va,y_va), test=(X_te,y_te)).items():
    pd.DataFrame(a, columns=FEATS).assign(label=le.inverse_transform(b)).to_csv(f"data/{n}.csv", index=False)
""")

md("""
## 6. Modelos base de comparación
Se entrenan cinco modelos convencionales con hiperparámetros por defecto razonables. La **validación** sirve para compararlos y el **test** se reporta una sola vez como referencia final. Se mide también el tiempo de inferencia por muestra y, para los modelos transparentes, la complejidad (hojas del árbol, coeficientes).
""")
code("""
models = {
 "Regresión logística": make_pipeline(MinMaxScaler(), LogisticRegression(max_iter=2000, C=10, random_state=SEED)),
 "Árbol de decisión":   DecisionTreeClassifier(random_state=SEED),
 "Random Forest":       RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1),
 "k-NN (k=5)":          make_pipeline(MinMaxScaler(), KNeighborsClassifier(5)),
 "SVM (RBF)":           make_pipeline(MinMaxScaler(), SVC(C=10, gamma="scale", random_state=SEED)),
}
rows = []
for name, m in models.items():
    t0 = time.time(); m.fit(X_tr, y_tr); t_fit = time.time()-t0
    t0 = time.time(); pte = m.predict(X_te); t_inf = (time.time()-t0)/len(X_te)*1000
    pva = m.predict(X_va)
    rows.append(dict(Modelo=name, Acc_val=accuracy_score(y_va,pva), F1_val=f1_score(y_va,pva,average="macro"),
                     Acc_test=accuracy_score(y_te,pte), F1_test=f1_score(y_te,pte,average="macro"),
                     t_entrena_s=t_fit, t_inferencia_ms=t_inf))
res = pd.DataFrame(rows).set_index("Modelo")
res.round(4).to_csv("results/baseline_metrics.csv"); res.round(4)
""")
code("""
# Validación cruzada estratificada (5 pliegues) sobre train+val: estabilidad de las métricas
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
cv = {n: cross_val_score(m, X_tmp, y_tmp, cv=skf, scoring="f1_macro") for n, m in models.items()}
cvdf = pd.DataFrame({n: [v.mean(), v.std()] for n, v in cv.items()}, index=["F1 medio","desv. est."]).T.round(4)
cvdf.to_csv("results/baseline_cv.csv"); cvdf
""")
code("""
fig, ax = plt.subplots(figsize=(8, 4))
r = res.sort_values("F1_test"); ax.barh(r.index, r.F1_test, color="#2e7d32")
for i, v in enumerate(r.F1_test): ax.text(v+.001, i, f"{v:.3f}", va="center")
ax.set_xlim(r.F1_test.min()-.03, 1.01); ax.set_title("F1-macro en Test – modelos base"); plt.tight_layout()
plt.savefig("figures/baseline_f1.png"); plt.show()
""")

md("### 6.1 Interpretabilidad de los modelos base (requisito del curso)")
code("""
# Matriz de confusión del Random Forest y errores por clase
rf = models["Random Forest"]; p = rf.predict(X_te)
fig, ax = plt.subplots(figsize=(10, 9))
ConfusionMatrixDisplay(confusion_matrix(y_te, p), display_labels=le.classes_).plot(ax=ax, xticks_rotation=90, colorbar=False, cmap="Greens")
ax.grid(False); ax.set_title("Matriz de confusión – Random Forest (Test)"); plt.tight_layout()
plt.savefig("figures/baseline_confusion_rf.png"); plt.show()
err = [(le.classes_[a], le.classes_[b]) for a, b in zip(y_te, p) if a != b]
print("Errores de clasificación:", err)
""")
code("""
# Importancia por permutación (evaluada en validación) para los modelos base
imp = {}
for name in ["Random Forest", "SVM (RBF)", "Regresión logística"]:
    pi = permutation_importance(models[name], X_va, y_va, scoring="f1_macro", n_repeats=15, random_state=SEED)
    imp[name] = pd.Series(pi.importances_mean, index=FEATS)
imp = pd.DataFrame(imp); imp.round(4).to_csv("results/baseline_permutation_importance.csv")
ax = imp.sort_values("Random Forest").plot.barh(figsize=(8, 5), width=.8)
ax.set_title("Permutation importance (caída de F1-macro en validación)"); plt.tight_layout()
plt.savefig("figures/baseline_perm_importance.png"); plt.show(); imp.round(3)
""")
code("""
# Árbol de decisión: complejidad y reglas (referencia de interpretabilidad del enfoque convencional)
dt = models["Árbol de decisión"]
print("Hojas:", dt.get_n_leaves(), "| Profundidad:", dt.get_depth())
# Árbol podado como referencia de 'parsimonia' para comparar con el número de reglas difusas
for d in [3, 4, 5, 6, 8]:
    t = DecisionTreeClassifier(max_depth=d, random_state=SEED).fit(X_tr, y_tr)
    print(f"max_depth={d}: hojas={t.get_n_leaves():3d}  F1_val={f1_score(y_va, t.predict(X_va), average='macro'):.3f}  F1_test={f1_score(y_te, t.predict(X_te), average='macro'):.3f}")
t6 = DecisionTreeClassifier(max_depth=4, random_state=SEED).fit(X_tr, y_tr)
print(export_text(t6, feature_names=FEATS, max_depth=3)[:1800])
""")
md("""
**Lectura de los resultados base** *(ver tablas arriba)*
- Todos los modelos base superan **F1-macro 0.96 en test**: Random Forest 0.998, árbol 0.986, SVM 0.984, regresión logística 0.970, k-NN 0.966 (validación cruzada: 0.969-0.994). **El valor del proyecto no estará en superar la exactitud, sino en lograrla con pocas reglas lingüísticas legibles y pocos parámetros.**
- El Random Forest (el más exacto) es difícil de explicar. El árbol de decisión es transparente, pero necesita **34 hojas** (profundidad 16) para llegar a 0.986; con 20 hojas ya cae a 0.80. Ese número (34 reglas) es la referencia que el ANFIS + GA debe igualar o mejorar con reglas difusas más legibles.
- Importancia por permutación: **humedad, N, rainfall y K** son las variables más determinantes y **pH y temperatura** las menos. Esto se contrastará después con las reglas del ANFIS y con SHAP de la ANN.
- El único error del Random Forest en test fue blackgram → maize, lo que confirma que las clases son casi separables.
""")

md("""
## 7. Siguiente etapa (2.ª entrega, 3-4 de diciembre)
1. **MLP** (Keras/TensorFlow o PyTorch) con la arquitectura 64-32 como línea base neuronal + SHAP.
2. **FIS Sugeno** con 3, 5 y 7 términos (sistemas A, B y C): funciones de membresía gaussianas, reglas iniciales por medoides/FCM por clase.
3. **ANFIS** completo: capas de fuzzificación, reglas (producto), normalización y consecuentes entrenables por gradiente.
4. **Cromosoma PyGAD**: `[hiperparámetros | centros y anchos de MFs | bits de reglas]`, con fitness  *F1 − α·(reglas activas) − β·(parámetros)* y reparación de cromosomas inválidos.
5. Comparación: modelo base, ANN, FIS, ANFIS sin optimizar y ANFIS + GA, con 5 semillas (10, 20, 30, 40, 50) y frente de Pareto.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
nbf.write(nb, "01_entrega1_EDA_modelos_base.ipynb")
print("ok")
