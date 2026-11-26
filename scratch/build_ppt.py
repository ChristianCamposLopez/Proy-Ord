import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from PIL import Image

GREEN = RGBColor(0x1B, 0x5E, 0x20); LIGHT = RGBColor(0xE8, 0xF5, 0xE9); MID = RGBColor(0x55, 0x8B, 0x2F)
DARK = RGBColor(0x26, 0x32, 0x38); WHITE = RGBColor(255, 255, 255); ORANGE = RGBColor(0xEF, 0x6C, 0x00); BLUE = RGBColor(0x15, 0x65, 0xC0)

prs = Presentation(); prs.slide_width = Inches(13.333); prs.slide_height = Inches(7.5)
blank = prs.slide_layouts[6]
n_slide = [0]

def add_text(sl, x, y, w, h, text, size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text if isinstance(text, list) else [text]
    for i, l in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; r = p.add_run(); r.text = l; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
    return tb

def bullets(sl, x, y, w, h, items, size=20, gap=8):
    tb = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)); tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        sub = it.startswith("  ")
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r = p.add_run(); r.text = ("– " if sub else "• ") + it.strip(); r.font.size = Pt(size - 3 if sub else size); r.font.name = "Calibri"
        r.font.color.rgb = DARK
        if sub: p.level = 1
    return tb

def slide(title):
    sl = prs.slides.add_slide(blank); n_slide[0] += 1
    bar = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.05)); bar.fill.solid(); bar.fill.fore_color.rgb = GREEN; bar.line.fill.background()
    add_text(sl, 0.5, 0.18, 12.3, 0.8, title, 30, True, WHITE, anchor=MSO_ANCHOR.MIDDLE)
    add_text(sl, 12.2, 7.05, 1, 0.3, str(n_slide[0]), 11, color=MID, align=PP_ALIGN.RIGHT)
    add_text(sl, 0.5, 7.05, 9, 0.3, "Computación Flexible · Proyecto Final · Recomendación de cultivos (ANFIS + GA)", 11, color=MID)
    return sl

def pic(sl, path, x, y, maxw, maxh):
    w, h = Image.open(path).size; r = min(maxw / w, maxh / h)
    sl.shapes.add_picture(path, Inches(x + (maxw - w * r) / 2), Inches(y + (maxh - h * r) / 2), Inches(w * r), Inches(h * r))

def box(sl, x, y, w, h, title, body, color):
    s = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h)); s.fill.solid(); s.fill.fore_color.rgb = color; s.line.fill.background()
    tf = s.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = title; r.font.size = Pt(20); r.font.bold = True; r.font.color.rgb = WHITE
    for l in body:
        p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER; r = p.add_run(); r.text = l; r.font.size = Pt(14); r.font.color.rgb = WHITE

def table(sl, x, y, w, h, df, size=14, colw=None):
    rows, cols = df.shape[0] + 1, df.shape[1]
    t = sl.shapes.add_table(rows, cols, Inches(x), Inches(y), Inches(w), Inches(h)).table
    for j, c in enumerate(df.columns):
        cell = t.cell(0, j); cell.text = str(c); cell.fill.solid(); cell.fill.fore_color.rgb = GREEN
        for p in cell.text_frame.paragraphs:
            for r in p.runs: r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = WHITE
    for i in range(df.shape[0]):
        for j in range(cols):
            cell = t.cell(i + 1, j); cell.text = str(df.iat[i, j]); cell.fill.solid(); cell.fill.fore_color.rgb = LIGHT if i % 2 == 0 else WHITE
            for p in cell.text_frame.paragraphs:
                for r in p.runs: r.font.size = Pt(size); r.font.color.rgb = DARK
    if colw:
        for j, cw in enumerate(colw): t.columns[j].width = Inches(cw)

# 1 Portada
sl = prs.slides.add_slide(blank); n_slide[0] += 1
bg = sl.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = GREEN; bg.line.fill.background()
add_text(sl, 0.8, 2.0, 11.7, 1.8, "Sistema híbrido neuro-difuso genético para la recomendación interpretable de cultivos", 40, True, WHITE)
add_text(sl, 0.8, 4.1, 11.7, 0.8, "ANFIS + Algoritmo Genético (PyGAD)", 26, False, RGBColor(0xC8, 0xE6, 0xC9))
add_text(sl, 0.8, 5.4, 11.7, 1.2, ["Proyecto Final – Computación Flexible", "Primera sesión de avances · 26-27 de noviembre de 2026", "Integrantes: [completar]"], 18, False, WHITE)

# 2 Problema
sl = slide("Planteamiento del problema")
bullets(sl, 0.6, 1.4, 7.4, 5.3, [
    "Elegir el cultivo adecuado depende de suelo y clima: N, P, K, temperatura, humedad, pH y precipitación.",
    "Los modelos de caja negra predicen bien, pero el agrónomo necesita saber por qué.",
    "Un sistema de reglas lingüísticas compacto es verificable y ejecutable en dispositivos de campo.",
    "Reto: lograr exactitud alta con pocas reglas y pocos parámetros."], 22)
box(sl, 8.4, 1.6, 4.3, 1.5, "Entrada", ["7 variables edafoclimáticas continuas"], MID)
box(sl, 8.4, 3.4, 4.3, 1.5, "Modelo", ["Híbrido ANFIS + GA"], GREEN)
box(sl, 8.4, 5.2, 4.3, 1.5, "Salida", ["1 de 22 cultivos + reglas que lo explican"], ORANGE)

# 3 Objetivos
sl = slide("Objetivos e hipótesis")
add_text(sl, 0.6, 1.3, 12, 0.5, "Objetivo general", 22, True, GREEN)
add_text(sl, 0.6, 1.8, 12, 1.0, "Desarrollar un sistema ANFIS optimizado con algoritmos genéticos que recomiende el cultivo óptimo maximizando exactitud e interpretabilidad.", 18)
add_text(sl, 0.6, 2.9, 12, 0.5, "Objetivos específicos", 22, True, GREEN)
bullets(sl, 0.6, 3.4, 12, 2.4, [
    "Caracterizar el dataset y establecer modelos de referencia (LR, árbol, RF, k-NN, SVM).",
    "Implementar MLP, FIS Sugeno (3, 5 y 7 términos) y ANFIS.",
    "Codificar hiperparámetros, funciones de membresía y reglas en un cromosoma de PyGAD.",
    "Explicar las decisiones con reglas difusas, SHAP y permutation importance."], 17, 5)
s = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.6), Inches(5.9), Inches(12.1), Inches(1.0)); s.fill.solid(); s.fill.fore_color.rgb = LIGHT; s.line.color.rgb = GREEN
tf = s.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
r = tf.paragraphs[0].add_run(); r.text = "H1: el ANFIS + GA reduce ≥ 40 % las reglas activas con una pérdida de F1-macro < 2 puntos respecto al ANFIS sin optimizar."
r.font.size = Pt(18); r.font.bold = True; r.font.color.rgb = GREEN

# 4 Referencias
sl = slide("Revisión bibliográfica")
refs = pd.DataFrame([
    ["Jang (1993)", "ANFIS: capas difusas entrenables por gradiente"],
    ["Takagi y Sugeno (1985)", "Modelo difuso Sugeno (nuestro FIS)"],
    ["Mamdani y Assilian (1975)", "FIS Mamdani; interpretabilidad lingüística"],
    ["Cordón et al. (2004)", "Sistemas difusos genéticos: GA ajusta MFs y reglas"],
    ["Ishibuchi et al. (1995)", "Selección de reglas con GA: exactitud vs. nº de reglas"],
    ["Gad (2023)", "PyGAD, librería evolutiva del proyecto"],
    ["Lundberg y Lee (2017)", "SHAP para explicar la red neuronal y los modelos base"],
    ["Ingle (2020)", "Crop Recommendation Dataset (Kaggle)"]], columns=["Referencia", "Aporte"])
table(sl, 0.6, 1.4, 12.1, 4.4, refs, 16, [3.6, 8.5])
add_text(sl, 0.6, 6.1, 12, 0.8, "Justificación: los sistemas difusos genéticos combinan ajuste de MFs y selección de reglas; ANFIS aporta el aprendizaje por gradiente. Unirlos y medir el compromiso exactitud-parsimonia es la propuesta.", 16, color=MID)

# 5 Dataset
sl = slide("Dataset: Crop Recommendation")
bullets(sl, 0.6, 1.3, 5.2, 5.5, [
    "2,200 registros, 22 cultivos",
    "100 muestras por clase (balanceado)",
    "Sin faltantes ni duplicados",
    "7 variables continuas, todas dentro de su universo de discurso",
    "Cultivos: arroz, maíz, garbanzo, frijol, café, algodón, yute, mango, uva, manzana, plátano, coco, papaya…"], 19)
uni = pd.DataFrame([["N", "0 – 140", "kg/ha"], ["P", "5 – 145", "kg/ha"], ["K", "5 – 205", "kg/ha"], ["Temperatura", "8 – 45", "°C"],
                    ["Humedad", "14 – 100", "%"], ["pH", "3.5 – 10", "–"], ["Precipitación", "20 – 300", "mm"]], columns=["Variable", "Universo U", "Unidad"])
table(sl, 6.1, 1.5, 6.6, 4.2, uni, 17)
add_text(sl, 6.1, 5.9, 6.6, 0.8, "Los universos permanecen fijos durante todo el proceso evolutivo.", 15, color=MID)

# 6 EDA 1
sl = slide("EDA: distribución y balance")
pic(sl, "figures/eda_histogramas.png", 0.4, 1.2, 8.2, 5.7)
pic(sl, "figures/eda_balance.png", 8.7, 1.2, 4.3, 3.4)
bullets(sl, 8.7, 4.7, 4.4, 2.3, ["Clases perfectamente balanceadas", "Distribuciones muy distintas entre variables: motivo para usar MFs por variable"], 15, 4)

# 7 EDA 2
sl = slide("EDA: cada cultivo tiene un perfil propio")
pic(sl, "figures/eda_perfil_cultivos.png", 0.4, 1.2, 5.8, 5.8)
pic(sl, "figures/eda_correlacion.png", 6.3, 1.2, 3.7, 3.3)
bullets(sl, 6.3, 4.6, 6.7, 2.4, [
    "Perfiles medios claramente separables: base de las reglas Bajo/Medio/Alto",
    "Única correlación fuerte: P–K (r = 0.74)",
    "Atípicos (K, P) son perfiles legítimos de uva y manzana; se conservan"], 15, 4)
pic(sl, "figures/eda_boxplots.png", 10.0, 1.3, 3.2, 3.2)

# 8 Preprocesamiento
sl = slide("Preprocesamiento y justificación")
pre = pd.DataFrame([
    ["Limpieza / imputación", "No necesaria: 0 faltantes, 0 duplicados"],
    ["Atípicos", "Se conservan (son mediciones reales)"],
    ["Balanceo (SMOTE)", "No necesario: clases balanceadas"],
    ["Variables", "Las 7 originales, sin transformarlas (interpretabilidad)"],
    ["Partición", "60/20/20 estratificada, random_state = 42"],
    ["Escalado Min-Max", "Solo LR, k-NN, SVM, MLP; ajustado con Train. El FIS usa unidades originales"]], columns=["Decisión", "Justificación"])
table(sl, 0.6, 1.4, 12.1, 3.8, pre, 17, [3.4, 8.7])
for i, (t, n, c) in enumerate([("Train", "1,320", GREEN), ("Validation", "440", MID), ("Test", "440", ORANGE)]):
    box(sl, 0.6 + i * 4.1, 5.5, 3.9, 1.3, t + " · " + n, ["ajusta pesos" if i == 0 else "selección y fitness del GA" if i == 1 else "evaluación final"], c)

# 9 Modelos base
res = pd.read_csv("results/baseline_metrics.csv")
sl = slide("Modelos base: resultados")
tb = res[["Modelo", "Acc_val", "F1_val", "Acc_test", "F1_test", "t_inferencia_ms"]].copy()
tb.columns = ["Modelo", "Acc val", "F1 val", "Acc test", "F1 test", "Inferencia (ms/muestra)"]
for c in tb.columns[1:5]: tb[c] = tb[c].map(lambda v: f"{v:.3f}")
tb["Inferencia (ms/muestra)"] = tb["Inferencia (ms/muestra)"].map(lambda v: f"{v:.4f}")
table(sl, 0.5, 1.4, 12.3, 2.8, tb, 15, [3.2, 1.4, 1.4, 1.5, 1.5, 3.3])
bullets(sl, 0.6, 4.5, 6.2, 2.4, [
    "Todos superan F1 = 0.96; Random Forest llega a 0.998",
    "La exactitud no es el reto: lo es explicarla",
    "Validación cruzada (5 pliegues): F1 entre 0.969 y 0.994"], 17, 5)
pic(sl, "figures/baseline_f1.png", 7.0, 4.3, 5.8, 2.7)

# 10 Interpretabilidad base
sl = slide("Interpretabilidad de los modelos base")
pic(sl, "figures/baseline_perm_importance.png", 0.4, 1.2, 7.0, 5.7)
bullets(sl, 7.6, 1.4, 5.3, 5.5, [
    "Variables más determinantes: humedad, N, precipitación y K",
    "pH y temperatura aportan poco",
    "Árbol de decisión: 34 hojas y profundidad 16 para F1 = 0.986",
    "Con 20 hojas el F1 cae a 0.80",
    "Referencia a vencer: ≈ 34 reglas legibles"], 18)

# 11 Arquitectura
sl = slide("Arquitectura propuesta")
box(sl, 0.5, 1.6, 3.4, 2.0, "MLP (ANN)", ["Referencia neuronal", "64-32, softmax 22", "SHAP"], BLUE)
box(sl, 4.6, 1.6, 4.0, 2.0, "ANFIS (Sugeno)", ["Fuzzificación → reglas → normalización → consecuentes", "Entrenado por gradiente"], GREEN)
box(sl, 9.3, 1.6, 3.5, 2.0, "Algoritmo genético", ["PyGAD", "Ajusta y poda el ANFIS"], ORANGE)
add_text(sl, 0.5, 3.9, 12.3, 0.5, "Sistemas difusos a comparar: A (3 términos), B (5 términos) y C (7 términos)", 18, True, GREEN, PP_ALIGN.CENTER)
bullets(sl, 0.8, 4.6, 11.8, 2.3, [
    "Regla: SI N es Alto Y precipitación es Alta Y … ENTONCES cultivo = Arroz",
    "El GA ajusta centros/anchos de las MFs y activa o desactiva reglas",
    "Salida interpretable: reglas activadas y su grado de disparo para cada predicción"], 18)

# 12 Cromosoma y fitness
sl = slide("Algoritmo genético: cromosoma y fitness")
for i, (t, b, c) in enumerate([("Sección A", ["Hiperparámetros ANFIS", "learning rate, épocas"], BLUE), ("Sección B", ["Geometría de MFs", "centros y anchos"], GREEN), ("Sección C", ["Bits de reglas 0/1", "poda de reglas"], ORANGE)]):
    box(sl, 0.6 + i * 4.1, 1.4, 3.9, 1.5, t, b, c)
add_text(sl, 0.6, 3.2, 12.1, 0.8, "Fitness = w1 · F1 macro (val) + w2 · (1 − reglas activas / reglas totales) − w3 · penalización de cromosomas inválidos", 19, True, DARK)
bullets(sl, 0.6, 4.2, 12.1, 2.7, [
    "Parámetros evolutivos: población ≥ 30, generaciones ≥ 50, cruce uniforme, mutación adaptable",
    "Reparación: centros dentro del universo, anchos > 0, sin MFs degeneradas",
    "5 semillas independientes (10, 20, 30, 40, 50): media y desviación estándar",
    "Barrido de pesos para obtener el frente de Pareto exactitud vs. reglas"], 18)

# 13 Plan
sl = slide("Plan de trabajo")
plan = pd.DataFrame([
    ["26-27 nov", "Planteamiento, referencias, EDA, preprocesamiento, modelos base", "Listo"],
    ["3-4 dic", "MLP, FIS Sugeno (A, B, C), GA, interpretabilidad preliminar", "Siguiente"],
    ["9-10 dic", "ANFIS + GA integrado, comparación completa, SHAP y reglas, reporte y notebook", "Pendiente"]], columns=["Fecha", "Entregable", "Estado"])
table(sl, 0.6, 1.5, 12.1, 2.4, plan, 18, [2.0, 8.4, 1.7])
add_text(sl, 0.6, 4.3, 12, 0.5, "Comparación final (5 sistemas)", 20, True, GREEN)
bullets(sl, 0.6, 4.9, 12, 2, ["Modelo base · MLP · FIS · ANFIS sin optimizar · ANFIS + GA"], 18)

# 14 Conclusiones
sl = slide("Conclusiones de esta etapa")
bullets(sl, 0.6, 1.4, 12.1, 5.4, [
    "El problema está planteado, con objetivos e hipótesis medibles (H1).",
    "Datos limpios, balanceados y dentro de los universos de discurso; no se requiere preprocesamiento agresivo.",
    "Los modelos base alcanzan F1 > 0.96, así que el aporte estará en la parsimonia y la interpretabilidad.",
    "Referencia concreta a superar: un árbol con 34 hojas (F1 = 0.986) o un Random Forest opaco (F1 = 0.998).",
    "Siguiente etapa: implementar MLP, FIS Sugeno, ANFIS y el cromosoma PyGAD."], 22, 14)

prs.save("Presentacion_Avance1_Crop_ANFIS_GA.pptx")
print("slides:", n_slide[0])
