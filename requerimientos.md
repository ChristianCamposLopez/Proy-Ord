## 1. Contexto del Proyecto (Para Agente de Contexto / Arquitectura)

* **Objetivo general:** Desarrollar, evaluar y explicar rigorosamente un **sistema híbrido de Computación Flexible** que integre de forma obligatoria **Redes Neuronales**, **Sistemas Difusos** y **Algoritmos Genéticos** para resolver un problema predictivo asignado, priorizando tanto el desempeño métrico como la **explicabilidad e interpretabilidad (XAI)**.
* **Temas asignados (por equipo):**
1. Predicción explicable del rendimiento académico.
2. Predicción del riesgo de enfermedad cardiaca.
3. Predicción del consumo energético en edificios inteligentes.
4. Detección de fraude en transacciones financieras.
5. Mantenimiento predictivo para equipos industriales.


* **Reglas metodológicas y restricciones técnicas:**
* **Uso obligatorio de Algoritmos Genéticos (AG):** Se debe justificar explícitamente qué componentes o parámetros del sistema se optimizan mediante técnicas evolutivas.
* **Libertad de preprocesamiento y entrenamiento:** Se permiten limpieza, imputación, normalización/estandarización, codificación categórica, selección/ingeniería de características, balanceo de clases (undersampling, oversampling, SMOTE), *data augmentation*, regularización, *early stopping*, ajuste de hiperparámetros, validación cruzada y ensambles (siempre justificados).
* **Restricción crítica de interpretabilidad:** Las variables deben conservar su significado semántico dentro del contexto del problema. **Se desaconsejan** transformaciones opacas que destruyan la trazabilidad entre las variables de entrada y las decisiones del modelo.


* **Pilar de Explicabilidad e Interpretabilidad (XAI):**
* Debe aplicarse **tanto al sistema híbrido propuesto como a los modelos línea base**.
* El sistema debe responder: por qué toma ciertas decisiones, qué variables influyen más, qué reglas de inferencia participan, cómo impacta el AG en el desempeño y qué ventajas ofrece el enfoque híbrido frente a modelos convencionales.
* Técnicas sugeridas: importancia de variables, reglas de decisión, matrices de confusión, curvas ROC y Precision-Recall, SHAP, LIME, *Permutation Importance*, análisis de sensibilidad, visualización de funciones de membresía e interpretación de reglas difusas.


* **Esquema de evaluación y calendario:**
* **Calificación Final ($PF$):** $PF = 0.50(PE) + 0.50(EF)$
* **Exposiciones ($PE$, 50%):** $PE = \frac{E_1 + E_2 + E_3}{3}$ (20 minutos máximo por equipo; Equipos 1–3 en primer día, Equipos 4–5 en segundo día).
* $E_1$ (Avance 1): 26 y 27 de noviembre de 2026.
* $E_2$ (Avance 2): 3 y 4 de diciembre de 2026.
* $E_3$ (Exposición Final): 9 y 10 de diciembre de 2026 (nota: el calendario indica miércoles 9 y jueves 10, con distribución listada como jueves 1–3 y viernes 4–5).


* **Entrega Final ($EF$, 50%):** $EF = 0.70(\text{Reporte Técnico PDF}) + 0.30(\text{Libreta Jupyter .ipynb})$.
* **Fecha límite de entrega en plataforma:** 10 de diciembre de 2026 a las 23:59 horas (sube un solo integrante por equipo).





---

## 2. Checklist de Requerimientos y Entregables (Para Agente de Seguimiento)

### Fase 1: Primera Sesión de Avances (26–27 de noviembre de 2026)

*Objetivo: Validar el planteamiento del problema y contar con una primera solución base.*

* [ ] **Planteamiento del problema:** Definir objetivo general, objetivos específicos, justificación e hipótesis o pregunta de investigación.
* [ ] **Revisión bibliográfica:** Recopilar al menos 5 referencias relevantes, identificar trabajos relacionados y justificar la propuesta.
* [ ] **Análisis Exploratorio de Datos (EDA):** Documentar descripción del dataset, variables utilizadas (preservando significado), estadísticas descriptivas y visualizaciones relevantes.
* [ ] **Preprocesamiento:** Ejecutar y justificar limpieza, tratamiento de valores faltantes y transformaciones aplicadas.
* [ ] **Modelo base de comparación:** Implementar al menos un modelo convencional (ej. Regresión Logística, Árboles de Decisión, Random Forest, k-NN o SVM).
* [ ] **Evidencia Fase 1:** Entregar dataset preparado, notebook preliminar, resultados iniciales y métricas del modelo base.



### Fase 2: Segunda Sesión de Avances (3–4 de diciembre de 2026)

*Objetivo: Demostrar la implementación y evaluación independiente de los 3 pilares.*

* [ ] **Red Neuronal:** Documentar arquitectura implementada, hiperparámetros, estrategia de entrenamiento y resultados obtenidos.
* [ ] **Sistema Difuso:** Definir variables lingüísticas, funciones de membresía, base de reglas difusas y ejemplos de inferencia.
* [ ] **Algoritmo Genético:** Definir representación cromosómica, función de aptitud (*fitness*), operadores genéticos y parámetros evolutivos, justificando qué componente optimiza.
* [ ] **Interpretabilidad preliminar:** Presentar evidencia inicial de XAI (importancia de variables, reglas difusas, visualizaciones y métodos de explicación seleccionados).
* [ ] **Resultados preliminares comparativos:** Contrastar métricas entre Modelo base, Red neuronal, Sistema difuso y Modelo optimizado con AG.
* [ ] **Evidencia Fase 2:** Contar con código funcional, experimentos preliminares, gráficas de entrenamiento, gráficas de evolución del *fitness* y evidencia de interpretabilidad.



### Fase 3: Exposición Final y Entrega en Plataforma (9–10 de diciembre de 2026, 23:59 hrs)

*Objetivo: Presentar el sistema híbrido completamente integrado, evaluado y explicado.*

* [ ] **Sistema híbrido integrado:** Unificar funcionalmente la Red Neuronal, el Sistema Difuso y el Algoritmo Genético.
* [ ] **Benchmark experimental completo (5 configuraciones mínimas):** Comparar sistemáticamente:
* [ ] Modelo base convencional.
* [ ] Red neuronal individual.
* [ ] Sistema difuso individual.
* [ ] Sistema híbrido **sin** optimización evolutiva.
* [ ] Sistema híbrido **optimizado** con algoritmo genético.


* [ ] **Análisis formal de interpretabilidad y XAI:** Evaluar variables más importantes (en modelo base e híbrido), explicación de predicciones individuales/globales, interpretación de reglas difusas y comportamiento del sistema.
* [ ] **Discusión crítica:** Redactar limitaciones, ventajas encontradas, impacto cuantitativo/cualitativo de la optimización evolutiva y posibles mejoras.
* [ ] **Conclusiones:** Verificar cumplimiento de objetivos, resumir principales hallazgos y plantear trabajo futuro.
* [ ] **Paquete final de archivos (1 envío por equipo antes de las 23:59 hrs del 10 de dic):**
* [ ] Reporte técnico final en formato `.pdf` (vale 70% de $EF$).
* [ ] Libreta de Jupyter `.ipynb` limpia y ejecutable (vale 30% de $EF$).
* [ ] Archivos auxiliares necesarios para reproducir los experimentos (datasets procesados, scripts, pesos/configuraciones).
* [ ] Presentación utilizada en la defensa final.
