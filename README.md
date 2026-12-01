# Recomendación Interpretable de Cultivos mediante ANFIS + PyGAD

Sistema híbrido de **Computación Flexible** que integra **Redes Neuronales**, **Lógica Difusa (Takagi-Sugeno-Kang)** y **Algoritmos Genéticos (`pygad`)** para recomendación interpretable de cultivos sobre el *Crop Recommendation Dataset* (2,200 registros, 7 variables agronómicas en unidades físicas originales, 22 clases).

---

## Arquitectura del Repositorio

- `src/`: Módulos principales en PyTorch (CPU) y PyGAD:
  - `data_loader.py`: Partición estratificada `60/20/20` (`Train` 1,320 / `Validation` 440 / `Test` 440, `random_state=42`), universos de discurso $U$ y `MinMaxScaler` exclusivo para el MLP.
  - `mlp_standalone.py`: MLP independiente (`64 -> 32 -> 22`) con análisis SHAP (`DeepExplainer`).
  - `fis_sugeno.py`: Sistemas difusos puros A (`66`), B (`110`) y C (`154` reglas) inicializados por clustering por clase.
  - `anfis_pytorch.py`: ANFIS TSK vectorizado en CPU con fuerzas de disparo en espacio logarítmico y máscara de poda binaria.
  - `ga_optimizer.py`: Optimización evolutiva de 3 bloques (hiperparámetros, geometría MF con reparación monotónica y poda de reglas) evaluada en `Validation`.
  - `explainability.py`: Curvas de convergencia, MFs antes/después, extracción de reglas legibles y Frente de Pareto.
- `docs/`: Documentación técnica detallada:
  - [Arquitectura Matemática y Decisiones de Diseño](docs/arquitectura_y_decisiones.md)
  - [Guía de Ejecución Manual en Terminal](docs/guia_ejecucion.md)
- `data/`: Dataset original y particiones fijas (`train.csv`, `val.csv`, `test.csv`).
- `results/` y `figures/`: Métricas (`.csv`, `.json`), reglas extraídas (`.txt`), matrices de confusión, curvas de convergencia, MFs, SHAP y Frente de Pareto.

---

## Estado Actual y Comparativa de Métricas

| Modelo | Granularidad | Reglas Activas | Accuracy Test | Macro F1 Test | Parámetros (TP) | Inferencia (ms/muestra) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| DT Baseline | N/A | 34 hojas | - | 0.9860 | - | - |
| RF Baseline | N/A | - | - | 0.9980 | - | - |
| MLP Standalone | N/A | N/A | 0.9591 | 0.9587 | 3,318 | 0.000383 |
| FIS Puro (A) | 3 términos | 66 | 0.6705 | 0.6372 | 0 | 0.003403 |
| FIS Puro (B) | 5 términos | 110 | 0.9227 | 0.9214 | 0 | 0.007127 |
| FIS Puro (C) | 7 términos | 154 | 0.9455 | 0.9442 | 0 | 0.011157 |
| ANFIS sin GA (A) | 3 términos | 66 | 0.9045 | 0.9018 | 11,658 | 0.001052 |
| ANFIS sin GA (B) | 5 términos | 110 | **0.9841** | **0.9840** | 19,430 | 0.001076 |
| ANFIS sin GA (C) | 7 términos | 154 | 0.9682 | 0.9682 | 27,202 | 0.002062 |
| ANFIS + PyGAD (B, `--quick`) | 5 términos | **45 / 110 (-59.1%)** | 0.9614 | 0.9615 | 7,990 | 0.000794 |
| ANFIS + PyGAD (A/B/C, 5 seeds) | 3 / 5 / 7 | Pendiente (Bloque 4) | Pendiente | Pendiente | Pendiente | Pendiente |
