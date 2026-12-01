# HANDOFF.md — Ficha Operativa

## 1. Progreso por Hitos
- [x] **Fase 1 (26–27 Nov):** EDA, universos $U$ y baselines (DT 34 hojas `F1=0.986`, RF `F1=0.998`).
- [x] **Bloque 1:** `src/data_loader.py` (60/20/20) y `src/mlp_standalone.py` (30 épocas + SHAP).
- [x] **Bloque 2:** `src/fis_sugeno.py` (A=66, B=110, C=154) y `src/anfis_pytorch.py` (ANFIS sin GA).
- [x] **Bloque 3 (Meta Avance 2 — 3/4 Dic):** `src/ga_optimizer.py`, `src/explainability.py` y smoke test `--quick` en Sistema B.
- [ ] **Bloque 4 (Meta Final — 9/10 Dic):** Corridas completas 5 semillas (`10, 20, 30, 40, 50`), barrido Pareto ($\mu \pm \sigma$) y `.ipynb` final.

## 2. Métricas Actuales (Test)
| Modelo | Reglas Activas | Accuracy Test | Macro F1 Test | TP |
| :--- | :---: | :---: | :---: | :---: |
| DT / RF Baselines | 34 hojas / - | - | 0.9860 / 0.9980 | - |
| MLP Standalone | N/A | 0.9591 | 0.9587 | 3,318 |
| FIS Puro (A / B / C) | 66 / 110 / 154 | 0.6705 / 0.9227 / 0.9455 | 0.6372 / 0.9214 / 0.9442 | 0 |
| ANFIS sin GA (A / B / C) | 66 / 110 / 154 | 0.9045 / 0.9841 / 0.9682 | 0.9018 / 0.9840 / 0.9682 | 11,658 / 19,430 / 27,202 |
| ANFIS + PyGAD (B, `--quick`) | 45 / 110 (-59.09%) | 0.9614 | 0.9615 | 7,990 |

## 3. Documentación de Referencia
- Especificación base (no modificar): `CONTEXT.md`
- Arquitectura matemática y hallazgos (espacio logarítmico, sobreajuste B vs. C): `docs/arquitectura_y_decisiones.md`
- Comandos exactos `uv run python -m ...`: `docs/guia_ejecucion.md`

## 4. Siguiente Acción Exacta (Bloque 4)
1. Ejecutar manualmente las corridas completas de 5 semillas (`A, B, C`) y el barrido de pesos de Pareto indicados en `docs/guia_ejecucion.md`.
2. Regenerar el frente de Pareto consolidado (`uv run python -m src.explainability`), reportar $\mu \pm \sigma$ en `results/` y ensamblar el `.ipynb` final ejecutable.
