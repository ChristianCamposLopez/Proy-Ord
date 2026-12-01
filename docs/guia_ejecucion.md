# Guía de Ejecución Manual en Terminal

Todos los comandos deben ejecutarse desde la raíz del proyecto (`/home/m4r10/Documents/Proy-Ord`) utilizando `uv run python -m ...` para usar el entorno CPU configurado en `pyproject.toml`.

---

## 1. Validación de Datos y Modelos Base (Bloques 1 y 2)

```bash
# 1. Validar partición estratificada 60/20/20 y universos de discurso U
uv run python -m src.data_loader

# 2. Entrenar MLP independiente (30 épocas + análisis SHAP en Test)
uv run python -m src.mlp_standalone

# 3. Evaluar FIS Puro (Sistemas A=66, B=110, C=154 reglas)
uv run python -m src.fis_sugeno

# 4. Entrenar ANFIS sin GA (30 épocas, Sistemas A, B y C)
uv run python -m src.anfis_pytorch
```

---

## 2. Prueba Rápida PyGAD (Smoke Test — Avance 2)

```bash
# Sistema B, 1 semilla (10), población=15, generaciones=15 (~111 s en CPU)
uv run python -m src.ga_optimizer --quick
```

---

## 3. Corridas Completas de 5 Semillas (Bloque 4 — Entrega Final)

### Opciones CLI disponibles en `src.ga_optimizer`
- `--systems {A,B,C} [...]`: sistemas a optimizar (default: `A B C`).
- `--seeds INT [...]`: semillas aleatorias (default: `10 20 30 40 50`).
- `--pop INT`: tamaño de población `sol_per_pop` (default: `30`).
- `--gen INT`: número de generaciones (default: `50`).
- `--epochs-fast INT`: épocas rápidas dentro del fitness en `Train` (default: `6`).
- `--epochs-final INT`: épocas de reentrenamiento final del mejor cromosoma (default: `30`).
- `--pareto-weights "w1,w2,w3" [...]`: combinaciones de pesos de fitness (default: `"0.75,0.15,0.10"`).
- `--tag STR`: sufijo para los archivos de salida en `results/` y `figures/`.

### Comandos recomendados

```bash
# Corrida completa en los 3 sistemas (A, B, C) con 5 semillas (pop=30, gen=50)
uv run python -m src.ga_optimizer \
  --systems A B C \
  --seeds 10 20 30 40 50 \
  --pop 30 --gen 50 \
  --epochs-fast 6 --epochs-final 30 \
  --pareto-weights 0.75,0.15,0.10 \
  --tag full_5seeds

# Alternativa por sistema individual (útil para ejecutar o monitorear por partes)
uv run python -m src.ga_optimizer --systems A --seeds 10 20 30 40 50 --pop 30 --gen 50 --tag sysA_5seeds
uv run python -m src.ga_optimizer --systems B --seeds 10 20 30 40 50 --pop 30 --gen 50 --tag sysB_5seeds
uv run python -m src.ga_optimizer --systems C --seeds 10 20 30 40 50 --pop 30 --gen 50 --tag sysC_5seeds
```

---

## 4. Barrido de Pesos para Frente de Pareto y Regeneración de Figuras

```bash
# Barrido multiobjetivo de pesos en Sistema B (5 semillas por configuración)
uv run python -m src.ga_optimizer \
  --systems B \
  --seeds 10 20 30 40 50 \
  --pop 30 --gen 50 \
  --epochs-fast 6 --epochs-final 30 \
  --pareto-weights 0.90,0.06,0.04 0.75,0.15,0.10 0.60,0.25,0.15 0.45,0.35,0.20 \
  --tag pareto_B

# Regenerar gráfico consolidado del Frente de Pareto desde todos los JSON en results/
uv run python -m src.explainability --results-glob "results/ga_results_*.json"
```
