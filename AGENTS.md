# Reglas del repositorio

## Git

- **Nunca ejecutar `git push`.** El agente solo crea commits locales; el usuario revisa y publica cuando quiera.
- Tampoco ejecutar `git push --force`, `git push --tags` ni herramientas que publiquen en el remoto (`gh release`, etc.).
- Sí está permitido: `git status`, `git diff`, `git log`, `git add` y `git commit`.
- Antes de cada commit, resumir los archivos y el mensaje propuesto.
- Si el usuario pide publicar, recordarle que debe hacer el `push` manualmente.

## Verificación

- Ejecutar el cuaderno antes de commitear si cambian celdas o figuras.
- Confirmar `0 errores` y que los artefactos (`results/final_*.csv`, `figures/final/*.png`) existan.
