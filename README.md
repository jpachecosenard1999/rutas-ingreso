# Combinar rutas de ingreso con instrumentos distintos: código y datos

Material complementario del manuscrito *Cómo combinar rutas de ingreso con instrumentos distintos para asignar becas doctorales: comparación de métodos por simulación* (en revisión, doble ciego).

## Qué hay aquí

| Archivo | Qué hace | Produce |
| --- | --- | --- |
| `rutas.py` | Biblioteca: generación de aspirantes, equiparación equipercentil, validez por ruta, los seis métodos, empates deterministas, ELO y ancla común | — |
| `comparacion.py` | Comparación principal: métodos (a)–(f) en C1/C2 × A/B, 1000 cohortes | `resultados/comparacion.json` (Tablas III–V, Fig. 1) |
| `sensibilidad.py` | Barridos: diferencia de medias entre rutas, validez estimada (C2-B y C1-A), tamaño de la referencia, calidad de artículos, validez del examen | `resultados/sens_*.json` (Figs. 2–4) |
| `dif_pareadas.py` | Diferencias pareadas e IC 95 % en los barridos | `resultados/diferencias_pareadas.json` (Tabla VII) |
| `cohorte.py` | Cohorte de estudio: lugar compartido, desempate y caso A04/A22 | `resultados/cohorte*.{json,csv}` (Tabla VI) |
| `figuras.py`, `tablas.py` | Figuras y tablas LaTeX a partir de los resultados | `figuras/`, `tablas/` |
| `validacion_retrospectiva.py` | Aplica el método a datos reales de generaciones anteriores (ver abajo) | tablas de conversión, validez por ruta, resultado de una convocatoria |
| `datos/cohorte_estudio.csv` | Los 41 aspirantes simulados de la cohorte de estudio, con su habilidad verdadera θ | — |
| `manuscrito/` | Fuente LaTeX del manuscrito y sus figuras | — |

## Cómo reproducir

```bash
pip install -r requirements.txt
./ejecutar_todo.sh
```

Todo usa la semilla 2026 y números aleatorios comunes entre métodos, así que los resultados se reproducen exactamente. La corrida completa tarda unos 2 minutos.

## Métodos comparados

- **(a) Mínimo–máximo**: cada escala a 0–1 con su rango aprobatorio.
- **(b) z sin contracción**: puntuación z equiparada dentro de cada ruta.
- **(c) Orden por μ**: media posterior de la habilidad, μ = r·z (propuesta).
- **(d) P(beca) bayesiana**: θ ~ N(μ, σ²) sorteada una vez por aspirante en cada réplica.
- **(e) ELO**: torneo con partidas estocásticas (versión anterior del estudio).
- **(f) Ancla común (NEAT)**: examen presencial para todas las rutas, con corrección de las medias por ruta.

Empates: el mismo puntaje en la misma ruta recibe el mismo lugar; si el empate cruza el corte, decide un criterio publicado de antemano.

## Validación con datos reales

`validacion_retrospectiva.py` recibe un CSV con la historia del programa (`generacion, ruta, puntaje, examen, admitido, criterio`) y, opcionalmente, una convocatoria (`id, ruta, puntaje, examen`). Calcula las tablas de conversión de cada ruta a percentil y la validez de cada ruta: la correlación con el criterio en los admitidos, corregida por restricción de rango (Thorndike, Caso II) y por la confiabilidad del criterio, con intervalo bootstrap. Después ordena la convocatoria por μ con lugares compartidos para los empates y calcula P(beca).

```bash
python3 validacion_retrospectiva.py --ejemplo                 # datos sintéticos de demostración
python3 validacion_retrospectiva.py historia.csv convocatoria.csv --becas 18 --conf_criterio 0.8
```

Con pocos admitidos por ruta, el intervalo de la validez es amplio (en el ejemplo, la ruta JCR con 30 casos va de −0.17 a 0.92). Por eso conviene acumular varias generaciones.

## Licencia

MIT.
