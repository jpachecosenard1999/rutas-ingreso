# Combinar rutas de ingreso con instrumentos distintos: código y datos

Material complementario del artículo *Transparencia y equidad en la asignación algorítmica de becas de posgrado: cómo combinar rutas de ingreso con instrumentos distintos* (3er Congreso Internacional en Inteligencia Artificial y Educación, CIIAE, Tandil, Argentina).

Autores: Jorge Alberto Pacheco Senard, Gerardo Acevedo Sánchez, Mailyn Moreno Espino, Oscar Camacho Nieto y Cornelio Yáñez Márquez.

## Qué hay aquí

| Archivo | Qué hace | Produce |
| --- | --- | --- |
| `rutas.py` | Biblioteca: generación de aspirantes, equiparación equipercentil, validez por ruta, los métodos comparados, empates deterministas, ELO, ancla común, calibración e igualdad de oportunidades por ruta | — |
| `comparacion.py` | Comparación principal: métodos (a)–(f) en C1/C2 × A/B, 1000 cohortes | `resultados/comparacion.json` (Tabla 2, Figura 1a) |
| `sensibilidad.py` | Análisis de sensibilidad: diferencia de medias entre rutas, validez estimada (C2-B y C1-A), tamaño de la referencia, calidad de artículos, validez del examen | `resultados/sens_*.json` (Figuras 1b y 2) |
| `dif_pareadas.py` | Diferencias pareadas e IC 95 % | `resultados/diferencias_pareadas.json` (Tabla 3) |
| `cohorte.py` | Cohorte de estudio: lugar compartido, desempate y caso A04/A22 | `resultados/cohorte*.{json,csv}` |
| `figuras.py` | Figuras 1 y 2 | `figuras/` |
| `validacion_retrospectiva.py` | Aplica el método a datos reales de generaciones anteriores (ver abajo) | tablas de conversión, validez por ruta, resultado de una convocatoria |
| `datos/cohorte_estudio.csv` | Los 41 aspirantes simulados de la cohorte de estudio, con su habilidad verdadera θ | — |

## Cómo reproducir

```bash
pip install -r requirements.txt
./ejecutar_todo.sh
```

Todo usa la semilla 2026. Cada propósito (escalas, validez, cohortes, medias del ancla, probabilidades de beca, ELO) tiene su propia semilla derivada (`flujo()` en `rutas.py`), y todos los análisis pasan por `preparar()` y `correr()`. Por eso:

- todos los análisis usan las mismas 1000 cohortes, y el punto base de cada análisis de sensibilidad reproduce exactamente la Tabla 2;
- las diferencias entre métodos y entre puntos de un barrido son pareadas (números aleatorios comunes).

La corrida completa tarda unos 5 minutos.

## Métodos comparados

- **(a) Mínimo–máximo**: cada escala a 0–1 con su rango aprobatorio.
- **(b) z sin contracción**: puntuación z equiparada dentro de cada ruta.
- **(c) Orden por μ**: media posterior de la habilidad, μ = r·z (propuesta).
- **(d) P(beca) bayesiana**: θ ~ N(μ, σ²) sorteada una vez por aspirante en cada réplica.
- **(e) ELO**: torneo con partidas estocásticas.
- **(f0) Examen común sin corrección**: el examen presencial se aplica a todas las rutas y entra como segunda medición, sin corregir las medias de las rutas.
- **(f) Ancla común (NEAT)**: igual que (f0), con corrección de las medias de cada ruta estimadas con cinco generaciones anteriores.

En la ruta JCR, (f0) y (f) usan solo los artículos como medición de la ruta y el examen entra una sola vez, como ancla, también en los escenarios con Examen B. Así se respeta el supuesto de errores independientes de la ecuación (3) del artículo.

Empates: el mismo puntaje en la misma ruta recibe el mismo lugar; si el empate cruza el corte, decide un criterio publicado de antemano.

## Validación con datos reales

`validacion_retrospectiva.py` recibe un CSV con la historia del programa (`generacion, ruta, puntaje, examen, admitido, criterio`) y, opcionalmente, una convocatoria (`id, ruta, puntaje, examen`). Calcula las tablas de conversión de cada ruta a percentil y la validez de cada ruta: la correlación con el criterio en los admitidos, corregida por restricción de rango (Thorndike, Caso II) y por la confiabilidad del criterio, con intervalo bootstrap. Después ordena la convocatoria por μ con lugares compartidos para los empates y calcula P(beca).

```bash
python3 validacion_retrospectiva.py --ejemplo                 # datos sintéticos de demostración
python3 validacion_retrospectiva.py historia.csv convocatoria.csv --becas 18 --conf_criterio 0.8
```

Con pocos admitidos por ruta, el intervalo de la validez es amplio. Por eso conviene acumular varias generaciones.

## Licencia

MIT (ver `LICENSE`).
