#!/usr/bin/env bash
# Reproduce todos los resultados, figuras y tablas del manuscrito (semilla 2026). Unos 2 minutos en una laptop.
set -e
mkdir -p resultados figuras tablas
python3 comparacion.py          # comparacion principal (Tablas III-V, Fig. 1)
python3 sensibilidad.py delta r r_c1a ref calidad examen   # barridos (Figs. 2-4)
python3 dif_pareadas.py         # diferencias pareadas de los barridos (Tabla VII)
python3 cohorte.py              # cohorte de estudio (Tabla VI)
python3 figuras.py
python3 tablas.py
