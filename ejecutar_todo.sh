#!/usr/bin/env bash
# Reproduce todos los resultados y figuras del articulo (semilla 2026). Unos 5 minutos en una laptop.
set -e
mkdir -p resultados figuras
python3 comparacion.py                                     # comparacion principal (Tabla 2, Figura 1a)
python3 sensibilidad.py delta r r_c1a ref calidad examen   # analisis de sensibilidad (Figuras 1b y 2)
python3 dif_pareadas.py                                    # diferencias pareadas (Tabla 3)
python3 cohorte.py                                         # cohorte de estudio (caso A04/A22)
python3 figuras.py
