"""
Validacion retrospectiva con datos reales de generaciones anteriores.

Entrada 1 (historia): CSV con una fila por aspirante de convocatorias pasadas:
  generacion, ruta (EXANI | GRE | JCR), puntaje (EXANI-III, GRE o credito JCR), examen (opcional, 0-10),
  admitido (0/1), criterio (desempeno posterior de los admitidos: p. ej., promedio del primer ano; vacio si no fue admitido)
Entrada 2 (convocatoria, opcional): CSV con id, ruta, puntaje, examen de los aspirantes actuales.

Hace:
  1. Tablas de conversion de cada ruta a percentil y a z (equipercentil de punto medio).
  2. Validez de cada ruta: correlacion z-criterio en admitidos, corregida por restriccion de rango directa
     (Thorndike, Caso II) y por la confiabilidad del criterio; intervalo bootstrap del 95 %.
  3. Si se da una convocatoria: mu = r z, sigma, lugar compartido para empates y P(beca).

Uso:
  python3 validacion_retrospectiva.py historia.csv [convocatoria.csv] [--becas 18] [--conf_criterio 0.8]
  python3 validacion_retrospectiva.py --ejemplo        (genera datos sinteticos y corre todo)
"""
import argparse
import numpy as np
import pandas as pd
from scipy.stats import norm


def z_equipercentil(ref, x):
    ref = np.sort(np.asarray(ref, float)); n = ref.size
    lo = np.searchsorted(ref, x, "left"); hi = np.searchsorted(ref, x, "right")
    return norm.ppf(np.clip((lo + 0.5 * (hi - lo)) / n, 0.5 / n, 1 - 0.5 / n))


def thorndike2(r, u):
    """u = DE del predictor en todos los aspirantes / DE en los admitidos."""
    return r * u / np.sqrt(1 - r**2 + r**2 * u**2)


def validez_ruta(g, conf_criterio, B=2000, rng=None):
    rng = rng or np.random.default_rng(0)
    adm = g[g.admitido == 1].dropna(subset=["criterio"])

    def est(all_z, adm_z, crit):
        if adm_z.size < 4 or np.std(adm_z) == 0:
            return np.nan
        r = np.corrcoef(adm_z, crit)[0, 1]
        r = thorndike2(r, np.std(all_z) / np.std(adm_z))
        return min(r / np.sqrt(conf_criterio), 0.99)

    r0 = est(g.z.values, adm.z.values, adm.criterio.values)
    boots = []
    for _ in range(B):
        a = g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31)))
        b = a[a.admitido == 1].dropna(subset=["criterio"])
        boots.append(est(a.z.values, b.z.values, b.criterio.values))
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {"n_aspirantes": len(g), "n_admitidos_con_criterio": len(adm), "r": r0, "ic95": (lo, hi)}


def p_beca(mu, sd, becas, M=20000, rng=None):
    rng = rng or np.random.default_rng(1)
    th = mu[None, :] + sd[None, :] * rng.standard_normal((M, mu.size))
    thr = -np.partition(-th, becas - 1, axis=1)[:, becas - 1]
    return (th >= thr[:, None]).mean(0)


def main(a):
    H = pd.read_csv(a.historia)
    H["z"] = np.nan
    tablas, val = {}, {}
    for ruta, g in H.groupby("ruta"):
        H.loc[g.index, "z"] = z_equipercentil(g.puntaje.values, g.puntaje.values)
        vals = np.unique(g.puntaje.values)
        tablas[ruta] = pd.DataFrame({"puntaje": vals, "percentil": 100 * norm.cdf(z_equipercentil(g.puntaje.values, vals)),
                                     "z": z_equipercentil(g.puntaje.values, vals)})
        tablas[ruta].to_csv(f"tabla_conversion_{ruta}.csv", index=False)
    for ruta, g in H.groupby("ruta"):
        val[ruta] = validez_ruta(g, a.conf_criterio)
    print("Validez por ruta (corregida por restriccion de rango y confiabilidad del criterio):")
    for ruta, v in val.items():
        print(f"  {ruta:6s} r = {v['r']:.2f}  IC95 [{v['ic95'][0]:.2f}, {v['ic95'][1]:.2f}]  "
              f"(aspirantes {v['n_aspirantes']}, admitidos con criterio {v['n_admitidos_con_criterio']})")
    if a.convocatoria:
        C = pd.read_csv(a.convocatoria)
        C["z"] = [z_equipercentil(H[H.ruta == r_].puntaje.values, np.array([x]))[0] for r_, x in zip(C.ruta, C.puntaje)]
        C["r"] = C.ruta.map({k: v["r"] for k, v in val.items()})
        C["mu"] = C.r * C.z; C["sigma"] = np.sqrt(1 - C.r**2)
        C["lugar"] = C.mu.rank(method="min", ascending=False).astype(int)      # mismo puntaje = mismo lugar
        C["P_beca"] = p_beca(C.mu.values, C.sigma.values, a.becas)
        C = C.sort_values(["lugar", "id"])
        corte = C.lugar.iloc[a.becas - 1]
        C["decision"] = np.where(C.lugar < corte, "beca", np.where(C.lugar == corte, "beca" if (C.lugar <= corte).sum() <= a.becas else "desempate", "sin beca"))
        C.to_csv("resultado_convocatoria.csv", index=False)
        print(C.to_string(index=False))


def ejemplo():
    """Genera una historia sintetica (10 generaciones) y una convocatoria con el modelo del estudio."""
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from rutas import muestra_ruta, Params
    rng = np.random.default_rng(7); p = Params(); filas = []
    for gen in range(1, 11):
        for g, n in (("EXANI", 29), ("GRE", 6), ("JCR", 6)):
            m = muestra_ruta(g, n, rng, p)
            x = m["x"] if g != "JCR" else np.round(m["p"], 3)
            adm = (np.argsort(np.argsort(-x)) < int(round(n * 18 / 41))).astype(int)
            crit = np.where(adm == 1, 8.5 + 0.6 * (m["theta"] + 0.5 * rng.standard_normal(n)), np.nan)
            for k in range(n):
                filas.append({"generacion": gen, "ruta": g, "puntaje": x[k], "examen": m["exam"][k], "admitido": adm[k], "criterio": round(crit[k], 2)})
    pd.DataFrame(filas).to_csv("ejemplo_historia.csv", index=False)
    conv = []
    for g, n in (("EXANI", 29), ("GRE", 6), ("JCR", 6)):
        m = muestra_ruta(g, n, rng, p)
        x = m["x"] if g != "JCR" else np.round(m["p"], 3)
        conv += [{"id": f"{g[0]}{k + 1:02d}", "ruta": g, "puntaje": x[k], "examen": m["exam"][k]} for k in range(n)]
    pd.DataFrame(conv).to_csv("ejemplo_convocatoria.csv", index=False)
    print("Escritos ejemplo_historia.csv y ejemplo_convocatoria.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("historia", nargs="?"); ap.add_argument("convocatoria", nargs="?")
    ap.add_argument("--becas", type=int, default=18); ap.add_argument("--conf_criterio", type=float, default=0.8)
    ap.add_argument("--ejemplo", action="store_true")
    a = ap.parse_args()
    if a.ejemplo:
        ejemplo(); a.historia, a.convocatoria = "ejemplo_historia.csv", "ejemplo_convocatoria.csv"
    main(a)
