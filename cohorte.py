"""Cohorte de estudio (la misma de la version anterior, semilla 2026): empates deterministas y caso A04/A22."""
import json
import numpy as np
import pandas as pd
from rutas import *

SEED = 2026


def main():
    df = pd.read_csv("datos/cohorte_estudio.csv")
    p = Params()
    esc = Escalas(200_000, np.random.default_rng([SEED, 1]), p)
    r = validez(esc, np.random.default_rng([SEED, 2]), p)
    d = {"theta": df.theta_verdadera.values[None, :],
         "exani": df.EXANI_III.values[None, :], "gre": df.GRE.values[None, :],
         "jcr_n": df.JCR_articulos.values[None, :], "jcr_p": df.JCR_ponderado.values[None, :],
         "exam": np.where(df.ruta.values == "JCR", df.examen_presencial.values, np.nan)[None, :]}
    rng = np.random.default_rng([SEED, 99])
    d["entrevista"] = 0.5 * d["theta"] + np.sqrt(0.75) * rng.standard_normal((1, N))
    ids = df.id.values
    out = {"entrevista": dict(zip(ids, np.round(d["entrevista"][0], 2)))}
    for caso, ex in ((1, "B"), (2, "B")):
        tag = f"C{caso}-{ex}"
        z, rr, eleg = puntuar(d, esc, r, caso, ex); mu, sd = rr * z, np.sqrt(1 - rr**2)
        top = oraculo(d["theta"], eleg)
        P = p_beca(mu, sd, eleg, rng, M=200_000, chunk=1)
        sel_mu, rk_mu, emp_mu = seleccionar([mu], eleg, d["entrevista"])
        sel_b, rk_b, emp_b = seleccionar([P, mu], eleg, d["entrevista"])
        # lugar compartido (mismo puntaje = mismo lugar): ranking de competencia sobre mu
        lugar = np.array([1 + (mu[0][eleg[0]] > m).sum() for m in mu[0]])
        # ELO: diez corridas de 1000 torneos con semillas distintas
        quien = []
        for s in range(10):
            R = elo(mu, sd, eleg, np.random.default_rng([SEED, 500, s]), 1000).mean(1)
            sel_e = seleccionar([R], eleg, d["entrevista"])[0][0]
            quien.append({"A04": bool(sel_e[ids == "A04"][0]), "A22": bool(sel_e[ids == "A22"][0])})
        tab = pd.DataFrame({"id": ids, "ruta": df.ruta.values, "theta": df.theta_verdadera.values, "mu": mu[0].round(3),
                            "lugar_compartido": lugar, "P_beca": P[0].round(3), "entrevista": d["entrevista"][0].round(2),
                            "lugar_final_mu": rk_mu[0], "beca_mu": sel_mu[0], "beca_bayes": sel_b[0], "beca_optima": top[0]})
        tab = tab.sort_values("lugar_final_mu")
        tab.to_csv(f"resultados/cohorte_{tag}.csv", index=False)
        out[tag] = {"aciertos_mu": int((sel_mu & top).sum()), "aciertos_bayes": int((sel_b & top).sum()),
                    "empate_en_corte": bool(emp_mu[0]), "zona": tab[(tab.lugar_final_mu >= 14) & (tab.lugar_final_mu <= 22)].to_dict("records"),
                    "elo_10_corridas": quien}
    with open("resultados/cohorte.json", "w") as f:
        json.dump(out, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    for tag in ("C1-B", "C2-B"):
        print(tag, {k: v for k, v in out[tag].items() if k != "zona"})
        print(pd.DataFrame(out[tag]["zona"]).to_string(index=False))


if __name__ == "__main__":
    main()
