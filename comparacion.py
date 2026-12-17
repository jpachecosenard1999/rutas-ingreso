"""Comparacion principal: metodos a-f en C1/C2 x A/B, 1000 cohortes, con IC 95 % y diferencias pareadas.
Las cohortes y los sorteos son los mismos que usan los barridos de sensibilidad en su punto base."""
import json, time
import numpy as np
from scipy.stats import ttest_rel, wilcoxon, kendalltau
from rutas import *

B, T_ELO = 1000, 20


def main():
    t0 = time.time()
    p = Params()
    esc, r, d, m_hat = preparar(p, B)
    res = {"validez_r": {k: round(float(v), 3) for k, v in r.items()}, "escenarios": {}}
    elo_extra = {}
    for caso in (1, 2):
        for ex in ("A", "B"):
            tag = f"C{caso}-{ex}"
            o = correr(d, esc, r, m_hat, caso, ex, T_ELO=T_ELO)
            sels, top, eleg, mu = o["sels"], o["top"], o["eleg"], o["mu"]
            out = {}
            M = {k: metricas(v[0], top) for k, v in sels.items()}
            for k, mm in M.items():
                out[k] = {met: resumen(v) for met, v in mm.items() if not met.startswith(("oraculo", "aciertos_"))}
                out[k]["igualdad_oportunidades"] = tpr_ruta(mm)
                out[k]["empates_en_corte"] = float(sels[k][2].mean())
                dmu = mm["aciertos"] - M["c_mu"]["aciertos"]
                out[k]["dif_vs_mu"] = resumen(dmu)
                if k != "c_mu" and np.any(dmu != 0):
                    out[k]["dif_vs_mu"]["p_t"] = float(ttest_rel(mm["aciertos"], M["c_mu"]["aciertos"]).pvalue)
                    out[k]["dif_vs_mu"]["p_wilcoxon"] = float(wilcoxon(dmu).pvalue)
            out["oraculo"] = {g: resumen(M["c_mu"][f"oraculo_{g}"]) for g in RUTAS}
            out["excluidos_examen"] = resumen((~eleg).sum(1))
            out["calibracion"] = {nm: calibracion(P, top, eleg) for nm, P in o["P"].items()}
            out["brier"] = {nm: c["brier"] for nm, c in out["calibracion"].items()}
            Rm = o["R"]
            taus = [kendalltau(Rm[b][eleg[b]], mu[b][eleg[b]])[0] for b in range(B)]
            X = np.column_stack([np.ones(eleg.sum()), mu[eleg], (RCODE[None, :].repeat(B, 0)[eleg] == 1), (RCODE[None, :].repeat(B, 0)[eleg] == 2)]).astype(float)
            beta = np.linalg.lstsq(X, Rm[eleg], rcond=None)[0]
            out["elo_vs_mu"] = {"tau_media": float(np.mean(taus)), "tau_min": float(np.min(taus)),
                                "coef_mu": float(beta[1]), "efecto_ruta_GRE": float(beta[2]), "efecto_ruta_JCR": float(beta[3])}
            res["escenarios"][tag] = out
            if tag == "C2-B":
                # no determinismo: segunda corrida del ELO, con otra semilla, sobre las mismas cohortes
                R2 = elo(mu, o["sd"], eleg, flujo(7), T_ELO).mean(1)
                s2 = seleccionar([R2], eleg, d["entrevista"])[0]
                elo_extra["cohortes_con_otra_seleccion"] = float((s2 != sels["e_elo"][0]).any(1).mean())
                elo_extra["becas_que_cambian_media"] = float(((s2 != sels["e_elo"][0]).sum(1) / 2).mean())
            print(tag, f"{time.time() - t0:.0f}s", flush=True)
    res["elo_no_determinismo_C2B"] = elo_extra
    with open("resultados/comparacion.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("listo", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
