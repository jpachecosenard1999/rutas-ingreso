"""Comparacion principal: metodos a-f en C1/C2 x A/B, 1000 cohortes, con IC 95 % y diferencias pareadas."""
import json, time
import numpy as np
from scipy.stats import ttest_rel, wilcoxon, kendalltau
from rutas import *

SEED = 2026
B, T_ELO = 1000, 20


def main():
    t0 = time.time()
    p = Params()
    esc = Escalas(200_000, np.random.default_rng([SEED, 1]), p)
    r = validez(esc, np.random.default_rng([SEED, 2]), p)
    rng = np.random.default_rng([SEED, 3])
    d = gen_cohortes(B, rng, p)
    m_hat = medias_por_ancla(esc, r["ANCLA"], rng, p, B)
    res = {"validez_r": {k: round(float(v), 3) for k, v in r.items()}, "escenarios": {}}
    elo_extra = {}
    for caso in (1, 2):
        for ex in ("A", "B"):
            tag = f"C{caso}-{ex}"
            z, rr, eleg = puntuar(d, esc, r, caso, ex)
            mu, sd = rr * z, np.sqrt(1 - rr**2)
            top = oraculo(d["theta"], eleg)
            P = p_beca(mu, sd, eleg, rng)
            R = elo(mu, sd, eleg, rng, T_ELO)
            Rm = R.mean(1)
            # P(beca) del ELO: fraccion de torneos entre los 18 primeros
            rk = np.argsort(np.argsort(-np.where(eleg[:, None, :], R, -np.inf), axis=2), axis=2) + 1
            P_elo = ((rk <= PLAZAS) & eleg[:, None, :]).mean(1)
            ent = d["entrevista"]
            sels = {
                "a_minmax": seleccionar([minmax(d, caso, ex)], eleg, ent),
                "b_z": seleccionar([z], eleg, ent),
                "c_mu": seleccionar([mu], eleg, ent),
                "d_bayes": seleccionar([P, mu], eleg, ent),
                "e_elo": seleccionar([Rm], eleg, ent),
            }
            mA, sA, eA = posterior_ancla(d, esc, r, caso, m_hat)
            PA = p_beca(mA, sA, eA, rng)
            sels["f_ancla"] = seleccionar([PA, mA], eA, ent)
            out = {}
            M = {k: metricas(v[0], top) for k, v in sels.items()}
            for k, mm in M.items():
                out[k] = {met: resumen(v) for met, v in mm.items() if not met.startswith("oraculo")}
                out[k]["empates_en_corte"] = float(sels[k][2].mean())
                dif = mm["aciertos"] - M["d_bayes"]["aciertos"]
                out[k]["dif_vs_bayes"] = resumen(dif)
                if k != "d_bayes" and np.any(dif != 0):
                    out[k]["dif_vs_bayes"]["p_t"] = float(ttest_rel(mm["aciertos"], M["d_bayes"]["aciertos"]).pvalue)
                    out[k]["dif_vs_bayes"]["p_wilcoxon"] = float(wilcoxon(dif).pvalue)
                dmu = mm["aciertos"] - M["c_mu"]["aciertos"]
                out[k]["dif_vs_mu"] = resumen(dmu)
                if k != "c_mu" and np.any(dmu != 0):
                    out[k]["dif_vs_mu"]["p_t"] = float(ttest_rel(mm["aciertos"], M["c_mu"]["aciertos"]).pvalue)
            out["oraculo"] = {g: resumen(M["c_mu"][f"oraculo_{g}"]) for g in RUTAS}
            out["excluidos_examen"] = resumen((~eleg).sum(1))
            # calibracion de P(beca): Brier contra pertenencia real al top 18
            y = top[eleg].astype(float)
            out["brier"] = {"bayes": float(((P[eleg] - y) ** 2).mean()), "elo": float(((P_elo[eleg] - y) ** 2).mean())}
            cal = {}
            for nm, pp in (("bayes", P[eleg]), ("elo", P_elo[eleg])):
                bins = np.clip((pp * 10).astype(int), 0, 9)
                cal[nm] = [[float(pp[bins == k].mean()), float(y[bins == k].mean()), int((bins == k).sum())] for k in range(10) if (bins == k).sum() > 0]
            out["calibracion"] = cal
            # ELO frente a mu: tau de Kendall y doble contraccion
            taus = [kendalltau(Rm[b][eleg[b]], mu[b][eleg[b]])[0] for b in range(B)]
            X = np.column_stack([np.ones(eleg.sum()), mu[eleg], (RCODE[None, :].repeat(B, 0)[eleg] == 1), (RCODE[None, :].repeat(B, 0)[eleg] == 2)]).astype(float)
            beta = np.linalg.lstsq(X, Rm[eleg], rcond=None)[0]
            out["elo_vs_mu"] = {"tau_media": float(np.mean(taus)), "tau_min": float(np.min(taus)),
                                "coef_mu": float(beta[1]), "efecto_ruta_GRE": float(beta[2]), "efecto_ruta_JCR": float(beta[3])}
            res["escenarios"][tag] = out
            if tag == "C2-B":
                # no determinismo: segunda corrida del ELO sobre las mismas cohortes
                R2 = elo(mu, sd, eleg, rng, T_ELO).mean(1)
                s2 = seleccionar([R2], eleg, ent)[0]
                elo_extra["cohortes_con_otra_seleccion"] = float((s2 != sels["e_elo"][0]).any(1).mean())
                elo_extra["becas_que_cambian_media"] = float(((s2 != sels["e_elo"][0]).sum(1) / 2).mean())
            print(tag, f"{time.time() - t0:.0f}s", flush=True)
    res["elo_no_determinismo_C2B"] = elo_extra
    # gana en P(ganar) por ruta (ejemplo del revisor)
    from scipy.stats import norm as _n
    sE, sJ = np.sqrt(1 - r["EXANI"] ** 2), np.sqrt(1 - r["C1"] ** 2)
    res["ejemplo_doble_contraccion"] = {"sigma_EXANI": float(sE), "sigma_JCR_C1": float(sJ),
                                        "P_EXANI": float(_n.cdf(1 / np.sqrt(sE**2 + sE**2))),
                                        "P_JCR": float(_n.cdf(1 / np.sqrt(sJ**2 + sE**2)))}
    with open("resultados/comparacion.json", "w") as f:
        json.dump(res, f, indent=1, ensure_ascii=False)
    print("listo", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
