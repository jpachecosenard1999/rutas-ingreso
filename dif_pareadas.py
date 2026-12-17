"""Diferencias pareadas (mismas cohortes) en los barridos: media e IC 95 %."""
import json
import numpy as np
from scipy.stats import wilcoxon
J = lambda f: json.load(open(f"resultados/{f}.json"))

def dif(a, b):
    d = np.array(a) - np.array(b); se = d.std(ddof=1) / np.sqrt(d.size)
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"media": round(float(d.mean()), 3), "ic": [round(float(d.mean() - 1.96 * se), 3), round(float(d.mean() + 1.96 * se), 3)], "p_wilcoxon": p}

out = {"delta": [], "calidad": [], "examen": []}
for r in J("sens_delta"):
    out["delta"].append({"delta": r["delta"], "ancla_menos_mu": dif(r["f_ancla"]["raw_aciertos"], r["c_mu"]["raw_aciertos"]),
                         "ancla_menos_minmax": dif(r["f_ancla"]["raw_aciertos"], r["a_minmax"]["raw_aciertos"]),
                         "mu_menos_minmax": dif(r["c_mu"]["raw_aciertos"], r["a_minmax"]["raw_aciertos"]),
                         "elo_menos_mu": dif(r["e_elo"]["raw_aciertos"], r["c_mu"]["raw_aciertos"]),
                         "examen_comun_menos_mu": dif(r["f0_examen_comun"]["raw_aciertos"], r["c_mu"]["raw_aciertos"]),
                         "correccion_ancla": dif(r["f_ancla"]["raw_aciertos"], r["f0_examen_comun"]["raw_aciertos"])})
for r in J("sens_calidad"):
    out["calidad"].append({"rho_q": r["rho_q"], "C2A_menos_C1A": dif(r["C2-A"]["d_bayes"]["raw_aciertos"], r["C1-A"]["d_bayes"]["raw_aciertos"]),
                           "C2B_menos_C1B": dif(r["C2-B"]["d_bayes"]["raw_aciertos"], r["C1-B"]["d_bayes"]["raw_aciertos"])})
for r in J("sens_examen"):
    out["examen"].append({"rho_e": r["rho_e"], "B_menos_A": dif(r["C2-B"]["d_bayes"]["raw_aciertos"], r["C2-A"]["d_bayes"]["raw_aciertos"]),
                          "ancla_menos_B": dif(r["C2-B"]["f_ancla"]["raw_aciertos"], r["C2-B"]["d_bayes"]["raw_aciertos"]),
                          "examen_comun_menos_B": dif(r["C2-B"]["f0_examen_comun"]["raw_aciertos"], r["C2-B"]["d_bayes"]["raw_aciertos"])})
json.dump(out, open("resultados/diferencias_pareadas.json", "w"), indent=1)
for k, v in out.items():
    for row in v: print(k, row)
