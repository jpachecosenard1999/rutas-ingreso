"""Genera las tablas LaTeX del manuscrito a partir de los resultados (sin transcribir cifras a mano)."""
import json
import pandas as pd

C = json.load(open("resultados/comparacion.json"))
E = C["escenarios"]
ESC = ["C1-A", "C1-B", "C2-A", "C2-B"]
MET = [("a_minmax", "(a) M\\'inimo--m\\'aximo"), ("b_z", "(b) $z$ sin contracci\\'on"), ("c_mu", "(c) Orden por $\\mu$"),
       ("d_bayes", "(d) $P(\\text{beca})$ bayesiana"), ("e_elo", "(e) ELO"), ("f_ancla", "(f) Ancla com\\'un (NEAT)$^\\dagger$")]


def sig(p):
    return "" if p is None else ("$^{***}$" if p < 0.001 else "$^{**}$" if p < 0.01 else "$^{*}$" if p < 0.05 else "")


def num(x, d=2, signo=False):
    if abs(x) < 0.5 * 10 ** (-d):
        x = 0.0; signo = False
    s = f"{x:+.{d}f}" if signo else f"{x:.{d}f}"
    return s.replace("-", "$-$")


# Tabla de aciertos con IC y diferencia pareada frente a (c)
L = []
for k, nm in MET:
    row = [nm]
    for e in ESC:
        a = E[e][k]["aciertos"]
        row.append(f"{num(a['media'])} [{num(a['ic_lo'])}, {num(a['ic_hi'])}]")
        if k == "c_mu":
            row.append("---")
        else:
            dmu = E[e][k]["dif_vs_mu"]
            row.append(f"{num(dmu['media'], signo=True)}{sig(dmu.get('p_t'))}")
    L.append(" & ".join(row) + " \\\\")
open("tablas/tab_aciertos.tex", "w").write("\n".join(L))

# Tabla de becas por ruta (GRE / JCR)
L = []
for k, nm in MET:
    row = [nm]
    for e in ESC:
        row += [num(E[e][k]["becas_GRE"]["media"]), num(E[e][k]["becas_JCR"]["media"])]
    L.append(" & ".join(row) + " \\\\")
row = ["Selector perfecto"]
for e in ESC:
    row += [num(E[e]["oraculo"]["GRE"]["media"]), num(E[e]["oraculo"]["JCR"]["media"])]
L.append("\\midrule\n" + " & ".join(row) + " \\\\")
open("tablas/tab_becas.tex", "w").write("\n".join(L))

# Diagnosticos del ELO
L = []
for e in ESC:
    x = E[e]
    L.append(" & ".join([e, num(x["elo_vs_mu"]["tau_media"], 3), num(x["brier"]["bayes"], 3), num(x["brier"]["elo"], 3),
                         num(x["e_elo"]["becas_JCR"]["media"]), num(x["c_mu"]["becas_JCR"]["media"]),
                         f"{100 * x['c_mu']['empates_en_corte']:.1f}"]) + " \\\\")
open("tablas/tab_elo.tex", "w").write("\n".join(L))

# Zona de corte de la cohorte de estudio (C2-B)
co = json.load(open("resultados/cohorte.json"))
z = pd.DataFrame(co["C2-B"]["zona"])
L = []
for _, r in z.iterrows():
    ruta = {"EXANI": "EXANI-III", "GRE": "GRE", "JCR": "JCR"}[r["ruta"]]
    L.append(" & ".join([r["id"], ruta, num(r["mu"], 3), str(int(r["lugar_compartido"])), num(r["P_beca"], 3), num(r["entrevista"]),
                         str(int(r["lugar_final_mu"])), "S\\'i" if r["beca_mu"] in (True, "True") else "No",
                         "S\\'i" if r["beca_optima"] in (True, "True") else "No", num(r["theta"])]) + " \\\\")
open("tablas/tab_cohorte.tex", "w").write("\n".join(L))
print(open("tablas/tab_aciertos.tex").read()); print(open("tablas/tab_becas.tex").read()); print(open("tablas/tab_elo.tex").read()); print(open("tablas/tab_cohorte.tex").read())
