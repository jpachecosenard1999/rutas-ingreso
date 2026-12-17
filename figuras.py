"""Figuras 1 y 2 del articulo (3er CIIAE) a partir de resultados/."""
import json, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "legend.fontsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6})
A, G1, G2, G3 = "#1f5fbf", "#222222", "#777777", "#AAAAAA"
J = lambda f: json.load(open(f"resultados/{f}.json"))
D = J("sens_delta"); x = [r["delta"] for r in D]
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.45))
est = [("a_minmax", "Mínimo–máximo", dict(color=G3, ls=":", marker="s")), ("c_mu", "Orden por $\\mu$", dict(color=G1, ls="-", marker="o")),
       ("e_elo", "ELO", dict(color=G2, ls="--", marker="^")), ("f0_examen_comun", "Examen común sin corrección", dict(color=A, ls="--", marker="d", alpha=0.7)),
       ("f_ancla", "Ancla común con corrección", dict(color=A, ls="-", marker="D", lw=1.7))]
for ax, key in ((axs[0], "aciertos"), (axs[1], "becas_JCR")):
    for m, lab, st in est:
        st = dict(st); lw = st.pop("lw", 1.1)
        mu = np.array([r[m][key]["media"] for r in D]); e = np.array([1.96 * r[m][key]["ee"] for r in D])
        ax.plot(x, mu, label=lab, lw=lw, ms=3, **st); ax.fill_between(x, mu - e, mu + e, color=st["color"], alpha=0.13, lw=0)
    ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("Diferencia de medias, $\\delta$ (DE)")
axs[1].plot(x, [r["oraculo"]["JCR"]["media"] for r in D], color="#C00000", lw=1, ls=(0, (4, 2)), label="Selector perfecto")
axs[0].set_ylabel("Aciertos (de 18)"); axs[0].set_title("(a) Aciertos", fontsize=9)
axs[1].set_ylabel("Becas de la ruta JCR"); axs[1].set_title("(b) Becas de la ruta JCR", fontsize=9)
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
fig.tight_layout(rect=(0, 0, 1, 0.82)); fig.savefig("figuras/fig2_rutas.png", dpi=300); fig.savefig("figuras/fig2_rutas.pdf")

C = J("comparacion")["escenarios"]["C2-B"]["calibracion"]
r5 = [r for r in D if r["delta"] == 0.5][0]["calibracion"]
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.45))
for ax in axs:
    ax.plot([0, 1], [0, 1], color=G3, lw=0.8, ls=":", label="Calibración perfecta")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    ax.set_xlabel("Probabilidad de beca anunciada")
axs[0].set_ylabel("Fracción con beca óptima")
for nm, lab, st in (("bayes", "$P$(beca) bayesiana", dict(color=A, marker="o", lw=1.4)), ("elo", "$P$(beca) del ELO", dict(color=G1, marker="^", ls="--", lw=1.1))):
    p = np.array(C[nm]["curva"]); axs[0].plot(p[:, 0], p[:, 1], ms=3.5, label=lab, **st)
axs[0].text(0.98, 0.04, f"Brier: bayesiana {C['bayes']['brier']:.3f}; ELO {C['elo']['brier']:.3f}", ha="right", fontsize=7.5, transform=axs[0].transAxes)
axs[0].set_title("(a) Todos los aspirantes, $\\delta$ = 0", fontsize=9); axs[0].legend(frameon=False, loc="upper left")
for nm, lab0, col in (("bayes", "Orden por $\\mu$", G1), ("f_ancla", "Ancla común", A)):
    for g, ls, mk in (("JCR", "-", "o"), ("EXANI", "--", "s")):
        p = np.array(r5[nm]["por_ruta"][g]["curva"])
        axs[1].plot(p[:, 0], p[:, 1], color=col, ls=ls, marker=mk, ms=3.5, lw=1.3, label=f"{lab0}: {g if g == 'JCR' else 'EXANI-III'}")
axs[1].set_title("(b) Por ruta, $\\delta$ = +0.5", fontsize=9); h_, l_ = axs[1].get_legend_handles_labels(); axs[1].legend(h_[1:], l_[1:], frameon=False, loc="lower right", fontsize=7)
fig.tight_layout(); fig.savefig("figuras/fig1_calibracion.png", dpi=300); fig.savefig("figuras/fig1_calibracion.pdf")
