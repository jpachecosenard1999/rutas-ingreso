"""Figuras del manuscrito (formato IEEE: columna 3.5 in, pagina 7.16 in)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8.5,
                     "legend.fontsize": 7, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
A = "#1f5fbf"          # acento: metodo propuesto o ancla
G1, G2, G3 = "#222222", "#777777", "#AAAAAA"
J = lambda f: json.load(open(f"resultados/{f}.json"))


def banda(ax, x, res, met, key, **kw):
    m = np.array([r[met][key]["media"] for r in res]); e = np.array([1.96 * r[met][key]["ee"] for r in res])
    ax.plot(x, m, **kw)
    ax.fill_between(x, m - e, m + e, color=kw.get("color", G2), alpha=0.15, lw=0)


def fig_delta():
    D = J("sens_delta"); x = [r["delta"] for r in D]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.75))
    estilos = [("a_minmax", "Mínimo–máximo", dict(color=G3, ls=":", marker="s", ms=3)),
               ("c_mu", "Orden por $\\mu$", dict(color=G1, ls="-", marker="o", ms=3)),
               ("e_elo", "ELO", dict(color=G2, ls="--", marker="^", ms=3)),
               ("f0_examen_comun", "Examen común sin corrección", dict(color=A, ls="--", marker="d", ms=3, alpha=0.7)),
               ("f_ancla", "Ancla común con corrección (NEAT)", dict(color=A, ls="-", marker="D", ms=3, lw=1.6))]
    for met, lab, st in estilos:
        banda(axs[0], x, D, met, "aciertos", label=lab, lw=st.pop("lw", 1.1), **st)
    axs[0].set_xlabel("Diferencia de medias de GRE y JCR frente a EXANI-III (DE)")
    axs[0].set_ylabel("Aciertos (de 18)"); axs[0].set_title("(a) Aciertos")
    for met, lab, st in estilos:
        st = dict(st); banda(axs[1], x, D, met, "becas_JCR", label=lab, lw=st.pop("lw", 1.1), **st)
    oj = [r["oraculo"]["JCR"]["media"] for r in D]
    axs[1].plot(x, oj, color="#C00000", lw=1.0, ls=(0, (4, 2)), label="Selector perfecto")
    axs[1].set_xlabel("Diferencia de medias de GRE y JCR frente a EXANI-III (DE)")
    axs[1].set_ylabel("Becas de la ruta JCR"); axs[1].set_title("(b) Becas de la ruta JCR")
    h, l = axs[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995), handlelength=2.2)
    for ax in axs: ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout(rect=(0, 0, 1, 0.82)); fig.savefig("figuras/fig_delta.pdf"); fig.savefig("figuras/fig_delta.png", dpi=200)


def fig_calibracion():
    C = J("comparacion")["escenarios"]["C2-B"]["calibracion"]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.plot([0, 1], [0, 1], color=G3, lw=0.8, ls=":", label="Calibración perfecta")
    for nm, lab, st in (("bayes", "$P$(beca) bayesiana", dict(color=A, marker="o", lw=1.4)), ("elo", "$P$(beca) del ELO", dict(color=G1, marker="^", ls="--", lw=1.1))):
        pts = np.array(C[nm]); ax.plot(pts[:, 0], pts[:, 1], ms=3.5, label=lab, **st)
    B = J("comparacion")["escenarios"]["C2-B"]["brier"]
    ax.text(0.98, 0.04, f"Brier: bayesiana {B['bayes']:.3f}; ELO {B['elo']:.3f}", ha="right", fontsize=7, transform=ax.transAxes)
    ax.set_xlabel("Probabilidad de beca anunciada"); ax.set_ylabel("Fracción que está entre las 18 mejores")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(frameon=False, loc="upper left")
    ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig("figuras/fig_calibracion.pdf"); fig.savefig("figuras/fig_calibracion.png", dpi=200)


def fig_r():
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.35), sharey=False)
    for ax, f, tit in ((axs[0], "sens_r", "(a) Escenario C2-B (validez JCR 0.83)"), (axs[1], "sens_r_c1a", "(b) Escenario C1-A (validez JCR 0.48)")):
        R = J(f); x = [p["n"] for p in R["puntos"]]
        ref = R["con_r_verdadera"]["d_bayes"]["aciertos"]
        ax.axhline(ref["media"], color="#C00000", lw=1.0, ls=(0, (4, 2)), label="$r$ verdadera")
        for mo, lab, st in (("sin_restriccion", "$\\hat r$ con todos los aspirantes", dict(color=G2, marker="s", ls=":")),
                            ("admitidos", "$\\hat r$ solo con admitidos", dict(color=G1, marker="^", ls="--")),
                            ("admitidos_thorndike", "$\\hat r$ admitidos + Thorndike II", dict(color=A, marker="o", ls="-"))):
            m = np.array([p[mo]["d_bayes"]["aciertos"]["media"] for p in R["puntos"]]); e = np.array([1.96 * p[mo]["d_bayes"]["aciertos"]["ee"] for p in R["puntos"]])
            ax.plot(x, m, ms=3, lw=1.1, label=lab, **st); ax.fill_between(x, m - e, m + e, color=st["color"], alpha=0.10, lw=0)
        ax.set_xscale("log"); ax.set_xticks(x); ax.set_xticklabels([str(v) for v in x]); ax.minorticks_off()
        ax.set_xlabel("Casos para estimar la validez de cada ruta"); ax.set_ylabel("Aciertos (de 18)"); ax.set_title(tit)
        ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
        lo = ref["media"] - 0.35; ax.set_ylim(lo, lo + 0.7)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.88)); fig.savefig("figuras/fig_r.pdf"); fig.savefig("figuras/fig_r.png", dpi=200)


def fig_otros():
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35))
    F = J("sens_ref"); x = [p["n_ref"] for p in F]
    for met, lab, st in (("b_z", "$z$ sin contracción", dict(color=G2, ls=":", marker="s")), ("c_mu", "Orden por $\\mu$", dict(color=G1, ls="--", marker="^")),
                         ("d_bayes", "$P$(beca) bayesiana", dict(color=A, ls="-", marker="o"))):
        banda(axs[0], x, F, met, "aciertos", label=lab, ms=3, lw=1.1, **st)
    axs[0].set_xscale("log"); axs[0].set_xticks(x); axs[0].set_xticklabels(["100", "300", "1k", "3k", "200k"]); axs[0].minorticks_off()
    axs[0].set_xlabel("Aspirantes de referencia por ruta"); axs[0].set_ylabel("Aciertos (de 18)"); axs[0].set_title("(a) Tamaño de la referencia")
    axs[0].set_ylim(14.5, 15.2); axs[0].legend(frameon=False, loc="lower right")
    Q = J("sens_calidad"); x = [p["rho_q"] for p in Q]
    for esc, st in (("C1-A", dict(color=G2, ls=":", marker="s")), ("C2-A", dict(color=G1, ls="--", marker="^")),
                    ("C1-B", dict(color=G3, ls="-.", marker="d")), ("C2-B", dict(color=A, ls="-", marker="o"))):
        m = np.array([p[esc]["aciertos"]["media"] for p in Q]); e = np.array([1.96 * p[esc]["aciertos"]["ee"] for p in Q])
        axs[1].plot(x, m, ms=3, lw=1.1, label=esc, **st); axs[1].fill_between(x, m - e, m + e, color=st["color"], alpha=0.10, lw=0)
    axs[1].set_xlabel("Relación calidad de artículos–$\\theta$"); axs[1].set_title("(b) Conteo (C1) frente a ponderado (C2)")
    axs[1].legend(frameon=False, ncol=2, loc="lower right")
    E = J("sens_examen"); x = [p["rho_e"] for p in E]
    for k, lab, st in (("C2-A", "Examen solo requisito (A)", dict(color=G2, ls=":", marker="s")), ("C2-B", "Examen que suma (B)", dict(color=G1, ls="--", marker="^")),
                       ("f_ancla", "Ancla común (NEAT)", dict(color=A, ls="-", marker="o"))):
        m = np.array([p[k]["aciertos"]["media"] for p in E]); e = np.array([1.96 * p[k]["aciertos"]["ee"] for p in E])
        axs[2].plot(x, m, ms=3, lw=1.1, label=lab, **st); axs[2].fill_between(x, m - e, m + e, color=st["color"], alpha=0.10, lw=0)
    axs[2].set_xlabel("Correlación examen presencial–$\\theta$"); axs[2].set_title("(c) Validez del examen presencial")
    axs[2].set_xticks(x); axs[2].legend(frameon=False, loc="upper left")
    for ax in axs: ax.grid(color="#EEEEEE", lw=0.5); ax.set_axisbelow(True)
    fig.tight_layout(); fig.savefig("figuras/fig_otros.pdf"); fig.savefig("figuras/fig_otros.png", dpi=200)


if __name__ == "__main__":
    import os; os.makedirs("figuras", exist_ok=True)
    fig_delta(); fig_calibracion(); fig_r(); fig_otros()
