"""Barridos de sensibilidad (escenario C2-B salvo que se indique). 500 cohortes por punto, numeros aleatorios comunes."""
import json, time, sys
import numpy as np
from rutas import *

SEED = 2026
B = 500


def evalua(d, sels, top):
    out = {}
    for k, s in sels.items():
        mm = metricas(s[0], top)
        out[k] = {m: resumen(v) for m, v in mm.items()}
        out[k]["raw_aciertos"] = mm["aciertos"].astype(int).tolist()
    return out


def barrido_delta():
    """Diferencia de medias de theta de las rutas GRE y JCR respecto a EXANI."""
    out = []
    for delta in np.arange(-1, 1.01, 0.25):
        p = Params(delta_gre=delta, delta_jcr=delta)
        esc = Escalas(200_000, np.random.default_rng([SEED, 10]), p)
        r = validez(esc, np.random.default_rng([SEED, 11]), p)
        rng = np.random.default_rng([SEED, 12])
        d = gen_cohortes(B, rng, p)
        z, rr, eleg = puntuar(d, esc, r, 2, "B"); mu, sd = rr * z, np.sqrt(1 - rr**2)
        top = oraculo(d["theta"], eleg); ent = d["entrevista"]
        P = p_beca(mu, sd, eleg, rng)
        Rm = elo(mu, sd, eleg, rng, 20).mean(1)
        mh = medias_por_ancla(esc, r["ANCLA"], rng, p, B)
        m0, s0, e0 = posterior_ancla(d, esc, r, 2, np.zeros_like(mh))
        m1, s1, e1 = posterior_ancla(d, esc, r, 2, mh)
        sels = {"a_minmax": seleccionar([minmax(d, 2, "B")], eleg, ent),
                "c_mu": seleccionar([mu], eleg, ent),
                "d_bayes": seleccionar([P, mu], eleg, ent),
                "e_elo": seleccionar([Rm], eleg, ent),
                "f0_examen_comun": seleccionar([p_beca(m0, s0, e0, rng), m0], e0, ent),
                "f_ancla": seleccionar([p_beca(m1, s1, e1, rng), m1], e1, ent)}
        res = evalua(d, sels, top)
        res["oraculo"] = {g: resumen(top[:, IDX[g]].sum(1)) for g in RUTAS}
        res["m_hat"] = {"GRE": resumen(mh[:, 1]), "JCR": resumen(mh[:, 2])}
        out.append({"delta": float(delta), **res})
        print("delta", delta, flush=True)
    return out


def barrido_r_estimada(caso=2, examen="B"):
    """r estimada con n casos: sin restriccion, solo admitidos, y admitidos con correccion de Thorndike (Caso 2)."""
    p = Params()
    esc = Escalas(200_000, np.random.default_rng([SEED, 20]), p)
    r = validez(esc, np.random.default_rng([SEED, 21]), p)
    vr = np.random.default_rng([SEED, 22])
    V = {}                                              # muestras grandes (z, theta) por ruta
    kj = f"C{caso}" + ("B" if examen == "B" else "")
    for g, key in (("EXANI", "EXANI"), ("GRE", "GRE"), ("JCR", kj)):
        m = muestra_ruta(g, 200_000, vr, p)
        if g == "JCR":
            zz, _ = esc.z_jcr(m["n"], m["p"], m["exam"], caso, examen)
        else:
            zz = esc.eq[g].z(m["x"])
        V[g] = (zz, m["theta"])
    rng = np.random.default_rng([SEED, 23])
    d = gen_cohortes(B, rng, p)
    z, rr_true, eleg = puntuar(d, esc, r, caso, examen)
    top = oraculo(d["theta"], eleg); ent = d["entrevista"]
    tasa = PLAZAS / N
    out = []
    for n in (15, 30, 45, 60, 100, 200):
        fila = {"n": n}
        for modo in ("sin_restriccion", "admitidos", "admitidos_thorndike"):
            rh = np.zeros((B, 3))
            for k, g in enumerate(RUTAS):
                zz, th = V[g]
                for b in range(B):
                    if modo == "sin_restriccion":
                        ii = rng.integers(0, zz.size, n)
                        rh[b, k] = np.corrcoef(zz[ii], th[ii])[0, 1]
                    else:
                        mtot = int(np.ceil(n / tasa)); ii = rng.integers(0, zz.size, mtot)
                        zi, ti = zz[ii], th[ii]
                        adm = np.argsort(-zi)[:n]
                        rr_ = np.corrcoef(zi[adm], ti[adm])[0, 1]
                        if modo == "admitidos_thorndike":
                            u = zi.std() / zi[adm].std()
                            rr_ = rr_ * u / np.sqrt(1 - rr_**2 + rr_**2 * u**2)
                        rh[b, k] = rr_
            rh = np.clip(np.nan_to_num(rh, nan=0.05), 0.05, 0.98)
            rr = rh[:, RCODE]
            mu, sd = rr * z, np.sqrt(1 - rr**2)
            P = p_beca(mu, sd, eleg, rng, M=1000)
            sels = {"c_mu": seleccionar([mu], eleg, ent), "d_bayes": seleccionar([P, mu], eleg, ent)}
            fila[modo] = evalua(d, sels, top)
            fila[modo]["r_hat"] = {g: resumen(rh[:, k]) for k, g in enumerate(RUTAS)}
        out.append(fila)
        print("n", n, flush=True)
    mu, sd = rr_true * z, np.sqrt(1 - rr_true**2)
    P = p_beca(mu, sd, eleg, rng, M=1000)
    ref = evalua(d, {"c_mu": seleccionar([mu], eleg, ent), "d_bayes": seleccionar([P, mu], eleg, ent)}, top)
    return {"escenario": f"C{caso}-{examen}", "r_verdadera": {g: float(r[k]) for g, k in (("EXANI", "EXANI"), ("GRE", "GRE"), ("JCR", kj))},
            "con_r_verdadera": ref, "puntos": out}


def barrido_ref():
    """Tamano de la poblacion de referencia por ruta para la equiparacion (r se toma como conocida)."""
    p = Params()
    esc_big = Escalas(200_000, np.random.default_rng([SEED, 30]), p)
    r = validez(esc_big, np.random.default_rng([SEED, 31]), p)
    out = []
    for n_ref in (100, 300, 1000, 3000, 200_000):
        rng = np.random.default_rng([SEED, 32])
        d = gen_cohortes(B, rng, p)
        if n_ref == 200_000:
            z, rr, eleg = puntuar(d, esc_big, r, 2, "B")
        else:
            er = np.random.default_rng([SEED, 33, n_ref])
            z = np.zeros((B, N)); rr = np.zeros((B, N)); eleg = np.zeros((B, N), bool)
            for b in range(B):
                e = Escalas(n_ref, er, p)
                db = {k: v[b:b + 1] for k, v in d.items()}
                zb, rb, eb = puntuar(db, e, r, 2, "B")
                z[b], rr[b], eleg[b] = zb[0], rb[0], eb[0]
        mu, sd = rr * z, np.sqrt(1 - rr**2)
        top = oraculo(d["theta"], eleg); ent = d["entrevista"]
        P = p_beca(mu, sd, eleg, rng, M=1000)
        sels = {"b_z": seleccionar([z], eleg, ent), "c_mu": seleccionar([mu], eleg, ent), "d_bayes": seleccionar([P, mu], eleg, ent)}
        out.append({"n_ref": n_ref, **evalua(d, sels, top)})
        print("n_ref", n_ref, flush=True)
    return out


def barrido_calidad():
    """Relacion calidad de articulos - theta (0 a 0.5): conteo frente a ponderado, examen A y B."""
    out = []
    for rq in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        p = Params(rho_q=rq)
        esc = Escalas(100_000, np.random.default_rng([SEED, 40]), p)
        r = validez(esc, np.random.default_rng([SEED, 41]), p, n=100_000)
        rng = np.random.default_rng([SEED, 42])
        d = gen_cohortes(B, rng, p)
        fila = {"rho_q": rq, "r": {k: float(v) for k, v in r.items()}}
        for caso in (1, 2):
            for ex in ("A", "B"):
                z, rr, eleg = puntuar(d, esc, r, caso, ex); mu, sd = rr * z, np.sqrt(1 - rr**2)
                top = oraculo(d["theta"], eleg)
                P = p_beca(mu, sd, eleg, rng, M=1000)
                fila[f"C{caso}-{ex}"] = evalua(d, {"d_bayes": seleccionar([P, mu], eleg, d["entrevista"])}, top)["d_bayes"]
        out.append(fila)
        print("rho_q", rq, flush=True)
    return out


def barrido_examen():
    """Correlacion examen presencial - theta (0.5 a 0.8): examen A frente a B (Caso 2) y ancla comun."""
    out = []
    for re_ in (0.5, 0.6, 0.7, 0.8):
        p = Params(rho_e=re_)
        esc = Escalas(100_000, np.random.default_rng([SEED, 50]), p)
        r = validez(esc, np.random.default_rng([SEED, 51]), p, n=100_000)
        rng = np.random.default_rng([SEED, 52])
        d = gen_cohortes(B, rng, p)
        fila = {"rho_e": re_, "r": {k: float(v) for k, v in r.items()}}
        for ex in ("A", "B"):
            z, rr, eleg = puntuar(d, esc, r, 2, ex); mu, sd = rr * z, np.sqrt(1 - rr**2)
            top = oraculo(d["theta"], eleg)
            P = p_beca(mu, sd, eleg, rng, M=1000)
            fila[f"C2-{ex}"] = evalua(d, {"d_bayes": seleccionar([P, mu], eleg, d["entrevista"])}, top)["d_bayes"]
        mh = medias_por_ancla(esc, r["ANCLA"], rng, p, B)
        m1, s1, e1 = posterior_ancla(d, esc, r, 2, mh)
        top = oraculo(d["theta"], e1)
        fila["f_ancla"] = evalua(d, {"f": seleccionar([p_beca(m1, s1, e1, rng, M=1000), m1], e1, d["entrevista"])}, top)["f"]
        out.append(fila)
        print("rho_e", re_, flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    quien = sys.argv[1:] or ["delta", "r", "ref", "calidad", "examen"]
    fn = {"delta": barrido_delta, "r": barrido_r_estimada, "r_c1a": lambda: barrido_r_estimada(1, "A"), "ref": barrido_ref, "calidad": barrido_calidad, "examen": barrido_examen}
    for q in quien:
        res = fn[q]()
        with open(f"resultados/sens_{q}.json", "w") as f:
            json.dump(res, f, indent=1)
        print(q, "listo", f"{time.time() - t0:.0f}s", flush=True)
