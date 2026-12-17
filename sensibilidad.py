"""Barridos de sensibilidad (escenario C2-B salvo que se indique). 1000 cohortes por punto.
Todos usan las mismas cohortes y sorteos que la comparacion principal (preparar/correr en rutas.py):
en su punto base reproducen exactamente la Tabla 2, y entre puntos hay numeros aleatorios comunes."""
import json, time, sys
import numpy as np
from rutas import *

B = 1000


def evalua(sels, top):
    out = {}
    for k, s in sels.items():
        mm = metricas(s[0], top)
        out[k] = {m: resumen(v) for m, v in mm.items() if not m.startswith("aciertos_")}
        out[k]["igualdad_oportunidades"] = tpr_ruta(mm)
        out[k]["raw_aciertos"] = mm["aciertos"].astype(int).tolist()
    return out


def barrido_delta():
    """Diferencia de medias de theta de las rutas GRE y JCR respecto a EXANI."""
    out = []
    for delta in np.round(np.arange(-1, 1.01, 0.25), 2):
        p = Params(delta_gre=delta, delta_jcr=delta)
        esc, r, d, mh = preparar(p, B)
        o = correr(d, esc, r, mh, 2, "B", metodos=("a", "c", "d", "e", "f0", "f"))
        res = evalua(o["sels"], o["top"])
        res["oraculo"] = {g: resumen(o["top"][:, IDX[g]].sum(1)) for g in RUTAS}
        res["m_hat"] = {"GRE": resumen(mh[:, 1]), "JCR": resumen(mh[:, 2])}
        res["calibracion"] = {nm: calibracion(P, o["top"], o["eleg"]) for nm, P in o["P"].items()}
        out.append({"delta": float(delta), **res})
        print("delta", delta, flush=True)
    return out


def barrido_r_estimada(caso=2, examen="B"):
    """r estimada con n casos: sin restriccion, solo admitidos, y admitidos con correccion de Thorndike (Caso 2)."""
    p = Params()
    esc, r, d, mh = preparar(p, B)
    vr = flujo(22)
    V = {}
    kj = f"C{caso}" + ("B" if examen == "B" else "")
    for g in RUTAS:
        m = muestra_ruta(g, 200_000, vr, p)
        zz = esc.z_jcr(m["n"], m["p"], m["exam"], caso, examen)[0] if g == "JCR" else esc.eq[g].z(m["x"])
        V[g] = (zz, m["theta"])
    z, rr_true, eleg = puntuar(d, esc, r, caso, examen)
    top = oraculo(d["theta"], eleg); ent = d["entrevista"]
    xc = {"A": 0, "B": 1}[examen]
    tasa = PLAZAS / N
    out = []
    for n in (15, 30, 45, 60, 100, 200):
        fila = {"n": n}
        for km, modo in enumerate(("sin_restriccion", "admitidos", "admitidos_thorndike")):
            rng = flujo(23, n, km)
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
            P = p_beca(mu, sd, eleg, flujo(5, caso, xc, 0))
            fila[modo] = evalua({"c_mu": seleccionar([mu], eleg, ent), "d_bayes": seleccionar([P, mu], eleg, ent)}, top)
            fila[modo]["r_hat"] = {g: resumen(rh[:, k]) for k, g in enumerate(RUTAS)}
        out.append(fila)
        print("n", n, flush=True)
    o = correr(d, esc, r, mh, caso, examen, metodos=("c", "d"))
    return {"escenario": f"C{caso}-{examen}", "r_verdadera": {g: float(r[k]) for g, k in (("EXANI", "EXANI"), ("GRE", "GRE"), ("JCR", kj))},
            "con_r_verdadera": evalua(o["sels"], o["top"]), "puntos": out}


def barrido_ref():
    """Tamano de la poblacion de referencia por ruta para la equiparacion (r se toma como conocida)."""
    p = Params()
    esc_big, r, d, mh = preparar(p, B)
    out = []
    for n_ref in (100, 300, 1000, 3000, 200_000):
        if n_ref == 200_000:
            z, rr, eleg = puntuar(d, esc_big, r, 2, "B")
        else:
            er = flujo(33, n_ref)
            z = np.zeros((B, N)); rr = np.zeros((B, N)); eleg = np.zeros((B, N), bool)
            for b in range(B):
                e = Escalas(n_ref, er, p)
                db = {k: v[b:b + 1] for k, v in d.items()}
                zb, rb, eb = puntuar(db, e, r, 2, "B")
                z[b], rr[b], eleg[b] = zb[0], rb[0], eb[0]
        mu, sd = rr * z, np.sqrt(1 - rr**2)
        top = oraculo(d["theta"], eleg); ent = d["entrevista"]
        P = p_beca(mu, sd, eleg, flujo(5, 2, 1, 0))
        sels = {"b_z": seleccionar([z], eleg, ent), "c_mu": seleccionar([mu], eleg, ent), "d_bayes": seleccionar([P, mu], eleg, ent)}
        out.append({"n_ref": n_ref, **evalua(sels, top)})
        print("n_ref", n_ref, flush=True)
    return out


def barrido_calidad():
    """Relacion calidad de articulos - theta (0 a 0.5): conteo frente a ponderado, examen A y B."""
    out = []
    for rq in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        p = Params(rho_q=rq)
        esc, r, d, mh = preparar(p, B)
        fila = {"rho_q": rq, "r": {k: float(v) for k, v in r.items()}}
        for caso in (1, 2):
            for ex in ("A", "B"):
                o = correr(d, esc, r, mh, caso, ex, metodos=("c", "d"))
                fila[f"C{caso}-{ex}"] = evalua(o["sels"], o["top"])
        out.append(fila)
        print("rho_q", rq, flush=True)
    return out


def barrido_examen():
    """Correlacion examen presencial - theta (0.5 a 0.8): examen A frente a B (Caso 2) y ancla comun."""
    out = []
    for re_ in (0.5, 0.6, 0.7, 0.8):
        p = Params(rho_e=re_)
        esc, r, d, mh = preparar(p, B)
        fila = {"rho_e": re_, "r": {k: float(v) for k, v in r.items()}}
        for ex in ("A", "B"):
            o = correr(d, esc, r, mh, 2, ex, metodos=("c", "d", "f0", "f") if ex == "B" else ("c", "d"))
            fila[f"C2-{ex}"] = evalua(o["sels"], o["top"])
        out.append(fila)
        print("rho_e", re_, flush=True)
    return out


if __name__ == "__main__":
    t0 = time.time()
    quien = sys.argv[1:] or ["delta", "r", "r_c1a", "ref", "calidad", "examen"]
    fn = {"delta": barrido_delta, "r": barrido_r_estimada, "r_c1a": lambda: barrido_r_estimada(1, "A"), "ref": barrido_ref, "calidad": barrido_calidad, "examen": barrido_examen}
    for q in quien:
        res = fn[q]()
        with open(f"resultados/sens_{q}.json", "w") as f:
            json.dump(res, f, indent=1)
        print(q, "listo", f"{time.time() - t0:.0f}s", flush=True)
