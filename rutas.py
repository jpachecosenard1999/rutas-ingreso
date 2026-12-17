"""
Biblioteca del estudio: combinar rutas de ingreso con instrumentos distintos.

Rutas: EXANI-III (29 aspirantes), GRE (6) y JCR (6: articulos + examen presencial 0-10, aprueba con 6).
18 becas. Cada aspirante tiene una habilidad verdadera theta (solo conocida en la simulacion).

Metodos comparados (todos deterministas salvo el ELO):
  a  minmax : normalizacion minimo-maximo de los rangos aprobatorios
  b  z      : z equiparada (equipercentil dentro de la ruta), sin contraccion
  c  mu     : orden por mu = r z (media posterior de theta)
  d  bayes  : orden por P(beca) bayesiana; theta_i ~ N(mu_i, sigma_i^2) sorteada una vez por aspirante y replica
  e  elo    : ELO con partidas estocasticas (Thurstone), como en la version anterior
  f0 examen comun sin correccion de medias (el examen entra como segunda medicion para todos)
  f  ancla  : examen presencial comun a todas las rutas como ancla (diseno NEAT), con correccion de medias por ruta
En la ruta JCR, (f0) y (f) usan solo los articulos como medicion de la ruta: el examen entra una sola vez, como ancla.
Todos los analisis usan preparar() y correr(): mismas cohortes y sorteos (semillas por proposito, ver flujo()).
Empates: mismo puntaje en la misma ruta = mismo lugar; si el empate cruza el corte decide una entrevista fijada de antemano.
"""
from dataclasses import dataclass, replace
import numpy as np
from scipy.stats import norm

RUTAS = ("EXANI", "GRE", "JCR")
NR = {"EXANI": 29, "GRE": 6, "JCR": 6}
N, PLAZAS = 41, 18
RUTA = np.array(["EXANI"] * 29 + ["GRE"] * 6 + ["JCR"] * 6)
IDX = {g: np.where(RUTA == g)[0] for g in RUTAS}
RCODE = np.array([0] * 29 + [1] * 6 + [2] * 6)
W_Q = np.array([0, 1.00, 0.75, 0.50, 0.25])
HARM = np.array([0.0] + [sum(1 / k for k in range(1, m + 1)) for m in range(1, 7)])
HIST = {"EXANI": 145, "GRE": 30, "JCR": 30}          # 5 generaciones de historia con ancla (NEAT)


@dataclass(frozen=True)
class Params:
    delta_gre: float = 0.0    # diferencia de medias de theta de la ruta GRE respecto a EXANI (en DE)
    delta_jcr: float = 0.0    # idem ruta JCR
    rho_q: float = 0.5        # relacion calidad de articulos (cuartil y primer autor) - theta
    rho_e: float = 0.8        # correlacion examen presencial - theta

    def delta(self, g):
        return {"EXANI": 0.0, "GRE": self.delta_gre, "JCR": self.delta_jcr}[g]


# ----------------------------------------------------------------------------- generacion
def gen_exani(th, rng):
    return np.clip(np.round(1060 + 70 * (0.9 * th + 0.436 * rng.standard_normal(th.shape))), 700, 1300)


def gen_gre(th, rng):
    return np.clip(np.round(156 + 8 * (0.9 * th + 0.436 * rng.standard_normal(th.shape))), 130, 170)


def gen_exam(th, rng, rho_e):
    return np.clip(np.round(7.4 + 1.4 * (rho_e * th + np.sqrt(1 - rho_e**2) * rng.standard_normal(th.shape)), 1), 0, 10)


def gen_articles(th, rng, rho_q, detalle=False):
    """th: arreglo 1-D. Devuelve (conteo, credito ponderado[, lista de articulos])."""
    m = th.size
    cnt = np.minimum(1 + rng.poisson(np.exp(0.1 + 0.5 * th)), 8)
    owner = np.repeat(np.arange(m), cnt)
    ta = th[owner]
    g = rho_q * ta + np.sqrt(1 - rho_q**2) * rng.standard_normal(owner.size)
    q = np.where(g > 0.674, 1, np.where(g > 0, 2, np.where(g > -0.674, 3, 4)))
    n_aut = rng.choice([1, 2, 3, 4, 5, 6], size=owner.size, p=[0.05, 0.20, 0.30, 0.25, 0.12, 0.08])
    p_first = 1 / (1 + np.exp(-(-0.2 + 1.6 * rho_q * ta)))
    first = (n_aut == 1) | (rng.random(owner.size) < p_first)
    pos = np.where(first, 1, np.minimum(np.floor(2 + rng.random(owner.size) * (n_aut - 1)).astype(int), n_aut))
    cred = np.bincount(owner, weights=W_Q[q] * (1 / pos) / HARM[n_aut], minlength=m)
    if detalle:
        det = [[] for _ in range(m)]
        for a, qq, pp, nn in zip(owner, q, pos, n_aut):
            det[a].append(f"Q{qq}-{pp}/{nn}")
        return cnt.astype(float), cred, det
    return cnt.astype(float), cred


def gen_cohortes(B, rng, p: Params):
    """B cohortes de 41 aspirantes. Todos presentan el examen presencial (lo usan solo JCR y el metodo con ancla)."""
    th = rng.standard_normal((B, N))
    th[:, IDX["GRE"]] += p.delta_gre
    th[:, IDX["JCR"]] += p.delta_jcr
    d = {"theta": th}
    nan = np.full((B, N), np.nan)
    d["exani"] = nan.copy(); d["exani"][:, IDX["EXANI"]] = gen_exani(th[:, IDX["EXANI"]], rng)
    d["gre"] = nan.copy(); d["gre"][:, IDX["GRE"]] = gen_gre(th[:, IDX["GRE"]], rng)
    c, w = gen_articles(th[:, IDX["JCR"]].ravel(), rng, p.rho_q)
    d["jcr_n"] = nan.copy(); d["jcr_n"][:, IDX["JCR"]] = c.reshape(B, -1)
    d["jcr_p"] = nan.copy(); d["jcr_p"][:, IDX["JCR"]] = w.reshape(B, -1)
    d["exam"] = gen_exam(th, rng, p.rho_e)
    d["entrevista"] = 0.5 * th + np.sqrt(0.75) * rng.standard_normal((B, N))   # criterio de desempate fijado de antemano
    return d


# ----------------------------------------------------------------------------- equiparacion
class Equiparador:
    """Puntaje -> z normal con el rango percentil de punto medio en una poblacion de referencia."""

    def __init__(self, ref):
        self.ref = np.sort(np.asarray(ref, float)); self.n = self.ref.size

    def z(self, x):
        x = np.asarray(x, float)
        lo = np.searchsorted(self.ref, x, "left"); hi = np.searchsorted(self.ref, x, "right")
        pr = (lo + 0.5 * (hi - lo)) / self.n
        return norm.ppf(np.clip(pr, 0.5 / self.n, 1 - 0.5 / self.n))


def muestra_ruta(g, n, rng, p: Params):
    th = rng.standard_normal(n) + p.delta(g)
    out = {"theta": th, "exam": gen_exam(th, rng, p.rho_e)}
    if g == "EXANI": out["x"] = gen_exani(th, rng)
    elif g == "GRE": out["x"] = gen_gre(th, rng)
    else: out["n"], out["p"] = gen_articles(th, rng, p.rho_q)
    return out


class Escalas:
    """Equiparadores por ruta construidos con una referencia historica de n_ref aspirantes por ruta."""

    def __init__(self, n_ref, rng, p: Params):
        R = {g: muestra_ruta(g, n_ref, rng, p) for g in RUTAS}
        self.eq = {"EXANI": Equiparador(R["EXANI"]["x"]), "GRE": Equiparador(R["GRE"]["x"]),
                   "C1": Equiparador(R["JCR"]["n"]), "C2": Equiparador(R["JCR"]["p"]),
                   "EXJ": Equiparador(R["JCR"]["exam"])}
        zj = self.eq["EXJ"].z(R["JCR"]["exam"])
        self.eq["C1B"] = Equiparador(self.eq["C1"].z(R["JCR"]["n"]) + zj)
        self.eq["C2B"] = Equiparador(self.eq["C2"].z(R["JCR"]["p"]) + zj)
        ex = R["EXANI"]["exam"]                                     # el ancla se estandariza en la ruta EXANI
        self.a_mean, self.a_sd = ex.mean(), ex.std()

    def z_jcr(self, cnt, cred, exam, caso, examen):
        key = "C1" if caso == 1 else "C2"
        z = self.eq[key].z(cnt if caso == 1 else cred)
        if examen == "B":
            z = self.eq[key + "B"].z(z + self.eq["EXJ"].z(exam)); key += "B"
        return z, key

    def ancla(self, exam):
        return (exam - self.a_mean) / self.a_sd


def validez(esc: Escalas, rng, p: Params, n=200_000):
    """r = corr(z, theta) dentro de cada ruta (y del ancla en la ruta EXANI), en una muestra grande."""
    r = {}
    m = muestra_ruta("EXANI", n, rng, p)
    r["EXANI"] = np.corrcoef(esc.eq["EXANI"].z(m["x"]), m["theta"])[0, 1]
    r["ANCLA"] = np.corrcoef(esc.ancla(m["exam"]), m["theta"])[0, 1]
    m = muestra_ruta("GRE", n, rng, p)
    r["GRE"] = np.corrcoef(esc.eq["GRE"].z(m["x"]), m["theta"])[0, 1]
    m = muestra_ruta("JCR", n, rng, p)
    for caso in (1, 2):
        for ex in ("A", "B"):
            z, key = esc.z_jcr(m["n"], m["p"], m["exam"], caso, ex)
            r[key] = np.corrcoef(z, m["theta"])[0, 1]
    return r


# ----------------------------------------------------------------------------- escenarios
def puntuar(d, esc: Escalas, r, caso, examen):
    """z equiparada, validez r por aspirante y elegibilidad, arreglos (B, N)."""
    B = d["theta"].shape[0]
    z = np.zeros((B, N)); rr = np.zeros((B, N))
    i = IDX["EXANI"]; z[:, i] = esc.eq["EXANI"].z(d["exani"][:, i]); rr[:, i] = r["EXANI"]
    i = IDX["GRE"]; z[:, i] = esc.eq["GRE"].z(d["gre"][:, i]); rr[:, i] = r["GRE"]
    i = IDX["JCR"]
    zj, key = esc.z_jcr(d["jcr_n"][:, i], d["jcr_p"][:, i], d["exam"][:, i], caso, examen)
    z[:, i] = zj; rr[:, i] = r[key]
    eleg = np.ones((B, N), bool); eleg[:, i] = d["exam"][:, i] >= 6
    return z, rr, eleg


def minmax(d, caso, examen):
    B = d["theta"].shape[0]
    s = np.zeros((B, N))
    i = IDX["EXANI"]; s[:, i] = (d["exani"][:, i] - 700) / 600
    i = IDX["GRE"]; s[:, i] = (d["gre"][:, i] - 130) / 40
    i = IDX["JCR"]
    x = d["jcr_n"][:, i] if caso == 1 else d["jcr_p"][:, i]
    sj = x / np.maximum(x.max(1, keepdims=True), 1e-9)
    if examen == "B":
        sj = (sj + np.clip((d["exam"][:, i] - 6) / 4, 0, 1)) / 2
    s[:, i] = sj
    return s


def p_beca(mu, sd, eleg, rng, M=2000, chunk=50):
    """P(theta_i entre las 18 mayores) con theta ~ N(mu, sd^2), un sorteo por aspirante y replica.
    Aspirantes con el mismo (ruta, mu, sd) reciben el promedio de su grupo (empates deterministas)."""
    B = mu.shape[0]; P = np.zeros((B, N))
    for s in range(0, B, chunk):
        m_, s_, e_ = mu[s:s + chunk], sd[s:s + chunk], eleg[s:s + chunk]
        th = m_[:, None, :] + s_[:, None, :] * rng.standard_normal((m_.shape[0], M, N))
        th = np.where(e_[:, None, :], th, -np.inf)
        thr = -np.partition(-th, PLAZAS - 1, axis=2)[:, :, PLAZAS - 1]
        P[s:s + chunk] = (th >= thr[:, :, None]).mean(1)
    P = np.where(eleg, P, 0.0)
    for b in range(B):                                   # promedio por grupo de empate
        key = np.round(mu[b], 10) + 1000 * RCODE + 0.001 * np.round(sd[b], 6)
        _, inv = np.unique(key, return_inverse=True)
        P[b] = (np.bincount(inv, P[b]) / np.bincount(inv))[inv]
    return P


def seleccionar(claves, eleg, entrevista):
    """claves: lista de arreglos (B, N), de mayor a menor prioridad (mas alto = mejor).
    Orden lexicografico; la entrevista solo decide si todo lo demas empata. Devuelve seleccion, lugar y empate en el corte."""
    B = eleg.shape[0]
    big = [np.where(eleg, k, -np.inf) for k in claves]
    keys = [-entrevista] + [-k for k in reversed(big)]
    order = np.lexsort(keys, axis=-1)
    rank = np.empty((B, N), int); np.put_along_axis(rank, order, np.arange(1, N + 1)[None, :].repeat(B, 0), axis=1)
    sel = (rank <= PLAZAS) & eleg
    k18 = np.take_along_axis(big[0], order[:, PLAZAS - 1:PLAZAS], 1)[:, 0]
    k19 = np.take_along_axis(big[0], order[:, PLAZAS:PLAZAS + 1], 1)[:, 0]
    empate = np.isfinite(k19) & (k18 == k19)
    return sel, rank, empate


def oraculo(theta, eleg):
    t = np.where(eleg, theta, -np.inf)
    order = np.argsort(-t, axis=1)
    top = np.zeros_like(eleg); np.put_along_axis(top, order[:, :PLAZAS], True, axis=1)
    return top & eleg


def metricas(sel, top):
    out = {"aciertos": (sel & top).sum(1)}
    for g in RUTAS:
        out[f"becas_{g}"] = sel[:, IDX[g]].sum(1)
        out[f"oraculo_{g}"] = top[:, IDX[g]].sum(1)
        out[f"aciertos_{g}"] = (sel & top)[:, IDX[g]].sum(1)
    return out


def tpr_ruta(mm):
    """Igualdad de oportunidades: fraccion de los aspirantes del selector perfecto que obtienen beca, por ruta."""
    return {g: float(mm[f"aciertos_{g}"].sum() / max(mm[f"oraculo_{g}"].sum(), 1)) for g in RUTAS}


def calibracion(P, top, eleg, ruta=True):
    """Curva de calibracion por deciles, Brier y, por ruta, P(beca) media anunciada frente a la tasa real."""
    pp, y = P[eleg], top[eleg].astype(float)
    bins = np.clip((pp * 10).astype(int), 0, 9)
    out = {"brier": float(((pp - y) ** 2).mean()),
           "curva": [[float(pp[bins == k].mean()), float(y[bins == k].mean()), int((bins == k).sum())] for k in range(10) if (bins == k).sum() > 0]}
    if ruta:
        rc = RCODE[None, :].repeat(P.shape[0], 0)[eleg]
        out["por_ruta"] = {}
        for k, g in enumerate(RUTAS):
            pg, yg = pp[rc == k], y[rc == k]
            bg = np.clip((pg * 5).astype(int), 0, 4)                 # quintiles de probabilidad dentro de la ruta
            out["por_ruta"][g] = {"p_media": float(pg.mean()), "tasa_real": float(yg.mean()), "brier": float(((pg - yg) ** 2).mean()),
                                  "curva": [[float(pg[bg == j].mean()), float(yg[bg == j].mean()), int((bg == j).sum())] for j in range(5) if (bg == j).sum() > 0]}
    return out


def flujo(*k):
    """Generador con su propia semilla por proposito: las mismas cohortes y sorteos en todos los analisis."""
    return np.random.default_rng([2026, *k])


# ----------------------------------------------------------------------------- ELO
I_, J_ = np.triu_indices(N, 1)


def elo(mu, sd, eleg, rng, T, K=32, R0=1500, chunk=100):
    """Torneos todos contra todos con actuacion aleatoria (Thurstone). Devuelve ratings (B, T, N)."""
    B = mu.shape[0]; out = np.zeros((B, T, N)); P = I_.size
    for s in range(0, B, chunk):
        b = min(chunk, B - s); n = b * T
        m_ = np.repeat(mu[s:s + b], T, 0); s_ = np.repeat(sd[s:s + b], T, 0); a_ = np.repeat(eleg[s:s + b], T, 0).astype(float)
        R = np.full((n, N), float(R0)); rows = np.arange(n)
        perms = np.argsort(rng.random((n, P)), axis=1)
        for t in range(P):
            p = perms[:, t]; i, j = I_[p], J_[p]
            S = (m_[rows, i] + s_[rows, i] * rng.standard_normal(n) > m_[rows, j] + s_[rows, j] * rng.standard_normal(n)).astype(float)
            ri, rj = R[rows, i], R[rows, j]
            dl = K * (S - 1 / (1 + 10 ** ((rj - ri) / 400))) * a_[rows, i] * a_[rows, j]
            R[rows, i] = ri + dl; R[rows, j] = rj - dl
        out[s:s + b] = R.reshape(b, T, N)
    return out


# ----------------------------------------------------------------------------- ancla comun (NEAT)
def medias_por_ancla(esc: Escalas, r_ancla, rng, p: Params, B):
    """Estimacion de la media de theta de cada ruta con el examen comun en la historia (HIST aspirantes por ruta)."""
    m = np.zeros((B, 3))
    for k, g in enumerate(RUTAS):
        th = rng.standard_normal((B, HIST[g])) + p.delta(g)
        a = esc.ancla(gen_exam(th, rng, p.rho_e))
        m[:, k] = a.mean(1) / r_ancla
    m -= m[:, [0]]                                        # escala fijada en la ruta EXANI
    return m


def posterior_ancla(d, esc: Escalas, r, caso, m_hat):
    """Media y DE posterior de theta con la puntuacion de la ruta (sin examen) y el examen comun como segunda medicion.
    m_hat: medias por ruta (B, 3); con ceros no se corrigen las diferencias entre rutas."""
    B = d["theta"].shape[0]
    z, rr, eleg = puntuar(d, esc, r, caso, "A")          # la ruta JCR usa solo articulos; el examen entra como ancla
    rA = r["ANCLA"]
    a = esc.ancla(d["exam"])
    m = m_hat[:, RCODE]
    p1 = rr**2 / (1 - rr**2); p2 = rA**2 / (1 - rA**2)
    prec = 1 + p1 + p2
    mean = (m + p1 * (m + z / rr) + p2 * (a / rA)) / prec
    return mean, 1 / np.sqrt(prec), eleg


def resumen(x):
    x = np.asarray(x, float); n = x.size
    se = x.std(ddof=1) / np.sqrt(n)
    return {"media": float(x.mean()), "ee": float(se), "ic_lo": float(x.mean() - 1.96 * se), "ic_hi": float(x.mean() + 1.96 * se)}


# ----------------------------------------------------------------------------- analisis comun
REF_N = 200_000


def preparar(p: Params, B):
    """Escalas, validez, cohortes y medias del ancla con las mismas semillas en todos los analisis.
    Con los mismos parametros, cualquier analisis reproduce exactamente las cohortes de la comparacion principal."""
    esc = Escalas(REF_N, flujo(1), p)
    r = validez(esc, flujo(2), p)
    d = gen_cohortes(B, flujo(3), p)
    m_hat = medias_por_ancla(esc, r["ANCLA"], flujo(4), p, B)
    return esc, r, d, m_hat


def correr(d, esc, r, m_hat, caso, ex, metodos=("a", "b", "c", "d", "e", "f0", "f"), T_ELO=20, M=2000):
    """Selecciones de cada metodo en un escenario. Cada sorteo usa su propia semilla (numeros aleatorios comunes)."""
    xc = {"A": 0, "B": 1}[ex]
    z, rr, eleg = puntuar(d, esc, r, caso, ex)
    mu, sd = rr * z, np.sqrt(1 - rr**2)
    ent = d["entrevista"]
    out = {"eleg": eleg, "top": oraculo(d["theta"], eleg), "mu": mu, "sd": sd, "sels": {}, "P": {}}
    S = out["sels"]
    if "a" in metodos: S["a_minmax"] = seleccionar([minmax(d, caso, ex)], eleg, ent)
    if "b" in metodos: S["b_z"] = seleccionar([z], eleg, ent)
    if "c" in metodos: S["c_mu"] = seleccionar([mu], eleg, ent)
    if "d" in metodos:
        P = p_beca(mu, sd, eleg, flujo(5, caso, xc, 0), M=M); out["P"]["bayes"] = P
        S["d_bayes"] = seleccionar([P, mu], eleg, ent)
    if "e" in metodos:
        R = elo(mu, sd, eleg, flujo(6, caso, xc), T_ELO); Rm = R.mean(1); out["R"] = Rm
        rk = np.argsort(np.argsort(-np.where(eleg[:, None, :], R, -np.inf), axis=2), axis=2) + 1
        out["P"]["elo"] = ((rk <= PLAZAS) & eleg[:, None, :]).mean(1)
        S["e_elo"] = seleccionar([Rm], eleg, ent)
    for k, code, mh in (("f0", 2, np.zeros_like(m_hat)), ("f", 1, m_hat)):
        if k in metodos:
            mA, sA, eA = posterior_ancla(d, esc, r, caso, mh)      # la ruta JCR entra solo con articulos; el examen, una vez, como ancla
            PA = p_beca(mA, sA, eA, flujo(5, caso, 9, code), M=M)
            nm = "f0_examen_comun" if k == "f0" else "f_ancla"
            out["P"][nm] = PA
            S[nm] = seleccionar([PA, mA], eA, ent)
    return out
