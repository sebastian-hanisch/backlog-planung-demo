"""Szenario: Einstellungen, Backlog-Erzeugung (Story Points, WSJF-Bewertung, Abhängigkeiten) und Velocity-Historie.

Alles Erfundene ist hier zu finden: Verteilung der Story Points, der Bewertungsstufen, Aufbau der Abhängigkeiten (Epics) und der
wahre Prozess hinter der Velocity. Zufall nur über `numpy.random.default_rng(seed)`; die Ströme können sich zwischen numpy-Versionen
ändern, die Tests prüfen deshalb Bänder und Eigenschaften, keine Einzelwerte."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr

import blp_constants as C

COMPONENTS = ("Geschäftswert", "Zeitkritikalität", "Risikominderung")


@dataclass(frozen=True)
class Settings:
    n: int = C.DEFAULT_N
    dep: float = C.DEFAULT_DEP
    enabler: float = C.DEFAULT_ENABLER
    big: int = C.DEFAULT_BIG
    corr: float = C.DEFAULT_CORR
    seed: int = C.DEFAULT_SEED
    w_bv: float = C.DEFAULT_W
    w_tc: float = C.DEFAULT_W
    w_rr: float = C.DEFAULT_W
    p: int = C.DEFAULT_P
    alpha: int = C.DEFAULT_ALPHA
    cap: int = C.DEFAULT_CAP
    k: int = C.DEFAULT_K
    hist: int = C.DEFAULT_HIST
    cv: int = C.DEFAULT_CV
    growth: int = C.DEFAULT_GROWTH

    @property
    def weights(self) -> tuple:
        return (self.w_bv, self.w_tc, self.w_rr)


@dataclass(frozen=True)
class Instance:
    """Ein Backlog. `comps[i]` = (Geschäftswert, Zeitkritikalität, Risikominderung) auf der WSJF-Skala, `own[i]` = Faktor auf den
    Eigenwert (1, oder der Blocker-Faktor bei Items, die andere blockieren), `preds[i]` = Indizes der Vorgänger (alle kleiner als i)."""

    sp: tuple
    comps: tuple
    own: tuple
    preds: tuple
    epic: tuple

    @property
    def n(self) -> int:
        return len(self.sp)

    def key(self, i: int) -> str:
        return f"BL-{i + 1}"


def item_values(inst: Instance, weights) -> np.ndarray:
    """Wert je Item = Eigenwertfaktor x gewichtete Summe der drei Bewertungsteile (Zähler von WSJF)."""
    comps = np.array(inst.comps, dtype=float)
    return np.round(np.array(inst.own) * (comps @ np.array(weights, dtype=float)), 6)


def make_instance(n: int, dep: float, enabler: float, big: int, corr: float, seed: int) -> Instance:
    rng = np.random.default_rng(seed)
    is_big = rng.random(n) < big / 100.0
    sp_small = rng.choice(C.SP_SMALL, size=n, p=C.SP_SMALL_P)
    sp_big = rng.choice(C.SP_BIG, size=n, p=C.SP_BIG_P)
    sp = np.where(is_big, sp_big, sp_small).astype(int)
    lsp = np.log(sp)
    sd = lsp.std()
    z_sp = (lsp - lsp.mean()) / sd if sd > 0 else np.zeros(n)
    shared = rng.standard_normal(n)
    cdf = np.cumsum(C.SCALE_P)
    comps = np.zeros((n, 3), dtype=int)
    for c in range(3):
        e = np.sqrt(0.5) * shared + np.sqrt(0.5) * rng.standard_normal(n)
        latent = corr * z_sp + np.sqrt(1.0 - corr**2) * e
        idx = np.minimum(np.searchsorted(cdf, ndtr(latent)), len(C.SCALE) - 1)
        comps[:, c] = np.array(C.SCALE)[idx]
    # Epics: aufeinanderfolgende Blöcke von 5 bis 10 Items; jeder Vorgänger wird zu 70 % im eigenen Epic gesucht (Anteil im Ergebnis niedriger)
    epic = np.zeros(n, dtype=int)
    start = np.zeros(n, dtype=int)
    i, e_id = 0, 0
    while i < n:
        size = int(rng.integers(5, 11))
        epic[i:i + size] = e_id
        start[i:i + size] = i
        i += size
        e_id += 1
    preds: list = [[] for _ in range(n)]
    for j in range(1, n):
        for _ in range(min(int(rng.poisson(dep)), j)):
            if rng.random() < 0.7 and j > start[j]:
                p = int(rng.integers(start[j], j))
            else:
                p = int(rng.integers(0, j))
            if p not in preds[j]:
                preds[j].append(p)
    has_dependent = np.zeros(n, dtype=bool)
    for j in range(n):
        for p in preds[j]:
            has_dependent[p] = True
    own = np.where(has_dependent, enabler, 1.0)
    return Instance(
        sp=tuple(int(x) for x in sp),
        comps=tuple(tuple(int(x) for x in row) for row in comps),
        own=tuple(float(x) for x in own),
        preds=tuple(tuple(sorted(p)) for p in preds),
        epic=tuple(int(x) for x in epic),
    )


def instance_of(s: Settings) -> Instance:
    return make_instance(s.n, s.dep, s.enabler, s.big, s.corr, s.seed)


# ----------------------------------------------------------------------------------------------------------------- Velocity-Historie

def lognormal_sigma(cv_percent: float) -> float:
    """Streuung σ der Lognormalverteilung zu einem Variationskoeffizienten (Prozent): σ² = ln(1 + cv²)."""
    cv = cv_percent / 100.0
    return float(np.sqrt(np.log(1.0 + cv * cv)))


def draw_process(rng, mu: float, cv_percent: float, growth_percent: float, size) -> tuple:
    """Wahrer Prozess (Annahme der Demo): Velocity lognormal mit Mittel mu und dem gegebenen Variationskoeffizienten, unabhängig von Sprint zu Sprint;
    Zuwachs je Sprint = growth * mu * exp(0,5 u - 0,125) mit u ~ N(0,1) (Mittel growth * mu). Beide Reihen werden zusammen gezogen (Form `size`)."""
    sigma = lognormal_sigma(cv_percent)
    v = mu * np.exp(sigma * rng.standard_normal(size) - sigma**2 / 2.0)
    a = growth_percent / 100.0 * mu * np.exp(0.5 * rng.standard_normal(size) - 0.125)
    return v, a


def make_history(s: Settings) -> tuple:
    """Die beobachtete Historie (h Sprints): Velocity und Zuwachs, gezogen aus dem wahren Prozess mit dem Seed der Instanz (+ 1)."""
    rng = np.random.default_rng(s.seed + 1)
    return draw_process(rng, float(s.cap), s.cv, s.growth, s.hist)
