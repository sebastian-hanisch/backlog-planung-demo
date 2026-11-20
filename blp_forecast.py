"""Prognose: Wann ist ein Umfang W (Story Points) fertig, wenn man nur die Velocity-Historie kennt?

Drei Prognosen aus den letzten h Sprints: die Punktprognose (Rest durch mittlere Velocity, aufgerundet), das Bootstrap-Band mit der reinen Velocity
(Zuwachs ignoriert) und das Bootstrap-Band mit der Nettoleistung (Velocity minus Zuwachs, als Paare gezogen). Die Demo kennt den wahren Prozess
(`blp_scenario.draw_process`) und kann deshalb nachmessen, wie oft die Prognosen gehalten hätten."""

import math

import numpy as np

import blp_constants as C
from blp_scenario import draw_process

METHODS = ("punkt", "band_ohne_zuwachs", "band_mit_zuwachs")
METHOD_LABELS = {
    "punkt": "Punktprognose (Rest ÷ mittlere Velocity, aufgerundet)",
    "band_ohne_zuwachs": "85-%-Band, Zuwachs ignoriert",
    "band_mit_zuwachs": "85-%-Band mit Zuwachs (Nettoleistung)",
}


def first_cross(cum: np.ndarray, w: float) -> np.ndarray:
    """Erster Sprint (1-basiert), in dem die kumulierte Leistung (Zeilen = Läufe) w erreicht; HORIZON + 1, wenn nie."""
    hit = cum >= w
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, C.HORIZON + 1)


def quantile_sprint(sprints: np.ndarray, q: float) -> int:
    """Kleinste Sprintzahl, bis zu der mindestens ein Anteil q der Läufe fertig ist."""
    srt = np.sort(sprints)
    return int(srt[min(len(srt) - 1, int(math.ceil(q * len(srt))) - 1)])


def point_sprints(v: np.ndarray, w: float) -> int:
    """Punktprognose: Rest durch mittlere Velocity, aufgerundet auf ganze Sprints (HORIZON + 1, wenn die mittlere Velocity nicht positiv ist)."""
    mean = float(np.mean(v))
    return int(math.ceil(w / mean)) if mean > 0 else C.HORIZON + 1


def bootstrap_sprints(v: np.ndarray, a: np.ndarray, w: float, use_growth: bool, rng, n_mc: int = C.N_MC) -> np.ndarray:
    """Fertigstellungssprint in n_mc Läufen: je Sprint wird ein Sprint der Historie gezogen (Velocity, bei use_growth abzüglich des Zuwachses desselben Sprints)."""
    idx = rng.integers(0, len(v), size=(n_mc, C.HORIZON))
    step = v[idx] - (a[idx] if use_growth else 0.0)
    return first_cross(np.cumsum(step, axis=1), w)


def commit_amount(v: np.ndarray, a: np.ndarray, k: int, level: float, use_growth: bool, rng, n_mc: int = C.N_MC) -> float:
    """Story Points, die in k Sprints mit Wahrscheinlichkeit level mindestens geschafft werden (Bootstrap): das (1 - level)-Quantil der Summe."""
    idx = rng.integers(0, len(v), size=(n_mc, k))
    step = v[idx] - (a[idx] if use_growth else 0.0)
    return float(np.quantile(step.sum(axis=1), 1.0 - level))


def completion_cdf(sprints: np.ndarray, upto: int) -> np.ndarray:
    """P(fertig bis Sprint s) für s = 1 … upto."""
    return np.array([(sprints <= s).mean() for s in range(1, upto + 1)])


def true_sprints(mu: float, cv: float, growth: float, w: float, n: int, rng) -> np.ndarray:
    """Fertigstellungssprint im wahren Prozess (n unabhängige Zukünfte, Nettoleistung Velocity minus Zuwachs)."""
    v, a = draw_process(rng, mu, cv, growth, (n, C.HORIZON))
    return first_cross(np.cumsum(v - a, axis=1), w)


def coverage(h: int, mu: float, cv: float, growth: float, w: float, trials: int, seed: int, n_mc: int = 500) -> dict:
    """Trefferquote der drei Prognosen: Anteil der Versuche, in denen die wahre Fertigstellung nicht später liegt als die Prognose (Punkt) bzw.
    als das 85-%-Quantil (Bänder). Je Versuch: frische Historie aus h Sprints, frische Zukunft. Rückgabe: {Verfahren: (Quote, Standardfehler)}."""
    hits = {m: 0 for m in METHODS}
    rng = np.random.default_rng(seed)
    for _ in range(trials):
        v_all, a_all = draw_process(rng, mu, cv, growth, h + C.HORIZON)
        vh, ah = v_all[:h], a_all[:h]
        actual = int(first_cross(np.cumsum(v_all[h:] - a_all[h:])[None, :], w)[0])
        hits["punkt"] += actual <= point_sprints(vh, w)
        hits["band_ohne_zuwachs"] += actual <= quantile_sprint(bootstrap_sprints(vh, ah, w, False, rng, n_mc), C.COMMIT_LEVEL)
        hits["band_mit_zuwachs"] += actual <= quantile_sprint(bootstrap_sprints(vh, ah, w, True, rng, n_mc), C.COMMIT_LEVEL)
    out = {}
    for m in METHODS:
        q = hits[m] / trials
        out[m] = (q, math.sqrt(q * (1.0 - q) / trials))
    return out


def backtest(v: np.ndarray, a: np.ndarray, horizon: int, level: float, seed: int, min_history: int = C.BACKTEST_MIN_HISTORY, n_mc: int = 500) -> tuple:
    """Rückprüfung auf der eigenen Historie (rollender Ursprung): Für jeden Ursprung t >= min_history wird aus den ersten t Sprints die Zusagemenge für die nächsten
    `horizon` Sprints bestimmt (Bootstrap der Nettoleistung, (1 - level)-Quantil der Summe) und mit der tatsächlichen Nettoleistung dieser Sprints verglichen.
    Rückgabe: (Ursprünge, in denen die Zusage gehalten hat, Zahl der Ursprünge)."""
    rng = np.random.default_rng(seed)
    net = v - a
    held, total = 0, 0
    for t in range(min_history, len(v) - horizon + 1):
        promise = commit_amount(v[:t], a[:t], horizon, level, True, rng, n_mc)
        held += bool(net[t:t + horizon].sum() >= promise)
        total += 1
    return held, total
