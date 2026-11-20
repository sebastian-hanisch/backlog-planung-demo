"""Kern: Rangfolge nach WSJF, Füllung von Sprints, exakter Plan (HiGHS), Prüfer, Rangstabilität.

Modell: Ein Quartal hat K Sprints mit je `cap` Story Points. Ein Plan ordnet jedem Item einen Sprint 0 … K-1 oder -1 (nicht im Quartal) zu.
Ein gewähltes Item braucht alle Vorgänger gewählt, und zwar in einem FRÜHEREN Sprint. Ziel: Summe der Werte der gewählten Items.
Jede Regel ist eine eigene Funktion ohne versteckten Zustand (DEMO-PLAYBOOK §1b); die Komposition steht in blp_evaluation.py."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

import blp_constants as C
from blp_scenario import Instance


# ------------------------------------------------------------------------------------------------------------------------- Bewertung

def scores(values: np.ndarray, sp) -> np.ndarray:
    """WSJF-Score = Wert je Story Point."""
    return np.asarray(values, dtype=float) / np.asarray(sp, dtype=float)


def order_by_score(score: np.ndarray) -> np.ndarray:
    """Rangfolge absteigend nach Score; Gleichstand: kleinerer Index zuerst."""
    return np.lexsort((np.arange(len(score)), -score))


def inherited_score(score: np.ndarray, preds) -> np.ndarray:
    """Erbende Priorität: ein Vorgänger bekommt mindestens den Score seiner (mittelbaren) Nachfolger. Indizes der Vorgänger sind kleiner als die des Items."""
    eff = np.array(score, dtype=float)
    for j in range(len(eff) - 1, -1, -1):
        for p in preds[j]:
            if eff[j] > eff[p]:
                eff[p] = eff[j]
    return eff


def order_inherit(score: np.ndarray, preds) -> np.ndarray:
    """Rangfolge nach geerbtem Score; Gleichstand: eigener Score, dann Index."""
    eff = inherited_score(score, preds)
    return np.lexsort((np.arange(len(score)), -score, -eff))


# ----------------------------------------------------------------------------------------------------------------------------- Füllung

def fill_by_order(sp, preds, order, cap: int, k: int) -> np.ndarray:
    """Sprint für Sprint in Rangfolge füllen: ein Item kommt in den Sprint, wenn es noch frei ist, hineinpasst und alle Vorgänger in früheren Sprints stehen;
    sonst wird es übersprungen. Rückgabe: Sprint je Item (-1 = nicht im Quartal)."""
    n = len(sp)
    sprint = -np.ones(n, dtype=int)
    for s in range(k):
        rest = cap
        for i in order:
            if sprint[i] >= 0 or sp[i] > rest:
                continue
            if all(0 <= sprint[p] < s for p in preds[i]):
                sprint[i] = s
                rest -= int(sp[i])
    return sprint


def rank_selection(sp, order, capacity: int) -> np.ndarray:
    """Ohne Abhängigkeiten: in Rangfolge auffüllen, was noch hineinpasst (Überspringen erlaubt). Rückgabe: Maske der gewählten Items."""
    chosen = np.zeros(len(sp), dtype=bool)
    rest = capacity
    for i in order:
        if sp[i] <= rest:
            chosen[i] = True
            rest -= int(sp[i])
    return chosen


# ------------------------------------------------------------------------------------------------------------------------------ Prüfer

def check_plan(sp, preds, sprint, cap: int, k: int) -> None:
    """Wirft AssertionError bei verletzter Kapazität, Sprintnummer oder Vorrangbedingung (unabhängiger Prüfer, läuft auch in der App)."""
    sprint = np.asarray(sprint)
    assert sprint.min(initial=0) >= -1 and sprint.max(initial=-1) < k, "Sprintnummer außerhalb des Quartals"
    for s in range(k):
        load = int(np.asarray(sp)[sprint == s].sum())
        assert load <= cap, f"Sprint {s + 1}: {load} Story Points bei Kapazität {cap}"
    for i in range(len(sprint)):
        if sprint[i] < 0:
            continue
        for p in preds[i]:
            assert 0 <= sprint[p] < sprint[i], f"Vorgänger {p + 1} von {i + 1} steht nicht in einem früheren Sprint"


def plan_value(values, sprint) -> float:
    return float(np.asarray(values, dtype=float)[np.asarray(sprint) >= 0].sum())


def depths(preds) -> np.ndarray:
    """Länge der längsten Vorgängerkette je Item (0 = ohne Vorgänger)."""
    d = np.zeros(len(preds), dtype=int)
    for j in range(len(preds)):
        if preds[j]:
            d[j] = 1 + max(d[p] for p in preds[j])
    return d


def reachable_share(preds, k: int) -> float:
    """Anteil der Items, deren Vorgängerkette in k Sprints Platz hat (Tiefe < k)."""
    return float((depths(preds) < k).mean()) if len(preds) else 1.0


def compact_plan(sp, preds, sprint, cap: int, k: int) -> np.ndarray:
    """Zieht jedes gewählte Item in den frühesten zulässigen Sprint (Reihenfolge der Items: Vorgänger zuerst). Der Quartalswert bleibt gleich, die Auswahl auch;
    nur Gleichstände des Lösers (gleicher Wert in verschiedenen Sprints) werden einheitlich nach vorn aufgelöst."""
    sprint = np.array(sprint, dtype=int)
    load = np.zeros(k, dtype=int)
    for i in range(len(sprint)):
        if sprint[i] >= 0:
            load[sprint[i]] += int(sp[i])
    for i in range(len(sprint)):
        if sprint[i] < 0:
            continue
        load[sprint[i]] -= int(sp[i])
        earliest = max((int(sprint[p]) + 1 for p in preds[i]), default=0)
        t = next(t for t in range(earliest, sprint[i] + 1) if load[t] + int(sp[i]) <= cap)  # spätestens der bisherige Sprint passt immer
        sprint[i] = t
        load[t] += int(sp[i])
    return sprint


# ---------------------------------------------------------------------------------------------------------------------- exakter Plan

@dataclass(frozen=True)
class ExactResult:
    sprint: tuple
    optimal: bool   # True: Optimalität bewiesen; False: Zeitgrenze erreicht, bester gefundener Plan
    bound: float    # obere Schranke für den Quartalswert (bei optimal = Wert)


def solve_exact(values, sp, preds, cap: int, k: int, time_limit: float = C.SOLVER_TIME_LIMIT) -> ExactResult:
    """Zeitindiziertes MILP (HiGHS). Variable x[i,s] = Item i im Sprint s. Die Vorrangbedingung steht kumulativ:
    ‚Item i steht bis Sprint s‘ <= ‚Vorgänger p steht bis Sprint s-1‘ (straffer als x[i,s] <= Summe x[p,t], t < s)."""
    n = len(sp)
    values = np.asarray(values, dtype=float)
    edges = [(p, i) for i in range(n) for p in preds[i]]
    nv = n * k
    rows = n + k + len(edges) * k
    a = lil_matrix((rows, nv))
    ub = np.zeros(rows)
    r = 0
    for i in range(n):                                  # jedes Item höchstens einmal
        for s in range(k):
            a[r, i * k + s] = 1.0
        ub[r] = 1.0
        r += 1
    for s in range(k):                                  # Kapazität je Sprint
        for i in range(n):
            a[r, i * k + s] = float(sp[i])
        ub[r] = float(cap)
        r += 1
    for (p, i) in edges:                                # Vorgänger früher
        for s in range(k):
            for t in range(s + 1):
                a[r, i * k + t] = 1.0
            for t in range(s):
                a[r, p * k + t] = -1.0
            ub[r] = 0.0
            r += 1
    res = milp(-np.repeat(values, k), constraints=LinearConstraint(a.tocsr(), -np.inf, ub), integrality=np.ones(nv), bounds=Bounds(0, 1),
               options={"time_limit": time_limit, "mip_rel_gap": C.SOLVER_REL_GAP, "presolve": True})
    if res.x is None:
        return ExactResult(tuple([-1] * n), False, float("inf"))
    x = res.x.reshape(n, k)
    sprint = tuple(int(x) for x in compact_plan(sp, preds, [int(np.argmax(x[i])) if x[i].max() > 0.5 else -1 for i in range(n)], cap, k))
    optimal = bool(res.status == 0)
    if optimal:
        bound = plan_value(values, sprint)
    else:
        dual = getattr(res, "mip_dual_bound", None)
        bound = -float(dual) if dual is not None else float("inf")
    return ExactResult(sprint, optimal, bound)


# ----------------------------------------------------------------------------------------------------------------------- Sprint 1 allein

def sprint1_values(values, sp, preds, cap: int) -> tuple:
    """Sprint 1 aus den Items ohne Vorgänger: Rangfolge nach Score (Überspringen erlaubt) gegen exakte Rucksack-DP. Rückgabe (Rangfolge, exakt)."""
    values = np.asarray(values, dtype=float)
    elig = [i for i in range(len(sp)) if not preds[i]]
    order = sorted(elig, key=lambda i: (-(values[i] / sp[i]), i))
    rest, greedy = cap, 0.0
    for i in order:
        if sp[i] <= rest:
            rest -= int(sp[i])
            greedy += float(values[i])
    dp = np.zeros(cap + 1)
    for i in elig:
        w = int(sp[i])
        if w <= cap:
            dp[w:] = np.maximum(dp[w:], dp[: cap + 1 - w] + values[i])
    return greedy, float(dp.max())


# ----------------------------------------------------------------------------------------------------------------------- Rangstabilität

def step_move(rng, idx: np.ndarray, p: float, top: int) -> np.ndarray:
    """Skalenindex idx mit Wahrscheinlichkeit p um eine Stufe nach oben oder unten verschieben; an den Rändern nach innen."""
    move = rng.random(idx.shape) < p
    d = np.where(rng.random(idx.shape) < 0.5, -1, 1)
    new = idx + np.where(move, d, 0)
    new = np.where(new < 0, 1, new)
    new = np.where(new > top, top - 1, new)
    return np.where(move, new, idx)


SP_SCALE = (1, 2, 3, 5, 8, 13, 21)   # Stufen für die Aufwandsschätzung bei der Störung


def rank_stability(inst: Instance, weights, cap: int, k: int, p_percent: float, alpha: float, draws: int, seed: int) -> dict:
    """Wie oft bleibt ein Item in der Quartals- bzw. Sprint-1-Menge, wenn Gewichte und Bewertungen gestört werden?
    Die Mengen entstehen allein aus der Rangfolge (ohne Abhängigkeiten). Gewichte: weights * 3 * Dirichlet(alpha, alpha, alpha);
    jede Bewertungsstufe und jeder Aufwand rutscht mit Wahrscheinlichkeit p um eine Stufe. Rückgabe: Mengen ohne Störung und Anteile je Item."""
    rng = np.random.default_rng(seed)
    n = inst.n
    scale = np.array(C.SCALE)
    comp_idx = np.searchsorted(scale, np.array(inst.comps))
    sp_idx = np.searchsorted(np.array(SP_SCALE), np.array(inst.sp))
    own = np.array(inst.own)
    w0 = np.array(weights, dtype=float)

    def selections(comp_i, sp_i, w):
        sp_d = np.array(SP_SCALE)[sp_i]
        sc = own * (scale[comp_i] * w).sum(axis=1) / sp_d
        order = order_by_score(sc)
        return rank_selection(sp_d, order, cap * k), rank_selection(sp_d, order, cap), sc

    q0, s0, sc0 = selections(comp_idx, sp_idx, w0)
    cnt_q = np.zeros(n)
    cnt_s = np.zeros(n)
    p = p_percent / 100.0
    for _ in range(draws):
        w = w0 * 3.0 * rng.dirichlet(alpha * np.ones(3))
        ci = step_move(rng, comp_idx, p, len(scale) - 1) if p > 0 else comp_idx
        si = step_move(rng, sp_idx, p, len(SP_SCALE) - 1) if p > 0 else sp_idx
        q, s_, _ = selections(ci, si, w)
        cnt_q += q
        cnt_s += s_
    cut = float(sc0[q0].min()) if q0.any() else float("nan")
    near = float((np.abs(sc0 / cut - 1.0) <= 0.10).mean()) if q0.any() and cut > 0 else 0.0
    return {"quarter0": q0, "sprint0": s0, "p_quarter": cnt_q / draws, "p_sprint": cnt_s / draws, "cut": cut, "near_cut": near, "score": sc0}


def classify(prob: np.ndarray) -> np.ndarray:
    """Beschriftung je Item: 'sicher' (>= 90 % der Störungen in der Menge), 'wackelt' (zwischen 10 und 90 %), 'sicher draußen' (<= 10 %)."""
    return np.where(prob >= C.STAB_SAFE, "sicher", np.where(prob <= C.STAB_OUT, "sicher draußen", "wackelt"))
