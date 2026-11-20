"""Auswertung: Pläne, Lücken zum exakten Plan, Begründungen je Item, Rangstabilität, Prognose und Verdikte (reine Funktionen).

Die Komposition ruft nur die Einheiten aus blp_algorithm.py und blp_forecast.py der Reihe nach auf; Verdikte sind reine Funktionen
`verdict_*(…) -> (Art, Text)` (Art = Name einer st-Funktion), damit tests/test_verdicts.py Schwellen und jede Zahl im Text prüfen kann."""

import json
import os
from dataclasses import dataclass

import numpy as np

import blp_algorithm as A
import blp_constants as C
import blp_forecast as F
from blp_scenario import COMPONENTS, Instance, Settings, instance_of, item_values, make_history

__all__ = ["Settings", "Analysis", "analyse", "gap_percent", "explain_item", "pair_reason", "stability_summary", "verdict_plan", "verdict_sprint1",
           "verdict_stability", "verdict_forecast", "forecast_analysis", "load_messreihe"]


def gap_percent(value: float, reference: float) -> float:
    """Wie viel Prozent des Referenzwertes `value` darunter liegt (0, wenn die Referenz nicht positiv ist). Basis: die Referenz."""
    return 100.0 * (reference - value) / reference if reference > 0 else 0.0


@dataclass(frozen=True)
class PlanResult:
    sprint: tuple
    value: float
    gap: float          # Prozent unter dem Wert des exakten Plans


@dataclass(frozen=True)
class Analysis:
    inst: Instance
    values: np.ndarray
    score: np.ndarray
    order: np.ndarray          # Rangfolge nach Score
    rank: np.ndarray           # Rang (1-basiert) je Item
    plans: dict                # 'score', 'erbe', 'exakt' -> PlanResult
    exact: A.ExactResult
    rank_set: np.ndarray       # Items, die nach Score allein (ohne Abhängigkeiten) ins Quartal passen
    sprint1: tuple             # (Rangfolge, exakt) für Sprint 1 allein
    reachable: float
    n_edges: int
    with_pred: float
    violations: tuple          # Meldungen des Prüfers; leer = alle Pläne zulässig


def analyse(s: Settings) -> Analysis:
    inst = instance_of(s)
    values = item_values(inst, s.weights)
    sc = A.scores(values, inst.sp)
    order = A.order_by_score(sc)
    rank = np.empty(inst.n, dtype=int)
    rank[order] = np.arange(1, inst.n + 1)
    exact = A.solve_exact(values, inst.sp, inst.preds, s.cap, s.k)
    raw = {
        "score": tuple(int(x) for x in A.fill_by_order(inst.sp, inst.preds, order, s.cap, s.k)),
        "erbe": tuple(int(x) for x in A.fill_by_order(inst.sp, inst.preds, A.order_inherit(sc, inst.preds), s.cap, s.k)),
        "exakt": exact.sprint,
    }
    ref = A.plan_value(values, exact.sprint)
    violations = []
    plans = {}
    for name, sprint in raw.items():
        try:
            A.check_plan(inst.sp, inst.preds, sprint, s.cap, s.k)
        except AssertionError as err:
            violations.append(f"{name}: {err}")
        v = A.plan_value(values, sprint)
        plans[name] = PlanResult(sprint, v, gap_percent(v, ref))
    n_edges = sum(len(p) for p in inst.preds)
    return Analysis(
        inst=inst, values=values, score=sc, order=order, rank=rank, plans=plans, exact=exact,
        rank_set=A.rank_selection(np.array(inst.sp), order, s.cap * s.k), sprint1=A.sprint1_values(values, inst.sp, inst.preds, s.cap),
        reachable=A.reachable_share(inst.preds, s.k), n_edges=n_edges, with_pred=sum(1 for p in inst.preds if p) / inst.n, violations=tuple(violations),
    )


# ------------------------------------------------------------------------------------------------------------------ Begründungen

def explain_item(a: Analysis, i: int, k: int) -> str:
    """Ein Satz, wo das Item im exakten Plan steht und woran das aus der Struktur ablesbar ist (nur Beobachtungen, keine Ursachendeutung)."""
    inst = a.inst
    plan = a.plans["exakt"].sprint
    key = inst.key
    if plan[i] >= 0:
        if a.rank_set[i]:
            return f"Sprint {plan[i] + 1}: wie nach Score erwartet."
        dependents = [j for j in range(inst.n) if i in inst.preds[j] and plan[j] >= 0]
        if dependents:
            names = ", ".join(f"{key(j)} (Rang {a.rank[j]})" for j in dependents[:3])
            return f"Sprint {plan[i] + 1}, obwohl nach Score außerhalb des Quartals: Vorgänger von {names}."
        return f"Sprint {plan[i] + 1}, obwohl nach Score außerhalb des Quartals: füllt freie Kapazität."
    depth = int(A.depths(inst.preds)[i])
    if depth >= k:
        return f"Nicht im Plan: Die Vorgängerkette ist {depth} Items lang und braucht mindestens {depth + 1} Sprints, das Quartal hat {k}."
    missing = [p for p in inst.preds[i] if plan[p] < 0]
    if missing:
        return f"Nicht im Plan: Vorgänger {', '.join(key(p) for p in missing[:3])} steht nicht im Plan."
    last = [p for p in inst.preds[i] if plan[p] == k - 1]
    if last:
        return f"Nicht im Plan: Vorgänger {', '.join(key(p) for p in last[:3])} steht im letzten Sprint, danach ist kein Sprint mehr frei."
    if a.rank_set[i]:
        if not a.exact.optimal:
            return "Im gefundenen Plan (nicht als optimal bewiesen) nicht enthalten, obwohl nach Score innerhalb des Quartals."
        # Alle Vorgänger stehen früher; ein freier Platz in einem späteren Sprint würde den Wert erhöhen (alle Werte sind positiv), also ist keiner frei.
        if inst.preds[i]:
            return "Nicht im Plan, obwohl nach Score innerhalb des Quartals: Nach den Sprints seiner Vorgänger hat kein Sprint genug freie Kapazität."
        return "Nicht im Plan, obwohl nach Score innerhalb des Quartals: Kein Sprint hat genug freie Kapazität."
    return "Nicht im Plan: nach Score außerhalb des Quartals."


def pair_reason(inst: Instance, weights, i: int, j: int) -> dict:
    """Zerlegt den Scoreunterschied von Item i und Item j nach den drei Bewertungsteilen: Beitrag eines Teils = Eigenwertfaktor x Gewicht x Stufe / Story Points.
    Rückgabe: {'beitrag_i', 'beitrag_j', 'differenz' (je Teil), 'score_i', 'score_j', 'wichtigster' (Name des Teils mit dem größten Betrag)}."""
    w = np.array(weights, dtype=float)
    bi = inst.own[i] * w * np.array(inst.comps[i]) / inst.sp[i]
    bj = inst.own[j] * w * np.array(inst.comps[j]) / inst.sp[j]
    diff = bi - bj
    return {"beitrag_i": bi, "beitrag_j": bj, "differenz": diff, "score_i": float(bi.sum()), "score_j": float(bj.sum()),
            "wichtigster": COMPONENTS[int(np.argmax(np.abs(diff)))]}


# ---------------------------------------------------------------------------------------------------------------------- Stabilität

def stability_summary(stab: dict) -> dict:
    """Zählungen aus der Rangstabilität: Items der Quartalsmenge ohne Störung, davon sicher; wackelnde Items; dasselbe für Sprint 1."""
    q0, s0 = stab["quarter0"], stab["sprint0"]
    pq, ps = stab["p_quarter"], stab["p_sprint"]
    return {
        "n_quarter": int(q0.sum()), "n_sprint": int(s0.sum()),
        "safe_quarter": float((pq[q0] >= C.STAB_SAFE).mean()) if q0.any() else 1.0,
        "safe_sprint": float((ps[s0] >= C.STAB_SAFE).mean()) if s0.any() else 1.0,
        "shaky_quarter": int(((pq > C.STAB_OUT) & (pq < C.STAB_SAFE)).sum()),
        "shaky_sprint": int(((ps > C.STAB_OUT) & (ps < C.STAB_SAFE)).sum()),
        "near_cut": stab["near_cut"],
    }


# ------------------------------------------------------------------------------------------------------------------------ Prognose

def forecast_analysis(s: Settings, planned_sp: int) -> dict:
    """Prognose für den Umfang des exakten Plans (planned_sp Story Points) bis zum Ende des Quartals (s.k Sprints) aus der Historie von s.hist Sprints."""
    w = float(max(planned_sp, 1))
    v, a = make_history(s)
    rng = np.random.default_rng(s.seed + 2)
    t_without = F.bootstrap_sprints(v, a, w, False, rng)
    t_with = F.bootstrap_sprints(v, a, w, True, rng)
    horizon = max(s.k + 6, 12)
    truth = F.true_sprints(float(s.cap), s.cv, s.growth, w, 20000, np.random.default_rng(s.seed + 3))
    held, total = F.backtest(v, a, min(C.BACKTEST_HORIZON, s.k), C.COMMIT_LEVEL, s.seed + 4)
    return {
        "w": w, "v": v, "a": a, "horizon": horizon,
        "punkt": F.point_sprints(v, w),
        "q50_without": F.quantile_sprint(t_without, 0.5), "q85_without": F.quantile_sprint(t_without, C.COMMIT_LEVEL),
        "q50_with": F.quantile_sprint(t_with, 0.5), "q85_with": F.quantile_sprint(t_with, C.COMMIT_LEVEL),
        "cdf_without": F.completion_cdf(t_without, horizon), "cdf_with": F.completion_cdf(t_with, horizon), "cdf_true": F.completion_cdf(truth, horizon),
        "p_without": float((t_without <= s.k).mean()), "p_with": float((t_with <= s.k).mean()), "p_true": float((truth <= s.k).mean()),
        "commit_with": F.commit_amount(v, a, s.k, C.COMMIT_LEVEL, True, np.random.default_rng(s.seed + 5)),
        "commit_without": F.commit_amount(v, a, s.k, C.COMMIT_LEVEL, False, np.random.default_rng(s.seed + 6)),
        "backtest": (held, total),
    }


# ---------------------------------------------------------------------------------------------------------------------- Messreihe

def load_messreihe() -> dict:
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), C.MESSREIHE_FILE)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ------------------------------------------------------------------------------------------------------------------------ Verdikte

def _pct(x: float) -> str:
    return f"{x:.1f}".replace(".", ",")


def verdict_plan(gap_score: float, gap_inherit: float, n_edges: int, exact_optimal: bool) -> tuple:
    """Verdikt zum Quartalsplan. Lücken in Prozent des exakten Quartalswertes (Basis: der exakte Plan)."""
    note = "" if exact_optimal else " (der exakte Plan ist der beste gefundene innerhalb der Zeitgrenze; die Lücken sind eher zu klein)"
    if n_edges == 0:
        return "info", (f"Ohne Abhängigkeiten liegt die Reihenfolge nach Score **{_pct(gap_score)} %** unter dem exakten Quartalswert{note}; "
                        "übrig bleibt nur der Rucksackeffekt (ein Item passt nicht mehr in die restliche Kapazität).")
    if gap_score >= 5.0:
        better = "besser" if gap_inherit < gap_score else "nicht besser"
        return "warning", (f"Bei diesen Abhängigkeiten liegt die Reihenfolge nach Score **{_pct(gap_score)} %** unter dem exakten Quartalswert{note}. "
                           f"Mit erbender Priorität sind es **{_pct(gap_inherit)} %** ({better}).")
    if gap_score >= 1.0:
        return "info", (f"Die Reihenfolge nach Score liegt **{_pct(gap_score)} %** unter dem exakten Quartalswert{note}; "
                        f"mit erbender Priorität **{_pct(gap_inherit)} %**.")
    return "success", f"Die Reihenfolge nach Score liegt nur **{_pct(gap_score)} %** unter dem exakten Quartalswert{note}."


def verdict_sprint1(greedy: float, exact: float) -> tuple:
    """Verdikt zu Sprint 1 allein (nur Items ohne Vorgänger)."""
    gap = gap_percent(greedy, exact)
    if gap >= 1.0:
        return "info", f"Für Sprint 1 allein liegt die Auffüllung nach Score **{_pct(gap)} %** unter dem besten Sprint (Rucksack, nur Items ohne Vorgänger)."
    return "success", f"Für Sprint 1 allein liegt die Auffüllung nach Score nur **{_pct(gap)} %** unter dem besten Sprint (Rucksack, nur Items ohne Vorgänger)."


def verdict_stability(summary: dict, p_percent: int) -> tuple:
    """Verdikt zur Rangstabilität; Quartal und Sprint 1 getrennt genannt."""
    sq, ss = 100.0 * summary["safe_quarter"], 100.0 * summary["safe_sprint"]
    text = (f"Bei {p_percent} % Abweichung je Bewertung bleiben **{sq:.0f} %** der {summary['n_quarter']} Items der Quartalsmenge in mindestens "
            f"{C.STAB_SAFE * 100:.0f} % der Störungen drin, bei Sprint 1 sind es **{ss:.0f} %** von {summary['n_sprint']} Items.")
    kind = "success" if min(sq, ss) >= 90.0 else "info" if min(sq, ss) >= 70.0 else "warning"
    return kind, text


def verdict_forecast(k: int, p_with: float, p_without: float, p_true: float, w: float, commit_with: float) -> tuple:
    """Verdikt zur Prognose: Wahrscheinlichkeit, dass der geplante Umfang w nach k Sprints fertig ist, aus drei Quellen (Band mit/ohne Zuwachs, wahrer Prozess)."""
    text = (f"Der geplante Umfang von **{w:.0f} Story Points** ist nach {k} Sprints mit **{100 * p_with:.0f} %** fertig (Band mit Zuwachs, aus der Historie geschätzt); "
            f"ohne den Zuwachs wären es {100 * p_without:.0f} %, im wahren Prozess dieser Demo {100 * p_true:.0f} %. "
            f"Mit {C.COMMIT_LEVEL * 100:.0f} % Sicherheit (laut Bootstrap der Historie; bei kurzer Historie hält das Band weniger) zusagen lassen sich {commit_with:.0f} Story Points.")
    kind = "success" if p_with >= 0.85 else "info" if p_with >= 0.5 else "warning"
    return kind, text
