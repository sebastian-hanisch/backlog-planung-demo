"""Auswertung: Begründungen je Item, Paarvergleich, Zählungen der Stabilität und Invarianten von `analyse` und `forecast_analysis` an Handfällen."""

import numpy as np
import pytest

import blp_algorithm as A
import blp_constants as C
import blp_evaluation as ev
from blp_scenario import Instance, Settings


def _analysis(preds, sprint, rank_set, k=2):
    """Handgebaute Analyse: vier Items; nur die Felder, die `explain_item` liest, sind sinnvoll gefüllt."""
    n = len(preds)
    inst = Instance(sp=(3,) * n, comps=((1, 1, 1),) * n, own=(1.0,) * n, preds=preds, epic=(0,) * n)
    rank = np.arange(1, n + 1)                                       # Item i hat Rang i + 1
    plan = ev.PlanResult(tuple(sprint), 0.0, 0.0)
    return ev.Analysis(inst=inst, values=np.ones(n), score=np.ones(n), order=np.arange(n), rank=rank, plans={"score": plan, "erbe": plan, "exakt": plan},
                       exact=A.ExactResult(tuple(sprint), True, 0.0), rank_set=np.array(rank_set), sprint1=(0.0, 0.0), reachable=1.0, n_edges=0,
                       with_pred=0.0, violations=())


def test_explain_item_in_plan_as_expected_by_score():
    a = _analysis(((), (), (), ()), [0, 1, -1, -1], [True, True, False, False])
    assert ev.explain_item(a, 1, 2) == "Sprint 2: wie nach Score erwartet."


def test_explain_item_in_plan_although_outside_by_score_names_what_it_unlocks():
    a = _analysis(((), (0,), (), ()), [0, 1, -1, -1], [False, True, False, False])
    assert ev.explain_item(a, 0, 2) == "Sprint 1, obwohl nach Score außerhalb des Quartals: Vorgänger von BL-2 (Rang 2)."


def test_explain_item_in_plan_without_dependents_fills_free_capacity():
    a = _analysis(((), (), (), ()), [0, -1, 1, -1], [True, True, False, False])
    assert ev.explain_item(a, 2, 2) == "Sprint 2, obwohl nach Score außerhalb des Quartals: füllt freie Kapazität."


def test_explain_item_not_in_plan_because_of_a_chain_longer_than_the_quarter():
    a = _analysis(((), (0,), (1,), ()), [-1, -1, -1, -1], [True, True, True, False], k=2)
    assert ev.explain_item(a, 2, 2) == "Nicht im Plan: Die Vorgängerkette ist 2 Items lang und braucht mindestens 3 Sprints, das Quartal hat 2."


def test_explain_item_not_in_plan_names_the_missing_predecessor():
    a = _analysis(((), (0,), (), ()), [-1, -1, 0, -1], [True, True, True, False], k=3)
    assert ev.explain_item(a, 1, 3) == "Nicht im Plan: Vorgänger BL-1 steht nicht im Plan."


def test_explain_item_not_in_plan_inside_by_score_and_outside_by_score():
    a = _analysis(((), (), (), ()), [0, -1, -1, -1], [True, True, False, False])
    assert ev.explain_item(a, 1, 2) == "Nicht im Plan, obwohl nach Score innerhalb des Quartals: Kein Sprint hat genug freie Kapazität."
    assert ev.explain_item(a, 2, 2) == "Nicht im Plan: nach Score außerhalb des Quartals."


def test_explain_item_with_predecessors_placed_early_names_the_capacity_after_them():
    a = _analysis(((), (0,), (), ()), [0, -1, -1, -1], [True, True, False, False], k=3)
    assert ev.explain_item(a, 1, 3) == "Nicht im Plan, obwohl nach Score innerhalb des Quartals: Nach den Sprints seiner Vorgänger hat kein Sprint genug freie Kapazität."


def test_explain_item_whose_predecessor_stands_in_the_last_sprint_says_no_sprint_is_left():
    """Fund der Aussagenprüfung: bei einem Vorgänger im letzten Sprint ist der Grund der Vorrang, nicht die Kapazität."""
    a = _analysis(((), (0,), (), ()), [1, -1, -1, -1], [True, True, False, False], k=2)
    assert ev.explain_item(a, 1, 2) == "Nicht im Plan: Vorgänger BL-1 steht im letzten Sprint, danach ist kein Sprint mehr frei."


def test_explain_item_does_not_claim_a_capacity_reason_when_the_plan_is_not_proven_optimal():
    a = _analysis(((), (), (), ()), [0, -1, -1, -1], [True, True, False, False])
    unproven = ev.Analysis(**{**a.__dict__, "exact": A.ExactResult(a.exact.sprint, False, 99.0)})
    assert ev.explain_item(unproven, 1, 2) == "Im gefundenen Plan (nicht als optimal bewiesen) nicht enthalten, obwohl nach Score innerhalb des Quartals."


def test_pair_reason_hand_case():
    inst = Instance(sp=(4, 2), comps=((8, 2, 1), (3, 3, 5)), own=(1.0, 0.5), preds=((), ()), epic=(0, 0))
    r = ev.pair_reason(inst, (1.0, 2.0, 0.5), 0, 1)
    assert r["beitrag_i"] == pytest.approx([2.0, 1.0, 0.125]) and r["beitrag_j"] == pytest.approx([0.75, 1.5, 0.625])
    assert r["differenz"] == pytest.approx([1.25, -0.5, -0.5])
    assert (r["score_i"], r["score_j"]) == (pytest.approx(3.125), pytest.approx(2.875)) and r["wichtigster"] == "Geschäftswert"


def test_stability_summary_counts_by_hand():
    stab = {"quarter0": np.array([True, True, False, True]), "sprint0": np.array([True, False, False, False]),
            "p_quarter": np.array([0.95, 0.5, 0.3, 0.9]), "p_sprint": np.array([0.92, 0.0, 0.0, 0.0]), "near_cut": 0.25}
    s = ev.stability_summary(stab)
    assert (s["n_quarter"], s["n_sprint"]) == (3, 1)
    assert s["safe_quarter"] == pytest.approx(2 / 3) and s["safe_sprint"] == 1.0
    assert (s["shaky_quarter"], s["shaky_sprint"]) == (2, 0)          # 0,9 zählt als sicher (inklusive), also nur 0,5 und 0,3 wackeln


def test_analyse_invariants_on_the_default_scenario():
    a = ev.analyse(Settings())
    assert not a.violations and a.exact.optimal
    assert a.plans["exakt"].gap == 0.0
    assert all(a.plans[k].value <= a.plans["exakt"].value + 1e-9 for k in ("score", "erbe"))
    assert sorted(a.rank) == list(range(1, a.inst.n + 1)) and list(a.rank[a.order]) == list(range(1, a.inst.n + 1))
    assert a.plans["score"].gap == pytest.approx(ev.gap_percent(a.plans["score"].value, a.plans["exakt"].value))
    assert a.n_edges == sum(len(p) for p in a.inst.preds)


def test_forecast_analysis_invariants_and_the_growth_effect():
    s = Settings(growth=20, hist=12, seed=21)
    fc = ev.forecast_analysis(s, 150)
    for key in ("cdf_without", "cdf_with", "cdf_true"):
        cdf = fc[key]
        assert len(cdf) == fc["horizon"] and (np.diff(cdf) >= 0).all() and 0.0 <= cdf[0] and cdf[-1] <= 1.0
    assert fc["p_with"] == pytest.approx(fc["cdf_with"][s.k - 1]) and fc["p_without"] == pytest.approx(fc["cdf_without"][s.k - 1])
    assert fc["commit_without"] > fc["commit_with"]                   # ohne den Zuwachs wirkt die zusagbare Menge zu groß
    assert fc["q85_with"] >= fc["q50_with"] and fc["q85_without"] >= fc["q50_without"]


def test_gap_percent_has_the_reference_as_basis():
    assert ev.gap_percent(80.0, 100.0) == pytest.approx(20.0)          # 80 liegt 20 % unter 100 (nicht: 100 liegt 25 % über 80)


def test_load_messreihe_has_the_documented_structure():
    m = ev.load_messreihe()
    assert set(m) == {"meta", "plan", "stability", "coverage", "coverage_double_w"}
    assert m["meta"]["n_seeds"] == len(C.SWEEP_SEEDS) and all(r["n"] == len(C.SWEEP_SEEDS) for r in m["plan"])
    assert [r["settings"].get("dep") for r in m["plan"][: len(C.DEP_SWEEP)]] == list(C.DEP_SWEEP)
