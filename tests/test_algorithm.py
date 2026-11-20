"""Kerneinheiten gegen die Handrechnung der Mini-Instanz (siehe conftest.py) und kleine Eigenschaften (DEMO-PLAYBOOK §1b)."""

import numpy as np
import pytest

import blp_algorithm as A
import blp_constants as C


def test_scores_are_value_per_story_point(mini):
    assert A.scores(mini["values"], mini["sp"]) == pytest.approx([1 / 3, 5.0, 4 / 3, 3 / 2])


def test_order_by_score_ties_go_to_the_smaller_index():
    assert list(A.order_by_score(np.array([2.0, 5.0, 2.0, 2.0]))) == [1, 0, 2, 3]


def test_inherited_score_passes_the_best_successor_score_down_the_chain():
    eff = A.inherited_score(np.array([1.0, 2.0, 5.0, 3.0]), ((), (0,), (1,), ()))
    assert list(eff) == [5.0, 5.0, 5.0, 3.0]                       # Item 2 gibt 5 an 1, Item 1 gibt es an 0 weiter; Item 3 hat keine Beziehung


def test_order_inherit_puts_the_blocker_before_its_own_better_scored_items(mini):
    score = A.scores(mini["values"], mini["sp"])
    assert list(A.order_inherit(score, mini["preds"])) == [1, 0, 3, 2]


def test_fill_by_order_by_score_matches_the_hand_calculation(mini):
    score = A.scores(mini["values"], mini["sp"])
    sprint = A.fill_by_order(mini["sp"], mini["preds"], A.order_by_score(score), mini["cap"], mini["k"])
    assert list(sprint) == [1, -1, 0, 0]                            # Sprint 1 = {2, 3}, Sprint 2 = {0}; Item 1 ist blockiert (sein Vorgänger 0 steht erst in Sprint 2, ein Vorgänger im selben Sprint zählt nicht)
    assert A.plan_value(mini["values"], sprint) == pytest.approx(8.0)


def test_fill_by_order_with_inherited_priority_finds_the_full_plan(mini):
    score = A.scores(mini["values"], mini["sp"])
    sprint = A.fill_by_order(mini["sp"], mini["preds"], A.order_inherit(score, mini["preds"]), mini["cap"], mini["k"])
    assert list(sprint) == [0, 1, 1, 0]
    assert A.plan_value(mini["values"], sprint) == pytest.approx(18.0)


def test_exact_solver_matches_the_hand_calculation(mini):
    res = A.solve_exact(mini["values"], mini["sp"], mini["preds"], mini["cap"], mini["k"])
    assert res.optimal and res.bound == pytest.approx(18.0)
    assert A.plan_value(mini["values"], res.sprint) == pytest.approx(18.0)
    A.check_plan(mini["sp"], mini["preds"], res.sprint, mini["cap"], mini["k"])


def test_exact_solver_never_puts_a_successor_into_the_same_or_an_earlier_sprint():
    sp, preds, values = (2, 2), ((), (0,)), np.array([1.0, 100.0])
    res = A.solve_exact(values, sp, preds, cap=4, k=2)
    assert list(res.sprint) == [0, 1]                               # beide passen in einen Sprint, aber der Vorgänger muss früher stehen
    res_one = A.solve_exact(values, sp, preds, cap=4, k=1)
    assert list(res_one.sprint) == [0, -1]                          # mit einem Sprint kommt das wertvolle Item nie in den Plan: nur der Vorgänger


def test_compact_plan_moves_items_forward_without_changing_the_selection_or_breaking_order(mini):
    sp, preds = mini["sp"], mini["preds"]
    out = A.compact_plan(sp, preds, [1, 2, 2, -1], cap=5, k=3)
    # Item 0 (3 SP) passt nach vorn in Sprint 1; Item 1 (2 SP, Vorgänger 0) frühestens in Sprint 2 und passt dort; Item 2 (3 SP) passt wegen Item 1 (2 + 3 = 5) ebenfalls in Sprint 2; Item 3 bleibt draußen
    assert list(out) == [0, 1, 1, -1]
    A.check_plan(sp, preds, out, 5, 3)
    assert list(A.compact_plan(sp, preds, [0, 1, 1, 0], 5, 2)) == [0, 1, 1, 0]       # ein schon früher Plan bleibt unverändert
    assert list(A.compact_plan(sp, preds, [-1, -1, -1, -1], 5, 2)) == [-1, -1, -1, -1]


def test_check_plan_rejects_each_kind_of_violation(mini):
    sp, preds = mini["sp"], mini["preds"]
    with pytest.raises(AssertionError, match="Story Points"):
        A.check_plan(sp, preds, [0, -1, 0, 0], 5, 2)                # Sprint 1 mit 8 Story Points bei Kapazität 5
    with pytest.raises(AssertionError, match="früheren Sprint"):
        A.check_plan(sp, preds, [0, 0, -1, -1], 5, 2)               # Nachfolger im selben Sprint wie der Vorgänger
    with pytest.raises(AssertionError, match="früheren Sprint"):
        A.check_plan(sp, preds, [-1, 1, -1, -1], 5, 2)              # Nachfolger ohne gewählten Vorgänger
    with pytest.raises(AssertionError, match="Sprintnummer"):
        A.check_plan(sp, preds, [2, -1, -1, -1], 5, 2)              # Sprint 3 gibt es bei zwei Sprints nicht
    A.check_plan(sp, preds, [0, 1, 1, 0], 5, 2)                     # der gültige Plan geht durch


def test_rank_selection_skips_items_that_do_not_fit(mini):
    mask = A.rank_selection(mini["sp"], np.array([1, 3, 2, 0]), 5)
    assert list(mask) == [False, True, False, True]                 # 1 (2) und 3 (2) passen, 2 (3) nicht mehr, 0 (3) nicht


def test_depths_and_reachable_share():
    preds = ((), (0,), (1,), (2,), (0,))
    assert list(A.depths(preds)) == [0, 1, 2, 3, 1]
    assert A.reachable_share(preds, 3) == pytest.approx(4 / 5)      # nur Item 3 (Tiefe 3) braucht mehr als drei Sprints
    assert A.reachable_share(preds, 4) == pytest.approx(1.0)
    assert A.reachable_share((), 3) == 1.0


def test_sprint1_values_hand_cases(mini):
    greedy, exact = A.sprint1_values(mini["values"], mini["sp"], mini["preds"], mini["cap"])
    assert (greedy, exact) == (pytest.approx(7.0), pytest.approx(7.0))   # Items {3, 2}; Item 1 hat einen Vorgänger und zählt nicht
    # Rangfolge verpasst das bessere Paar: Item 0 (Score 2) füllt 3 von 4, die Items 1 und 2 (Score 1,95) zusammen bringen mehr
    g, e = A.sprint1_values(np.array([6.0, 3.9, 3.9]), (3, 2, 2), ((), (), ()), 4)
    assert (g, e) == (pytest.approx(6.0), pytest.approx(7.8))


def test_step_move_stays_on_the_scale_and_moves_inward_at_the_edges():
    rng = np.random.default_rng(3)
    idx = np.array([0, 6, 3] * 200)
    moved = A.step_move(rng, idx, 1.0, 6)
    assert moved.min() >= 0 and moved.max() <= 6
    assert set(moved[idx == 0]) == {1} and set(moved[idx == 6]) == {5}  # an den Rändern nur nach innen
    assert set(moved[idx == 3]) == {2, 4}
    assert (A.step_move(rng, idx, 0.0, 6) == idx).all()


def test_classify_thresholds_are_inclusive():
    out = A.classify(np.array([0.95, C.STAB_SAFE, 0.5, C.STAB_OUT, 0.05]))
    assert list(out) == ["sicher", "sicher", "wackelt", "sicher draußen", "sicher draußen"]
