"""Randfälle, an denen Kernroutinen erfahrungsgemäß brechen (DEMO-PLAYBOOK §12): n = 1, n = 2, Gleichstände, Grenzen inklusive, Items, die nie passen."""

import numpy as np
import pytest

import blp_algorithm as A
import blp_constants as C
import blp_evaluation as ev
import blp_forecast as F
from blp_scenario import Settings


def test_a_single_item_and_exactly_two_items_work_end_to_end():
    for n in (1, 2):
        a = ev.analyse(Settings(n=n, dep=1.0))
        assert a.inst.n == n and not a.violations
        assert a.plans["exakt"].value >= a.plans["score"].value - 1e-9
        assert ev.explain_item(a, 0, 6)                              # jede Begründung ist ein Satz, auch beim kleinsten Backlog


def test_two_items_with_a_dependency_need_two_sprints():
    sp, preds, values = (1, 1), ((), (0,)), np.array([3.0, 4.0])
    assert A.plan_value(values, A.solve_exact(values, sp, preds, 5, 2).sprint) == pytest.approx(7.0)
    assert list(A.solve_exact(values, sp, preds, 5, 1).sprint) == [0, -1]    # ein Sprint reicht nicht: der Nachfolger fällt weg


def test_ties_in_the_score_keep_the_smaller_index_first():
    assert list(A.order_by_score(np.array([2.0, 2.0, 2.0]))) == [0, 1, 2]


def test_items_larger_than_the_capacity_never_enter_any_plan():
    sp, preds, values = (21, 3), ((), ()), np.array([100.0, 1.0])
    res = A.solve_exact(values, sp, preds, 10, 3)
    assert list(res.sprint) == [-1, 0]
    assert list(A.fill_by_order(sp, preds, A.order_by_score(A.scores(values, sp)), 10, 3)) == [-1, 0]
    assert A.sprint1_values(values, sp, preds, 10) == (pytest.approx(1.0), pytest.approx(1.0))


def test_capacity_boundary_is_inclusive():
    sp, preds, values = (5, 5), ((), ()), np.array([1.0, 1.0])
    assert list(A.solve_exact(values, sp, preds, 10, 1).sprint).count(0) == 2    # genau 10 von 10 Story Points
    assert list(A.solve_exact(values, sp, preds, 9, 1).sprint).count(0) == 1
    A.check_plan(sp, preds, [0, 0], 10, 1)


def test_extreme_regler_corners_run_without_error_and_with_a_valid_plan():
    for kw in (dict(n=C.N_MIN, cap=C.CAP_MIN, k=C.K_MIN, big=C.BIG_MAX, dep=C.DEP_MAX), dict(n=C.N_MAX, cap=C.CAP_MAX, k=C.K_MAX, big=C.BIG_MIN, dep=C.DEP_MIN)):
        a = ev.analyse(Settings(**kw))
        assert not a.violations and a.plans["exakt"].value >= max(a.plans["score"].value, a.plans["erbe"].value) - 1e-6


def test_all_values_equal_gives_a_valid_plan_and_zero_gap():
    sp, preds = (2, 2, 2, 2), ((), (), (), ())
    values = np.ones(4)
    res = A.solve_exact(values, sp, preds, 4, 2)
    assert A.plan_value(values, res.sprint) == pytest.approx(4.0)
    assert ev.gap_percent(4.0, 4.0) == 0.0 and ev.gap_percent(0.0, 0.0) == 0.0     # Nenner null: keine Division


def test_forecast_with_the_shortest_history_and_a_tiny_plan_works():
    s = Settings(hist=C.HIST_MIN, k=C.K_MIN, seed=2)
    fc = ev.forecast_analysis(s, 0)                                  # Umfang 0 wird auf 1 angehoben
    assert fc["w"] == 1.0 and fc["backtest"] == (0, 0)               # drei Sprints Historie: kein Ursprung für die Rückprüfung
    assert 0.0 <= fc["p_with"] <= 1.0 and fc["punkt"] >= 1


def test_point_forecast_with_a_nonpositive_mean_velocity_does_not_divide_by_zero():
    assert F.point_sprints(np.array([0.0, 0.0]), 10.0) == C.HORIZON + 1
