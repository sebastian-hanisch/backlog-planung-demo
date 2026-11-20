"""Orakel-Tests: jede Kernroutine gegen einen anderen Rechenweg (DEMO-PLAYBOOK §12).

- exakter Plan (HiGHS, kumulative Vorrangbedingung) gegen Vollaufzählung aller Zuordnungen und gegen ein unabhängig formuliertes CP-SAT-Modell
  (ganzzahliger Sprint je Item, Vorrang über Sprintnummern statt über kumulative Variablen),
- Sprint 1 (Rucksack-DP) gegen Aufzählung aller Teilmengen,
- Fertigstellungssprint, Quantile, Zusagemenge, Rückprüfung und Trefferquote gegen Python-Schleifen mit denselben Zufallszahlen,
- Rangstabilität gegen die Definition (Eigenschaften, weil die Störungen zufällig sind)."""

import itertools
import math

import numpy as np
import pytest

import blp_algorithm as A
import blp_constants as C
import blp_forecast as F
from blp_scenario import item_values, make_instance


def _brute_force_best(values, sp, preds, cap, k):
    n = len(sp)
    best = 0.0
    for assign in itertools.product(range(-1, k), repeat=n):
        a = np.array(assign)
        if any(np.asarray(sp)[a == t].sum() > cap for t in range(k)):
            continue
        if any(a[i] >= 0 and any(not (0 <= a[p] < a[i]) for p in preds[i]) for i in range(n)):
            continue
        best = max(best, float(np.asarray(values)[a >= 0].sum()))
    return best


def _cpsat_best(values, sp, preds, cap, k):
    cp = pytest.importorskip("ortools.sat.python.cp_model")
    n = len(sp)
    m = cp.CpModel()
    sel = [m.NewBoolVar(f"sel{i}") for i in range(n)]
    pos = [m.NewIntVar(0, k - 1, f"pos{i}") for i in range(n)]
    x = [[m.NewBoolVar(f"x{i}_{t}") for t in range(k)] for i in range(n)]
    for i in range(n):
        for t in range(k):
            m.Add(pos[i] == t).OnlyEnforceIf(x[i][t])
            m.AddImplication(x[i][t], sel[i])
        m.Add(sum(x[i]) == 1).OnlyEnforceIf(sel[i])
        m.Add(sum(x[i]) == 0).OnlyEnforceIf(sel[i].Not())
        for p in preds[i]:
            m.AddImplication(sel[i], sel[p])
            m.Add(pos[p] + 1 <= pos[i]).OnlyEnforceIf(sel[i])
    for t in range(k):
        m.Add(sum(int(sp[i]) * x[i][t] for i in range(n)) <= cap)
    scale = 100
    m.Maximize(sum(int(round(float(values[i]) * scale)) * sel[i] for i in range(n)))
    solver = cp.CpSolver()
    solver.parameters.max_time_in_seconds = 30
    solver.parameters.num_search_workers = 4
    status = solver.Solve(m)
    assert status == cp.OPTIMAL
    return solver.ObjectiveValue() / scale


@pytest.mark.parametrize("seed", range(40))
def test_exact_plan_equals_full_enumeration_on_tiny_instances(seed):
    inst = make_instance(n=6, dep=1.0, enabler=1.0, big=0, corr=0.3, seed=seed)
    values = item_values(inst, (1.0, 1.0, 1.0))
    res = A.solve_exact(values, inst.sp, inst.preds, cap=6, k=3)
    A.check_plan(inst.sp, inst.preds, res.sprint, 6, 3)
    assert res.optimal
    assert A.plan_value(values, res.sprint) == pytest.approx(_brute_force_best(values, inst.sp, inst.preds, 6, 3))


@pytest.mark.parametrize("seed", range(8))
def test_exact_plan_equals_an_independently_formulated_cpsat_model(seed):
    inst = make_instance(n=30, dep=0.8, enabler=0.5, big=10, corr=0.3, seed=1000 + seed)
    values = item_values(inst, (1.0, 1.5, 0.5))
    res = A.solve_exact(values, inst.sp, inst.preds, cap=25, k=4)
    assert res.optimal
    assert A.plan_value(values, res.sprint) == pytest.approx(_cpsat_best(values, inst.sp, inst.preds, 25, 4))


@pytest.mark.parametrize("seed", range(10))
def test_rank_planners_are_feasible_and_never_better_than_the_exact_plan(seed):
    inst = make_instance(n=40, dep=1.0, enabler=1.0, big=10, corr=0.3, seed=2000 + seed)
    values = item_values(inst, (1.0, 1.0, 1.0))
    score = A.scores(values, inst.sp)
    exact = A.plan_value(values, A.solve_exact(values, inst.sp, inst.preds, 30, 5).sprint)
    for order in (A.order_by_score(score), A.order_inherit(score, inst.preds)):
        plan = A.fill_by_order(inst.sp, inst.preds, order, 30, 5)
        A.check_plan(inst.sp, inst.preds, plan, 30, 5)
        assert A.plan_value(values, plan) <= exact + 1e-9


@pytest.mark.parametrize("seed", range(40))
def test_sprint1_dp_equals_enumeration_of_all_subsets(seed):
    inst = make_instance(n=10, dep=0.3, enabler=1.0, big=0, corr=0.3, seed=3000 + seed)
    values = item_values(inst, (1.0, 1.0, 1.0))
    greedy, exact = A.sprint1_values(values, inst.sp, inst.preds, 12)
    elig = [i for i in range(inst.n) if not inst.preds[i]]
    best = max((sum(values[i] for i in sub) for r in range(len(elig) + 1) for sub in itertools.combinations(elig, r)
                if sum(inst.sp[i] for i in sub) <= 12), default=0.0)
    assert exact == pytest.approx(best)
    assert greedy <= exact + 1e-9


def test_first_cross_equals_a_python_loop():
    rng = np.random.default_rng(1)
    steps = rng.normal(5, 4, size=(200, C.HORIZON))
    cum = np.cumsum(steps, axis=1)
    for w in (1.0, 40.0, 120.0, 400.0):
        got = F.first_cross(cum, w)
        for row, g in zip(cum, got):
            expected = next((t + 1 for t in range(C.HORIZON) if row[t] >= w), C.HORIZON + 1)
            assert g == expected


@pytest.mark.parametrize("q", [0.5, 0.85, 0.9])
def test_quantile_sprint_is_the_smallest_sprint_with_enough_runs_done(q):
    sprints = np.array([3, 5, 5, 6, 7, 7, 7, 8, 9, 12])
    expected = next(s for s in range(1, 20) if (sprints <= s).mean() >= q)
    assert F.quantile_sprint(sprints, q) == expected


def test_bootstrap_sprints_equals_a_loop_over_the_same_draws():
    v = np.array([20.0, 35.0, 28.0, 31.0])
    a = np.array([2.0, 5.0, 1.0, 4.0])
    for use_growth in (False, True):
        got = F.bootstrap_sprints(v, a, 100.0, use_growth, np.random.default_rng(7), 50)
        idx = np.random.default_rng(7).integers(0, len(v), size=(50, C.HORIZON))
        for row, g in zip(idx, got):
            total, expected = 0.0, C.HORIZON + 1
            for t, j in enumerate(row):
                total += v[j] - (a[j] if use_growth else 0.0)
                if total >= 100.0:
                    expected = t + 1
                    break
            assert g == expected


def test_commit_amount_equals_the_quantile_of_the_sums_of_the_same_draws():
    v = np.array([20.0, 35.0, 28.0, 31.0])
    a = np.array([2.0, 5.0, 1.0, 4.0])
    got = F.commit_amount(v, a, 3, 0.85, True, np.random.default_rng(11), 400)
    idx = np.random.default_rng(11).integers(0, len(v), size=(400, 3))
    sums = sorted(float(sum(v[j] - a[j] for j in row)) for row in idx)
    pos = 0.15 * (len(sums) - 1)                                   # lineare Interpolation wie numpy.quantile, von Hand
    lo, hi = math.floor(pos), math.ceil(pos)
    assert got == pytest.approx(sums[lo] + (sums[hi] - sums[lo]) * (pos - lo))


def test_backtest_hand_case():
    v = np.array([10.0] * 7 + [0.0])
    held, total = F.backtest(v, np.zeros(8), 3, 0.85, seed=1, min_history=4)
    # Ursprünge t = 4 und 5. Zusage immer 30 (alle gezogenen Sprints haben 10). t = 4: Sprints 5 bis 7 bringen 30 (gehalten), t = 5: Sprints 6 bis 8 bringen 20 (nicht gehalten)
    assert (held, total) == (1, 2)


def test_coverage_is_one_when_the_future_is_certain():
    res = F.coverage(h=4, mu=30.0, cv=5.0, growth=0.0, w=45.0, trials=60, seed=3)
    for m in F.METHODS:
        assert res[m][0] == 1.0, m                                   # W = 45 braucht genau zwei Sprints, bei 5 % Streuung praktisch immer


def test_true_sprints_without_noise_growth_is_the_deterministic_crossing():
    t = F.true_sprints(30.0, 5.0, 0.0, 85.0, 400, np.random.default_rng(2))
    assert set(t) <= {3, 4} and (t == 3).mean() > 0.9               # 85 Story Points: nach 2 Sprints 60, nach 3 Sprints 90; die Streuung von 5 % lässt selten einen vierten Sprint zu


def test_rank_stability_without_noise_reproduces_the_base_selection():
    inst = make_instance(n=60, dep=0.0, enabler=1.0, big=5, corr=0.3, seed=5)
    stab = A.rank_stability(inst, (1.0, 1.0, 1.0), 30, 4, p_percent=0, alpha=1e9, draws=40, seed=1)
    assert np.abs(stab["p_quarter"] - stab["quarter0"]).mean() < 0.02   # fast keine Störung: Anteile gleich der Menge ohne Störung (Gleichstände am Rand dürfen kippen)
    assert stab["quarter0"].sum() > 0 and stab["sprint0"].sum() > 0


def test_rank_stability_matches_the_definition_of_the_base_set_and_its_noise_properties():
    inst = make_instance(n=60, dep=0.0, enabler=1.0, big=5, corr=0.3, seed=6)
    weights = (1.0, 1.0, 1.0)
    values = item_values(inst, weights)
    order = A.order_by_score(A.scores(values, inst.sp))
    expected = A.rank_selection(np.array(inst.sp), order, 30 * 4)    # unabhängig: Rangfolge füllen
    quiet = A.rank_stability(inst, weights, 30, 4, 0, 1e9, 20, 2)
    assert (quiet["quarter0"] == expected).all()
    noisy = A.rank_stability(inst, weights, 30, 4, 40, 2, 200, 2)
    assert 0.0 <= noisy["p_quarter"].min() and noisy["p_quarter"].max() <= 1.0
    top = [int(i) for i in order[:5]]
    assert min(noisy["p_quarter"][top]) > 0.9                         # die obersten Items bleiben auch bei starker Störung drin
    summary_quiet = (quiet["p_quarter"][quiet["quarter0"]] >= C.STAB_SAFE).mean()
    summary_noisy = (noisy["p_quarter"][noisy["quarter0"]] >= C.STAB_SAFE).mean()
    assert summary_noisy < summary_quiet                              # mehr Störung, weniger sichere Items
