"""Szenario: Eigenschaften des erzeugten Backlogs und des wahren Prozesses (Bänder, keine Einzelwerte: die numpy-Ströme können sich ändern)."""

import numpy as np
import pytest

import blp_constants as C
from blp_scenario import Settings, draw_process, instance_of, item_values, lognormal_sigma, make_history, make_instance


def _inst(seed=1, **kw):
    args = dict(n=80, dep=0.5, enabler=1.0, big=5, corr=0.3, seed=seed)
    args.update(kw)
    return make_instance(**args)


def test_same_seed_gives_the_same_instance_and_another_seed_a_different_one():
    assert _inst(4) == _inst(4)
    assert _inst(4) != _inst(5)


def test_instance_structure():
    inst = _inst(7, dep=1.2)
    assert inst.n == 80
    assert set(inst.sp) <= set(C.SP_SMALL) | set(C.SP_BIG)
    assert all(c in C.SCALE for row in inst.comps for c in row)
    for j, p in enumerate(inst.preds):
        assert all(0 <= q < j for q in p) and list(p) == sorted(set(p))    # Vorgänger haben kleinere Nummern, ohne Doppelte
    assert len(inst.epic) == inst.n and list(inst.epic) == sorted(inst.epic)


def test_blocker_factor_applies_exactly_to_items_that_block_something():
    inst = _inst(9, dep=1.0, enabler=0.4)
    blockers = {p for ps in inst.preds for p in ps}
    for i in range(inst.n):
        assert inst.own[i] == (0.4 if i in blockers else 1.0)


def test_no_dependencies_at_dep_zero_and_more_edges_with_higher_density():
    assert all(not p for p in _inst(3, dep=0.0).preds)
    edges = lambda d: np.mean([sum(len(p) for p in _inst(s, dep=d).preds) / 80 for s in range(20)])  # noqa: E731
    low, high = edges(0.5), edges(1.0)
    assert 0.35 <= low <= 0.55 and 0.75 <= high <= 1.05 and low < high   # Poisson-Mittel minus Doppelte und das erste Item


def test_share_of_big_items_follows_the_slider():
    share = lambda b: np.mean([np.mean(np.array(_inst(s, n=150, big=b).sp) >= 13) for s in range(15)])  # noqa: E731
    assert share(0) == 0.0
    assert 0.2 <= share(30) <= 0.4
    assert share(5) < share(30)


def test_correlation_slider_raises_the_link_between_effort_and_rating():
    def rho(c):
        out = []
        for s in range(15):
            inst = _inst(s, n=150, corr=c)
            out.append(np.corrcoef(np.log(inst.sp), np.array(inst.comps).sum(axis=1))[0, 1])
        return float(np.mean(out))
    assert rho(0.8) > rho(0.0) + 0.3
    assert abs(rho(0.0)) < 0.1


def test_item_values_hand_case():
    inst = make_instance(n=1, dep=0.0, enabler=0.5, big=0, corr=0.0, seed=1)
    comps = inst.comps[0]
    assert item_values(inst, (1.0, 2.0, 3.0))[0] == pytest.approx(comps[0] + 2 * comps[1] + 3 * comps[2])   # keine Blocker: Faktor 1


def test_lognormal_sigma_and_the_process_have_the_stated_mean_and_spread():
    assert lognormal_sigma(30) == pytest.approx(np.sqrt(np.log(1.09)))
    v, a = draw_process(np.random.default_rng(1), 30.0, 30, 10, 200000)
    assert v.mean() == pytest.approx(30.0, rel=0.01)
    assert v.std() / v.mean() == pytest.approx(0.30, abs=0.01)
    assert a.mean() == pytest.approx(3.0, rel=0.02)                    # Zuwachs: 10 % der mittleren Velocity
    v0, a0 = draw_process(np.random.default_rng(1), 30.0, 30, 0, 1000)
    assert (a0 == 0).all() and (v0 > 0).all()


def test_history_has_the_chosen_length_and_is_reproducible():
    s = Settings(hist=C.HIST_MIN, seed=12)
    v, a = make_history(s)
    assert len(v) == len(a) == C.HIST_MIN
    v2, a2 = make_history(s)
    assert (v == v2).all() and (a == a2).all()
    assert instance_of(Settings(seed=12)) == instance_of(Settings(seed=12))
