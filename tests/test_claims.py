"""Jede Zahl und jeder Urteilssatz der README steht hier (DEMO-PLAYBOOK §4, §11a).

Die Zahlen der README kommen aus blp_messreihe.json (tools/messreihe.py). Die Tests prüfen (1) dass die Tabellen der README genau die der Messreihe sind, (2) dass die Sätze
der README aus der Messreihe folgen (Zählungen über alle Zellen, nicht über eine), (3) dass Stichproben der Messreihe mit dem heutigen Code im Band wieder herauskommen und
(4) dass die Hilfetexte der Presets stimmen. Die Zahlen der Vormessung (außerhalb des Repos) stehen nicht im Test und sind in der README so gekennzeichnet."""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import blp_constants as C
import blp_evaluation as ev
import blp_forecast as F
from blp_scenario import Settings
from blp_texts import ASSUMPTIONS_MARKDOWN

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import readme_tables as RT  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
M = ev.load_messreihe()
PLAN = {r["label"]: r for r in M["plan"]}
DEPS = [PLAN[k] for k in ("dep=0", "dep=0,1", "dep=0,25", "dep=0,5 (Standard)", "dep=1")]
COVER = {(r["growth"], r["h"]): r for r in M["coverage"]}


def _pct(x, digits=0):
    return round(100 * x, digits)


# ---------------------------------------------------------------------------------------------------------------------------- README = Messreihe

@pytest.mark.parametrize("table", [RT.plan_table, RT.diff_table, RT.stability_table, RT.coverage_table, RT.coverage_double_table])
def test_readme_tables_are_the_tables_of_the_messreihe(table):
    assert table(M) in README


def test_readme_names_the_unproven_runs_and_the_sample_sizes():
    nb = sum(r["not_proven"] for r in M["plan"])
    n = sum(r["n"] for r in M["plan"])
    assert f"Von den {n} Plan-Läufen der Messreihe wurde die Optimalität in {nb} innerhalb der Zeitgrenze nicht bewiesen" in README
    assert f"im Höchstfall {RT.de(max(r['max_bound_gap'] for r in M['plan']), 2)} % über dem gefundenen Plan" in README
    assert f"numpy-Version der Messreihe: {M['meta']['numpy']}" in README
    assert f"je {M['coverage'][0]['trials']:,} Versuche".replace(",", ".") in README and M["coverage"][0]["trials"] == 2 * C.COVERAGE_TRIALS
    assert M["meta"]["n_seeds"] == 100 and f"{M['meta']['n_seeds']} feste Backlogs" in README


def test_assumptions_text_is_identical_in_app_and_readme():
    assert ASSUMPTIONS_MARKDOWN.strip() in README
    assert "ASSUMPTIONS_MARKDOWN" in (ROOT / "app.py").read_text(encoding="utf-8")


def test_the_test_count_in_the_readme_is_the_size_of_the_suite():
    out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", "tests"], cwd=ROOT, capture_output=True, text=True, timeout=300).stdout
    collected = int(re.search(r"(\d+) tests? collected", out).group(1))
    stated = int(re.search(r"Die Suite hat (\d+) Tests\.", README).group(1))
    assert stated == collected


# ----------------------------------------------------------------------------------------------------------------------------- Plan-Aussagen

def test_without_dependencies_the_rank_rule_is_nearly_optimal():
    r = PLAN["dep=0"]
    assert (r["edges_per_item"], r["with_pred"]) == (0.0, 0.0)
    assert round(r["score"]["mean"], 1) == 0.3 and round(r["score"]["median"], 1) == 0.3 and round(r["score"]["p90"], 1) == 0.7
    assert r["share_over_5"] == 0.0


def test_gap_grows_with_the_dependency_density():
    means = [r["score"]["mean"] for r in DEPS]
    assert means == sorted(means) and len(set(means)) == 5                                   # in allen fünf Dichten monoton, ohne Gleichstand
    assert [round(m, 1) for m in means] == [0.3, 1.5, 3.2, 7.3, 12.2]
    assert _pct(PLAN["dep=0,5 (Standard)"]["share_over_5"]) == 65 and _pct(PLAN["dep=1"]["share_over_5"]) == 92


def test_sprint_one_alone_is_nearly_optimal_in_every_cell():
    means = [r["sprint1_gap"]["mean"] for r in M["plan"]]
    assert len(means) == 8 and max(means) < 1.0 and round(max(means), 2) == 0.82


def test_inherited_priority_helps_except_with_big_items_and_big_backlogs():
    d = {k: r["diff_erbe_minus_score"] for k, r in PLAN.items()}
    assert round(d["dep=1"]["mean"], 2) == -8.07 and abs(d["dep=1"]["mean"]) > 10 * d["dep=1"]["se"]
    assert round(d["dep=1, Blocker-Faktor 0,2"]["mean"], 2) == -6.33 and abs(d["dep=1, Blocker-Faktor 0,2"]["mean"]) > 5 * d["dep=1, Blocker-Faktor 0,2"]["se"]
    assert (round(PLAN["dep=1"]["score"]["mean"], 1), round(PLAN["dep=1"]["erbe"]["mean"], 1)) == (12.2, 4.1)
    assert (round(PLAN["dep=1, Blocker-Faktor 0,2"]["score"]["mean"], 1), round(PLAN["dep=1, Blocker-Faktor 0,2"]["erbe"]["mean"], 1)) == (18.3, 11.9)
    for label in ("dep=1, große Items 25 %", "dep=1, n=150"):
        assert abs(d[label]["mean"]) < 2 * d[label]["se"], label                              # nicht von null zu trennen
    assert round(d["dep=1, n=150"]["mean"], 2) == 0.48 and round(d["dep=1, große Items 25 %"]["mean"], 2) == -1.12


def test_unproven_runs_are_few_and_close():
    assert sum(r["not_proven"] for r in M["plan"]) == 14
    assert sum(r["not_proven"] for r in M["plan"]) <= 0.03 * sum(r["n"] for r in M["plan"])
    assert max(r["max_bound_gap"] for r in M["plan"]) < 0.4


@pytest.mark.parametrize("label", ["dep=0", "dep=1"])
def test_stichprobe_stimmt_mit_der_messreihe_ueberein(label):
    """Die ersten zwölf festen Backlogs mit dem heutigen Code: Mittel der Lücke im Band um den Wert der Messreihe (andere numpy-Version, Stichprobe statt 100)."""
    kw = {"dep=0": dict(dep=0.0), "dep=1": dict(dep=1.0)}[label]
    gaps = [ev.analyse(Settings(seed=s, **kw)).plans["score"].gap for s in C.SWEEP_SEEDS[:12]]
    assert abs(np.mean(gaps) - PLAN[label]["score"]["mean"]) < 4.5
    if label == "dep=0":
        assert max(gaps) < 2.0
    else:
        assert np.mean(gaps) > 6.0                                                            # deutlich größer als ohne Abhängigkeiten


def test_an_item_with_a_chain_longer_than_the_quarter_never_enters_the_plan():
    """Aussage der Annahmen: Ein Item, dessen Vorgängerkette länger ist als das Quartal, kommt nie in den Plan (20 feste Backlogs, dichte Abhängigkeiten, drei Sprints)."""
    import blp_algorithm as A
    checked = 0
    for seed in C.SWEEP_SEEDS[:20]:
        a = ev.analyse(Settings(seed=seed, dep=1.5, k=3))
        deep = [i for i, d in enumerate(A.depths(a.inst.preds)) if d >= 3]
        checked += len(deep)
        assert all(a.plans[name].sprint[i] == -1 for name in ("score", "erbe", "exakt") for i in deep)
    assert checked > 50                                                                       # der Test prüft wirklich viele Items


# -------------------------------------------------------------------------------------------------------------------------- Stabilität

def test_sprint_one_is_less_stable_than_the_quarter_in_every_cell():
    cells = M["stability"]
    assert len(cells) == 7
    assert all(r["safe_sprint"]["mean"] < r["safe_quarter"]["mean"] for r in cells)
    assert (min(_pct(r["safe_quarter"]["mean"]) for r in cells), max(_pct(r["safe_quarter"]["mean"]) for r in cells)) == (70, 97)
    assert (min(_pct(r["safe_sprint"]["mean"]) for r in cells), max(_pct(r["safe_sprint"]["mean"]) for r in cells)) == (18, 89)


def test_near_cut_share_is_reported_from_the_messreihe():
    r = M["stability"][0]
    assert RT.de(100 * r["near_cut"]["mean"]) == "7,4" and RT.de(r["n_quarter"]["mean"]) == "62,8" and RT.de(r["n_sprint"]["mean"]) == "16,1"
    assert all(abs(c["near_cut"]["mean"] - r["near_cut"]["mean"]) < 1e-12 for c in M["stability"])   # unabhängig von der Störung (Größe der ungestörten Menge)
    assert "Im Mittel 7,4 % der 80 Items" in README and "im Mittel 62,8 Items" in README and "im Mittel 16,1 Items" in README and C.DEFAULT_N == 80


# ---------------------------------------------------------------------------------------------------------------------------- Prognose

def test_point_forecast_hit_rates():
    no_growth = [COVER[(0, h)]["punkt"]["hit"] for h in C.COVERAGE_HISTORIES]
    growth = [COVER[(10, h)]["punkt"]["hit"] for h in C.COVERAGE_HISTORIES]
    assert (min(_pct(x) for x in no_growth), max(_pct(x) for x in no_growth)) == (67, 70)
    assert (min(_pct(x) for x in growth), max(_pct(x) for x in growth)) == (42, 48)
    assert M["meta"]["coverage_w"] == 180.0 and (C.DEFAULT_CAP, C.DEFAULT_CV, C.DEFAULT_K) == (30, 30, 6)
    assert all(r["trials"] == 1200 for r in M["coverage"])


def test_band_hit_rates_and_the_growth_effect():
    hs = C.COVERAGE_HISTORIES
    assert [_pct(COVER[(0, h)]["band_ohne_zuwachs"]["hit"]) for h in hs] == [81, 86, 91, 92]
    assert [_pct(COVER[(10, h)]["band_ohne_zuwachs"]["hit"]) for h in hs] == [63, 67, 68, 71]
    assert [_pct(COVER[(10, h)]["band_mit_zuwachs"]["hit"]) for h in hs] == [80, 85, 88, 91]
    assert COVER[(0, 3)]["band_ohne_zuwachs"]["hit"] < 0.85 and COVER[(10, 3)]["band_mit_zuwachs"]["hit"] < 0.85    # bei drei Sprints Historie in beiden Fällen unter 85 %
    assert all(COVER[(10, h)]["band_mit_zuwachs"]["hit"] > COVER[(10, h)]["band_ohne_zuwachs"]["hit"] for h in hs)  # den Zuwachs mitzurechnen hilft bei jeder Länge
    assert max(r[m]["se"] for r in M["coverage"] for m in F.METHODS) < 0.0145


def test_preset_growth_underestimated_band_misses():
    res = F.coverage(12, 30.0, 30.0, 20.0, 180.0, 300, seed=1)
    assert res["band_ohne_zuwachs"][0] < 0.70
    assert C.PRESETS["Zuwachs unterschätzt"] == {"growth": 20} and C.DEFAULT_HIST == 12


# -------------------------------------------------------------------------------------------------------------------------- Preset-Texte

def test_preset_help_texts_match_the_messreihe():
    mean = lambda k: PLAN[k]["score"]["mean"]  # noqa: E731
    assert mean("dep=0") < 1.0                                                              # „Ohne Abhängigkeiten: fast so gut wie exakt“
    assert mean("dep=1") > mean("dep=0,5 (Standard)") + 2 * PLAN["dep=1"]["score"]["se"]    # „Viele Abhängigkeiten: deutlich größer als im Standardfall“
    blocker, base = PLAN["dep=1, Blocker-Faktor 0,2"], PLAN["dep=1"]
    assert blocker["score"]["mean"] > base["score"]["mean"] + 2 * blocker["score"]["se"]   # „die Lücke wächst weiter“
    assert blocker["erbe"]["mean"] / blocker["score"]["mean"] > base["erbe"]["mean"] / base["score"]["mean"]   # „die erbende Priorität schließt sie weniger gut“
    big = PLAN["dep=1, große Items 25 %"]["diff_erbe_minus_score"]["mean"]
    assert big > -3.0 and base["diff_erbe_minus_score"]["mean"] < -6.0                      # „kaum noch etwas“ gegen „viel“
    assert COVER[(0, 3)]["band_mit_zuwachs"]["hit"] < 0.85 and COVER[(10, 3)]["band_mit_zuwachs"]["hit"] < 0.85   # „Kurze Historie: Bänder halten ihr Versprechen nicht“
    assert all(0.78 < COVER[(g, 3)]["band_mit_zuwachs"]["hit"] < 0.83 for g in (0, 10))      # „Kurze Historie: etwa 80 %“
    assert C.PRESETS["Kurze Historie"] == {"hist": 3} and C.PRESETS["Große Items"] == {"dep": 1.0, "big": 25} and C.PRESETS["Blocker mit wenig Eigenwert"] == {"dep": 1.0, "enabler": 0.2}
    assert C.SP_BIG == (13, 21) and C.PRESETS["Viele Abhängigkeiten"] == {"dep": 1.0} and C.PRESETS["Ohne Abhängigkeiten"] == {"dep": 0.0}
    help_default = C.PRESET_HELP[C.DEFAULT_PRESET]
    for needle in ("80 Items", "0,5 Vorgänger", "sechs Sprints", "30 Story Points", "zwölf Sprints", "10 % Zuwachs"):
        assert needle in help_default, needle
    assert (C.DEFAULT_N, C.DEFAULT_DEP, C.DEFAULT_K, C.DEFAULT_CAP, C.DEFAULT_HIST, C.DEFAULT_GROWTH) == (80, 0.5, 6, 30, 12, 10)   # die Zahlen des Hilfetextes


def test_readme_sentences_use_the_measured_numbers():
    for needle in ("Ohne Zuwachs trifft die auf ganze Sprints aufgerundete Punktprognose in 67 bis 70 %", "(42 bis 48 %)", "12,2 % (Tabelle unten)", "kein Backlog über 5 %",
                   "0,3, 1,5, 3,2, 7,3 und 12,2 %", "haben etwa 65 % (Standardfehler etwa 5 Punkte), bei 1 etwa 92 %", "(gemessen 0, 0,10, 0,24, 0,47 und 0,91 Vorgänger je Item", "(größter Zellenmittelwert 0,82 %)",
                   "8,07 ± 0,56 Punkte (12,2 → 4,1 %)", "6,33 ± 0,98 Punkte (18,3 → 11,9 %)", "Quartal 70 bis 97 %, Sprint 1 18 bis 89 %",
                   "81, 86, 91 und 92 %", "nur 63 bis 71 %", "80, 85, 88 und 91 %", "ohne Zuwachs 74, 81, 85 und 88 %", "das Vorzeichen bei 150 Items ist nicht gesichert"):
        assert needle in README, needle


def test_band_hit_rates_are_lower_at_double_the_volume_and_the_measured_dependency_values_are_the_stated_ones():
    double = {(r["growth"], r["h"]): r for r in M["coverage_double_w"]}
    assert all(r["w"] == 2 * M["meta"]["coverage_w"] for r in double.values())
    for key, row in double.items():
        for m in ("band_ohne_zuwachs", "band_mit_zuwachs"):
            assert row[m]["hit"] < COVER[key][m]["hit"], (key, m)                       # bei jeder Länge der Historie und jedem Zuwachs tiefer als bei 180 Story Points
    assert [_pct(double[(0, h)]["band_ohne_zuwachs"]["hit"]) for h in C.COVERAGE_HISTORIES] == [74, 81, 85, 88]
    assert [round(r["edges_per_item"], 2) for r in DEPS] == [0.0, 0.10, 0.24, 0.47, 0.91]   # gemessene Vorgänger je Item gegen den Reglerwert 0 / 0,1 / 0,25 / 0,5 / 1


def test_explanations_of_items_missing_from_the_plan_state_facts_that_hold():
    """Fund der Aussagenprüfung: Die Begründung „Kapazität“ galt nicht, wenn ein Vorgänger im letzten Sprint stand. Jetzt wird jede Begründungsform an den Plänen von 20 Backlogs nachgeprüft."""
    forms = {"last": 0, "after": 0, "free": 0}
    for seed in C.SWEEP_SEEDS[:20]:
        for dep in (0.5, 1.0):
            s = Settings(seed=seed, dep=dep)
            a = ev.analyse(s)
            plan = np.array(a.plans["exakt"].sprint)
            load = [int(np.array(a.inst.sp)[plan == t].sum()) for t in range(s.k)]
            for i in range(a.inst.n):
                if plan[i] >= 0:
                    continue
                text = ev.explain_item(a, i, s.k)
                preds = a.inst.preds[i]
                if "steht im letzten Sprint, danach ist kein Sprint mehr frei" in text:
                    forms["last"] += 1
                    assert any(plan[p] == s.k - 1 for p in preds)
                elif "Nach den Sprints seiner Vorgänger hat kein Sprint genug freie Kapazität" in text or "Kein Sprint hat genug freie Kapazität" in text:
                    forms["after" if preds else "free"] += 1
                    assert a.exact.optimal and all(plan[p] >= 0 for p in preds) and not any(plan[p] == s.k - 1 for p in preds)
                    first = max((int(plan[p]) + 1 for p in preds), default=0)
                    assert all(load[t] + a.inst.sp[i] > s.cap for t in range(first, s.k))      # in keinem erlaubten Sprint ist noch Platz
    assert all(v > 0 for v in forms.values()), forms                                           # jede Form kommt in der Stichprobe wirklich vor
