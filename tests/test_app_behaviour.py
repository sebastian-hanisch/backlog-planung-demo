"""Verhalten der App im Ganzen (AppTest): Fehlerfreiheit, Presets, Permalink, Verdikt-Zeilen je Preset, Abdeckungsmessung, Paarvergleich."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import blp_constants as C

APP = str(Path(__file__).resolve().parent.parent / "app.py")
TIMEOUT = 300


def _app(query=None) -> AppTest:
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    for key, value in (query or {}).items():
        at.query_params[key] = value
    at.run()
    assert not at.exception, [str(e) for e in at.exception]
    return at


def _texts(at) -> str:
    return " ".join(e.value for kind in (at.success, at.info, at.warning, at.error) for e in kind)


def test_default_run_shows_no_error_box_and_the_documented_expanders():
    at = _app()
    assert not at.error
    labels = {e.label for e in at.expander}
    assert {"🔧 Wie wir das erreichen – vollständiger Methodenvergleich", "📐 Mathematische Formulierung", "⚠️ Annahmen, Grenzen und bekannte Probleme"} <= labels


def test_permalink_values_are_clamped_to_the_slider_bounds_and_garbage_is_ignored():
    at = _app({"n": "99999", "dep": "-3", "cap": "abc", "k": "5"})
    assert at.slider(key="n_slider").value == C.N_MAX
    assert at.slider(key="dep_slider").value == C.DEP_MIN
    assert at.slider(key="cap_slider").value == C.DEFAULT_CAP        # "abc" lässt sich nicht lesen: Standardwert
    assert at.slider(key="k_slider").value == 5


def test_a_preset_sets_all_sliders_and_the_default_preset_restores_them():
    at = _app()
    at.sidebar.button(key="preset_Blocker mit wenig Eigenwert").click().run()
    assert at.slider(key="dep_slider").value == 1.0 and at.slider(key="enabler_slider").value == 0.2
    at.slider(key="cap_slider").set_value(45).run()
    at.sidebar.button(key=f"preset_{C.DEFAULT_PRESET}").click().run()
    assert at.slider(key="dep_slider").value == C.DEFAULT_DEP and at.slider(key="enabler_slider").value == C.DEFAULT_ENABLER
    assert at.slider(key="cap_slider").value == C.DEFAULT_CAP        # auch ein später geänderter Regler geht zurück
    assert not at.exception


def test_verdict_line_of_each_preset_matches_its_help_text():
    at = _app()
    at.sidebar.button(key="preset_Ohne Abhängigkeiten").click().run()
    assert "Ohne Abhängigkeiten liegt die Reihenfolge nach Score" in _texts(at)
    at.sidebar.button(key="preset_Viele Abhängigkeiten").click().run()
    assert "Bei diesen Abhängigkeiten liegt die Reihenfolge nach Score" in _texts(at)
    at.sidebar.button(key="preset_Zuwachs unterschätzt").click().run()
    assert "ohne den Zuwachs wären es" in _texts(at)


def test_coverage_measurement_runs_on_click_and_draws_a_row_per_history_length():
    at = _app()
    before = len(at.get("plotly_chart"))                              # das Diagramm der Abdeckung erscheint erst nach dem Klick
    at.button(key="coverage_start").click().run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert len(at.get("plotly_chart")) == before + 1
    frame = at.dataframe[-1].value
    assert list(frame["Sprints Historie"]) == list(C.COVERAGE_HISTORIES)
    assert ((frame.iloc[:, 1:] >= 0) & (frame.iloc[:, 1:] <= 100)).all().all()


def test_pair_comparison_of_an_item_with_itself_says_so():
    at = _app()
    first = at.selectbox(key="pair_a").value
    at.selectbox(key="pair_b").set_value(first).run()
    assert not at.exception
    assert any("dasselbe Item" in e.value for e in at.info)


@pytest.mark.parametrize("name", list(C.PRESETS))
def test_every_preset_runs_without_exception_and_with_a_valid_plan(name):
    at = _app()
    at.sidebar.button(key=f"preset_{name}").click().run()
    assert not at.exception and not at.error
