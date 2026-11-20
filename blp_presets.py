"""Permalink (Begrenzen), Presets und Zufalls-Seed-Button (Standardmuster aus dem Demo-Portfolio)."""

import random
from dataclasses import dataclass

import streamlit as st

import blp_constants as C


@dataclass(frozen=True)
class SettingSpec:
    url_param: str
    caster: type
    default: object
    lo: float | None = None
    hi: float | None = None


SETTING_SPECS = {
    "n_slider": SettingSpec("n", int, C.DEFAULT_N, C.N_MIN, C.N_MAX),
    "dep_slider": SettingSpec("dep", float, C.DEFAULT_DEP, C.DEP_MIN, C.DEP_MAX),
    "enabler_slider": SettingSpec("enabler", float, C.DEFAULT_ENABLER, C.ENABLER_MIN, C.ENABLER_MAX),
    "big_slider": SettingSpec("big", int, C.DEFAULT_BIG, C.BIG_MIN, C.BIG_MAX),
    "corr_slider": SettingSpec("corr", float, C.DEFAULT_CORR, C.CORR_MIN, C.CORR_MAX),
    "seed_input": SettingSpec("seed", int, C.DEFAULT_SEED, 0, C.SEED_MAX),
    "wbv_slider": SettingSpec("wbv", float, C.DEFAULT_W, C.W_MIN, C.W_MAX),
    "wtc_slider": SettingSpec("wtc", float, C.DEFAULT_W, C.W_MIN, C.W_MAX),
    "wrr_slider": SettingSpec("wrr", float, C.DEFAULT_W, C.W_MIN, C.W_MAX),
    "p_slider": SettingSpec("p", int, C.DEFAULT_P, C.P_MIN, C.P_MAX),
    "alpha_slider": SettingSpec("alpha", int, C.DEFAULT_ALPHA, C.ALPHA_MIN, C.ALPHA_MAX),
    "cap_slider": SettingSpec("cap", int, C.DEFAULT_CAP, C.CAP_MIN, C.CAP_MAX),
    "k_slider": SettingSpec("k", int, C.DEFAULT_K, C.K_MIN, C.K_MAX),
    "hist_slider": SettingSpec("hist", int, C.DEFAULT_HIST, C.HIST_MIN, C.HIST_MAX),
    "cv_slider": SettingSpec("cv", int, C.DEFAULT_CV, C.CV_MIN, C.CV_MAX),
    "growth_slider": SettingSpec("growth", int, C.DEFAULT_GROWTH, C.GROWTH_MIN, C.GROWTH_MAX),
}
# Schlüssel in PRESETS -> Schlüssel im Session State; ein Preset nennt nur Abweichungen vom Standard, alle anderen Regler gehen auf ihren Standardwert zurück
PRESET_KEYS = {
    "n": "n_slider", "dep": "dep_slider", "enabler": "enabler_slider", "big": "big_slider", "corr": "corr_slider", "seed": "seed_input",
    "w_bv": "wbv_slider", "w_tc": "wtc_slider", "w_rr": "wrr_slider", "p": "p_slider", "alpha": "alpha_slider",
    "cap": "cap_slider", "k": "k_slider", "hist": "hist_slider", "cv": "cv_slider", "growth": "growth_slider",
}
SETTINGS_FIELD = {state_key: key for key, state_key in PRESET_KEYS.items()}   # Schlüssel im Session State -> Feldname in Settings


def init_session_state_defaults():
    for state_key, spec in SETTING_SPECS.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = spec.default


def bounds(state_key):
    spec = SETTING_SPECS[state_key]
    return spec.lo, spec.hi


def load_permalink_settings():
    """Einmal je Sitzung: Werte aus der Adresszeile übernehmen, auf die Reglergrenzen begrenzt."""
    if "permalink_loaded" in st.session_state:
        return
    qp = st.query_params
    for state_key, spec in SETTING_SPECS.items():
        if spec.url_param in qp:
            try:
                value = spec.caster(qp[spec.url_param])
            except (ValueError, TypeError):
                continue
            if spec.lo is not None:
                value = max(spec.lo, value)
            if spec.hi is not None:
                value = min(spec.hi, value)
            st.session_state[state_key] = value
    st.session_state["permalink_loaded"] = True


def sync_query_params(values):
    """`values`: {state_key: aktueller Wert}; die Adresszeile spiegelt die Konfiguration."""
    try:
        for state_key, value in values.items():
            st.query_params[SETTING_SPECS[state_key].url_param] = str(value)
    except Exception:
        pass


def apply_preset(name):
    preset = C.PRESETS[name]
    for key, state_key in PRESET_KEYS.items():
        st.session_state[state_key] = preset.get(key, SETTING_SPECS[state_key].default)


def aktives_preset():
    """Name des Presets, dessen Werte GENAU den aktuellen Einstellungen entsprechen, sonst None.

    Zustandslos: verglichen wird jeder Regler aus SETTING_SPECS (ein Preset ohne Eintrag für einen Regler meint dessen
    Standardwert) mit dem Session State. Ein später ergänzter Regler braucht nur seinen Eintrag in SETTING_SPECS,
    dann hebt auch seine Änderung die Markierung auf (tests/test_layout.py prüft das für jeden Regler)."""
    preset_key_of = {state_key: key for key, state_key in PRESET_KEYS.items()}
    for name, preset in C.PRESETS.items():
        if all(
            st.session_state.get(state_key, spec.default) == preset.get(preset_key_of.get(state_key), spec.default)
            for state_key, spec in SETTING_SPECS.items()
        ):
            return name
    return None


def sidebar_presets():
    """Schnellstart oben in der Seitenleiste; das aktive Preset ist hervorgehoben (`type="primary"`)."""
    if not C.PRESETS:
        return
    st.header("🎯 Schnellstart")
    st.caption("Ein Beispielszenario laden (setzt alle Regler):")
    aktiv = aktives_preset()
    for name in C.PRESETS:
        st.button(
            name, width="stretch", on_click=apply_preset, args=(name,), help=C.PRESET_HELP.get(name, ""), key=f"preset_{name}",
            type="primary" if aktiv == name else "secondary",
        )


def randomize_seed():
    st.session_state["seed_input"] = random.randint(0, C.SEED_MAX)
