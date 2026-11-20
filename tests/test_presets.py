"""Presets: Vollständigkeit, gültige Werte, Standard-Preset = Standardeinstellungen, Reglerschlüssel passen zu den Einstellungen."""

import dataclasses

import blp_constants as C
import blp_presets as P
from blp_scenario import Settings


def test_every_preset_has_help_and_only_known_keys():
    assert set(C.PRESETS) == set(C.PRESET_HELP)
    for name, preset in C.PRESETS.items():
        assert set(preset) <= set(P.PRESET_KEYS), name
        assert C.PRESET_HELP[name]


def test_preset_values_are_inside_the_slider_bounds():
    for name, preset in C.PRESETS.items():
        for key, value in preset.items():
            spec = P.SETTING_SPECS[P.PRESET_KEYS[key]]
            assert spec.lo <= value <= spec.hi, (name, key)


def test_default_preset_is_first_and_equals_the_default_settings():
    assert next(iter(C.PRESETS)) == C.DEFAULT_PRESET
    assert C.PRESETS[C.DEFAULT_PRESET] == {}
    assert Settings(**C.PRESETS[C.DEFAULT_PRESET]) == Settings()


def test_setting_specs_cover_every_preset_key():
    assert set(P.PRESET_KEYS.values()) == set(P.SETTING_SPECS)


def test_preset_keys_are_the_field_names_of_settings_and_cover_all_of_them():
    assert set(P.PRESET_KEYS) == {f.name for f in dataclasses.fields(Settings)}


def test_defaults_of_the_specs_equal_the_defaults_of_settings():
    for key, state_key in P.PRESET_KEYS.items():
        assert getattr(Settings(), key) == P.SETTING_SPECS[state_key].default, key


def test_every_preset_changes_something_except_the_default():
    for name, preset in C.PRESETS.items():
        if name == C.DEFAULT_PRESET:
            continue
        assert Settings(**preset) != Settings(), name
