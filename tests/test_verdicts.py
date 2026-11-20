"""Verdikte an von Hand gesetzten Werten (DEMO-PLAYBOOK §12): jede Zahl im Text und jede Schwelle der Art steht hier."""

import blp_evaluation as ev


def test_verdict_plan_without_dependencies_is_info_and_names_the_gap():
    kind, text = ev.verdict_plan(0.3, 0.3, 0, True)
    assert kind == "info" and "Score **0,3 %** unter dem exakten Quartalswert" in text and "Rucksackeffekt" in text


def test_verdict_plan_threshold_at_5_percent_is_inclusive():
    assert ev.verdict_plan(5.0, 2.0, 10, True)[0] == "warning"
    assert ev.verdict_plan(4.9, 2.0, 10, True)[0] == "info"


def test_verdict_plan_threshold_at_1_percent_is_inclusive():
    assert ev.verdict_plan(1.0, 0.5, 10, True)[0] == "info"
    assert ev.verdict_plan(0.9, 0.5, 10, True)[0] == "success"


def test_verdict_plan_names_both_gaps_and_whether_the_repair_helps():
    kind, text = ev.verdict_plan(12.24, 4.06, 30, True)
    assert kind == "warning" and "**12,2 %** unter dem exakten Quartalswert" in text and "**4,1 %** (besser)" in text
    _, worse = ev.verdict_plan(12.0, 12.5, 30, True)
    assert "(nicht besser)" in worse
    _, equal = ev.verdict_plan(12.0, 12.0, 30, True)
    assert "(nicht besser)" in equal                                  # gleich ist nicht besser


def test_verdict_plan_warns_that_the_gaps_are_too_small_when_the_exact_plan_is_not_proven():
    assert "eher zu klein" in ev.verdict_plan(8.0, 2.0, 10, False)[1]
    assert "eher zu klein" not in ev.verdict_plan(8.0, 2.0, 10, True)[1]


def test_verdict_sprint1_threshold_and_numbers():
    kind, text = ev.verdict_sprint1(6.0, 7.8)                          # 23,1 % darunter
    assert kind == "info" and "**23,1 %**" in text
    kind, text = ev.verdict_sprint1(99.0, 100.0)                       # genau 1 %: inklusive
    assert kind == "info" and "**1,0 %**" in text
    kind, text = ev.verdict_sprint1(99.5, 100.0)
    assert kind == "success" and "nur **0,5 %**" in text


def _summary(safe_q, safe_s, nq=60, ns=15):
    return {"safe_quarter": safe_q, "safe_sprint": safe_s, "n_quarter": nq, "n_sprint": ns}


def test_verdict_stability_thresholds_use_the_smaller_of_quarter_and_sprint_one():
    assert ev.verdict_stability(_summary(0.95, 0.90), 20)[0] == "success"      # beide mindestens 90 %
    assert ev.verdict_stability(_summary(0.95, 0.899), 20)[0] == "info"
    assert ev.verdict_stability(_summary(0.95, 0.70), 20)[0] == "info"         # 70 % inklusive
    assert ev.verdict_stability(_summary(0.95, 0.699), 20)[0] == "warning"


def test_verdict_stability_names_percentages_counts_and_the_disturbance():
    _, text = ev.verdict_stability(_summary(0.8125, 0.4, 56, 15), 20)
    assert "Bei 20 % Abweichung" in text and "**81 %** der 56 Items" in text and "**40 %** von 15 Items" in text and "mindestens 90 %" in text


def test_verdict_forecast_thresholds_and_numbers():
    assert ev.verdict_forecast(6, 0.85, 0.9, 0.9, 180, 150)[0] == "success"
    assert ev.verdict_forecast(6, 0.8499, 0.9, 0.9, 180, 150)[0] == "info"
    assert ev.verdict_forecast(6, 0.5, 0.9, 0.9, 180, 150)[0] == "info"
    assert ev.verdict_forecast(6, 0.4999, 0.9, 0.9, 180, 150)[0] == "warning"
    _, text = ev.verdict_forecast(6, 0.04, 0.25, 0.2, 180, 140.4)
    assert "**180 Story Points**" in text and "nach 6 Sprints mit **4 %** fertig" in text
    assert "ohne den Zuwachs wären es 25 %" in text and "wahren Prozess dieser Demo 20 %" in text and "lassen sich 140 Story Points" in text and "85 % Sicherheit (laut Bootstrap der Historie" in text
