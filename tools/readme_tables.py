"""Druckt die Tabellen der README aus blp_messreihe.json (deutsche Dezimalkommas), damit README und Messreihe nicht auseinanderlaufen.

Aufruf: python tools/readme_tables.py; tests/test_claims.py prüft, dass jede dieser Zahlen in der README steht."""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def de(x: float, digits: int = 1) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def load() -> dict:
    with open(os.path.join(os.path.dirname(HERE), "blp_messreihe.json"), encoding="utf-8") as f:
        return json.load(f)


def plan_table(m: dict) -> str:
    lines = ["| Zelle | Vorgänger je Item | Items mit Vorgänger | Lücke nach Score (Mittel ± SE) | Median | 90 % der Backlogs unter | Backlogs mit Lücke über 5 % | Lücke erbende Priorität (Mittel ± SE) | Sprint 1 allein (Mittel) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in m["plan"]:
        lines.append(
            f"| {r['label']} | {de(r['edges_per_item'], 2)} | {de(100 * r['with_pred'], 0)} % | {de(r['score']['mean'])} ± {de(r['score']['se'])} % | {de(r['score']['median'])} % | "
            f"{de(r['score']['p90'])} % | {de(100 * r['share_over_5'], 0)} % | {de(r['erbe']['mean'])} ± {de(r['erbe']['se'])} % | {de(r['sprint1_gap']['mean'], 2)} % |")
    return "\n".join(lines)


def diff_table(m: dict) -> str:
    lines = ["| Zelle | Erbende Priorität minus Score (Punkte, Mittel ± SE) |", "|---|---|"]
    for r in m["plan"]:
        d = r["diff_erbe_minus_score"]
        lines.append(f"| {r['label']} | {de(d['mean'], 2)} ± {de(d['se'], 2)} |")
    return "\n".join(lines)


def stability_table(m: dict) -> str:
    lines = ["| Abweichung je Bewertung | Gewichts-α | Quartal: sicher (Mittel) | Sprint 1: sicher (Mittel) | Wackelkandidaten Quartal | Wackelkandidaten Sprint 1 |", "|---|---|---|---|---|---|"]
    for r in m["stability"]:
        lines.append(f"| {r['p']} % | {r['alpha']} | {de(100 * r['safe_quarter']['mean'], 0)} % | {de(100 * r['safe_sprint']['mean'], 0)} % | "
                     f"{de(r['shaky_quarter']['mean'])} | {de(r['shaky_sprint']['mean'])} |")
    return "\n".join(lines)


def coverage_table(m: dict) -> str:
    lines = ["| Zuwachs je Sprint | Sprints Historie | Punktprognose | 85-%-Band, Zuwachs ignoriert | 85-%-Band mit Zuwachs |", "|---|---|---|---|---|"]
    for r in m["coverage"]:
        lines.append(f"| {r['growth']} % | {r['h']} | {de(100 * r['punkt']['hit'], 0)} % | {de(100 * r['band_ohne_zuwachs']['hit'], 0)} % | {de(100 * r['band_mit_zuwachs']['hit'], 0)} % |")
    return "\n".join(lines)


def coverage_double_table(m: dict) -> str:
    lines = ["| Zuwachs je Sprint | Sprints Historie | Punktprognose | 85-%-Band, Zuwachs ignoriert | 85-%-Band mit Zuwachs |", "|---|---|---|---|---|"]
    for r in m["coverage_double_w"]:
        lines.append(f"| {r['growth']} % | {r['h']} | {de(100 * r['punkt']['hit'], 0)} % | {de(100 * r['band_ohne_zuwachs']['hit'], 0)} % | {de(100 * r['band_mit_zuwachs']['hit'], 0)} % |")
    return "\n".join(lines)


if __name__ == "__main__":
    data = load()
    for title, fn in (("Plan", plan_table), ("Unterschied", diff_table), ("Stabilität", stability_table), ("Trefferquoten", coverage_table), ("Trefferquoten, doppelter Umfang", coverage_double_table)):
        print(f"### {title}\n{fn(data)}\n")
    nb = [r["not_proven"] for r in data["plan"]]
    print("nicht bewiesen:", sum(nb), "von", sum(r["n"] for r in data["plan"]), "größte Schranke über dem Fund:", de(max(r["max_bound_gap"] for r in data["plan"]), 2), "%")
    print("Wert W der Abdeckung:", data["meta"]["coverage_w"], "Versuche je Zelle:", data["coverage"][0]["trials"], "numpy", data["meta"]["numpy"])
