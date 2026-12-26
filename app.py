"""Backlog planen – Reihenfolge, Quartal und Termin - interaktive Fall-Demo
Sebastian Hanisch - Operations Research und Machine Learning

Ein erfundenes Backlog wird nach WSJF bewertet, in einen Quartalsplan unter Kapazität und Abhängigkeiten gebracht (Reihenfolge nach Score gegen exakten Plan)
und auf einen Termin hin geprüft (Velocity-Historie, Zuwachs, Trefferquote der Prognosen). Aufbau und Regeln: DEMO-PLAYBOOK.md (§2).

Lauffähig mit: streamlit run app.py
"""

import numpy as np
import pandas as pd
import streamlit as st

import blp_algorithm as A
import blp_constants as C
import blp_evaluation as ev
import blp_forecast as F
from blp_layout import dunkles_design, kopf_css
from blp_presets import (
    bounds,
    init_session_state_defaults,
    load_permalink_settings,
    randomize_seed,
    sidebar_presets,
    sync_query_params,
)
from blp_scenario import COMPONENTS, Settings
from blp_texts import ASSUMPTIONS_MARKDOWN
from blp_visualization import (
    build_coverage,
    build_dep_sweep,
    build_forecast_cdf,
    build_history,
    build_plan_values,
    build_sprint_loads,
    build_stability,
)

st.set_page_config(page_title="Backlog-Planung – Sebastian Hanisch", layout="wide")


@st.cache_data(show_spinner=False)
def _analysis(n, dep, enabler, big, corr, seed, w_bv, w_tc, w_rr, cap, k):
    return ev.analyse(Settings(n=n, dep=dep, enabler=enabler, big=big, corr=corr, seed=seed, w_bv=w_bv, w_tc=w_tc, w_rr=w_rr, cap=cap, k=k))


@st.cache_data(show_spinner=False)
def _stability(n, dep, enabler, big, corr, seed, w_bv, w_tc, w_rr, cap, k, p, alpha):
    s = Settings(n=n, dep=dep, enabler=enabler, big=big, corr=corr, seed=seed, w_bv=w_bv, w_tc=w_tc, w_rr=w_rr, cap=cap, k=k)
    return A.rank_stability(ev.instance_of(s), s.weights, cap, k, p, alpha, C.STAB_DRAWS, seed + 7)


@st.cache_data(show_spinner=False)
def _forecast(seed, cap, k, hist, cv, growth, planned_sp):
    return ev.forecast_analysis(Settings(seed=seed, cap=cap, k=k, hist=hist, cv=cv, growth=growth), planned_sp)


@st.cache_data(show_spinner=False)
def _coverage(cap, cv, growth, w):
    rows = []
    for h in C.COVERAGE_HISTORIES:
        res = F.coverage(h, float(cap), float(cv), float(growth), w, C.COVERAGE_TRIALS, 9000 + h)
        rows.append({"h": h, **{m: {"hit": res[m][0], "se": res[m][1]} for m in F.METHODS}})
    return rows


@st.cache_data(show_spinner=False)
def _messreihe():
    return ev.load_messreihe()


def _de(x: float, digits: int = 1) -> str:
    """Zahl mit deutschem Dezimalkomma (nur die Zahl, nie ein ganzer Satz)."""
    return f"{x:.{digits}f}".replace(".", ",")


# Fester Kopf: nur der Titel bleibt beim Scrollen oben (Stylesheet in blp_layout.py).
st.html(kopf_css(dunkles_design()))
with st.container(key="kopf"):
    st.title("🗂️ Backlog planen – Reihenfolge, Quartal und Termin")
st.markdown(
    """
Ein Backlog hat mehr Items, als in ein Quartal passen, und manche Items brauchen andere zuerst. Die Demo bewertet ein **erfundenes Backlog** nach WSJF (Wert je Story Point),
baut daraus einen **Quartalsplan** unter Kapazität und Abhängigkeiten und fragt: **Wie viel Wert lässt die einfache Reihenfolge nach Score liegen?**
Wie **belastbar** ist die Reihenfolge, wenn Bewertungen und Gewichte nur Schätzungen sind? Und wie **sicher** ist ein **Termin**, wenn man nur die Velocity der letzten Sprints kennt?

Weiter unten: die **Kernfrage**, die **Begründung der Reihenfolge**, die **Terminprognose** und die Expander **🔧 Wie wir das erreichen – vollständiger Methodenvergleich**,
**📐 Mathematische Formulierung** und **⚠️ Annahmen, Grenzen und bekannte Probleme**.
"""
)

# erklaerseite:einfach:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/backlog-planung-erklaert.json, nicht von Hand ändern)
with st.expander("💬 In einfachen Worten"):
    st.markdown(
        """
Ein Team hat mehr Aufgaben, als in ein Quartal passen, und manche Aufgaben können erst beginnen, wenn andere fertig sind. Eine naheliegende Regel sortiert nach Nutzen je Aufwand. Sie bewertet aber jede Aufgabe für sich: Eine Vorarbeit mit wenig eigenem Nutzen rutscht nach hinten, obwohl eine wertvolle Aufgabe auf sie wartet.

Die Demo vergleicht diese Rangliste mit einem Plan, den ein Rechner über alle Aufgaben und alle Abschnitte des Zeitraums (Sprints) zugleich sucht. Sie zeigt außerdem, wie fest die Rangfolge bei unsicheren Schätzungen steht und wie verlässlich ein Termin aus der bisherigen Arbeitsgeschwindigkeit ist. Alle Daten sind erfunden.

[Ausführlich und verständlich erklärt, mit Fachteil](https://sebastianhanisch.net/backlog-planung-erklaert.html)
        """
    )
# erklaerseite:einfach:end

st.caption("🔗 Die Adresszeile oben spiegelt Ihre aktuelle Konfiguration wider – einfach kopieren, um ein Szenario zu teilen.")

load_permalink_settings()
init_session_state_defaults()

with st.sidebar:
    sidebar_presets()  # Schnellstart oben, das aktive Preset ist hervorgehoben
    st.header("📦 Backlog")
    n = st.slider("Items im Backlog", *bounds("n_slider"), key="n_slider", help="Wie viele Items das erfundene Backlog hat.")
    dep = st.slider("Vorgänger je Item (Poisson-Mittel)", *bounds("dep_slider"), step=0.05, key="dep_slider",
                    help="Poisson-Mittel der Items, die ein Item vorher braucht. Gemessen ist die Zahl etwas kleiner, weil doppelte Vorgänger entfallen (Regler 1,0 gibt etwa 0,9). 0 = keine Abhängigkeiten.")
    enabler = st.slider("Eigenwert der Blocker (Faktor)", *bounds("enabler_slider"), step=0.1, key="enabler_slider",
                        help="Faktor auf den Eigenwert von Items, die andere Items blockieren. 1 = Blocker sind so wertvoll wie die übrigen; 0,2 = technische Voraussetzungen mit wenig eigenem Wert.")
    big = st.slider("Große Items (13 und 21 SP) in %", *bounds("big_slider"), step=5, key="big_slider", help="Anteil der Items mit 13 oder 21 Story Points.")
    corr = st.slider("Zusammenhang Bewertung und Aufwand", *bounds("corr_slider"), step=0.1, key="corr_slider",
                     help="Korrelation eines gemeinsamen Faktors der Bewertungsteile mit dem Aufwand (0 = unabhängig); die Rangkorrelation im erzeugten Backlog fällt wegen der Stufen etwas kleiner aus.")
    seed = st.number_input("Zufalls-Seed", *bounds("seed_input"), key="seed_input", step=1, help="Bestimmt Backlog und Velocity-Historie.")
    st.button("🎲 Neues Backlog generieren", width="stretch", on_click=randomize_seed)
    st.header("⚖️ Bewertung (WSJF)")
    st.caption("Wert = Eigenwertfaktor × (Gewicht 1 × Geschäftswert + Gewicht 2 × Zeitkritikalität + Gewicht 3 × Risikominderung); Score = Wert ÷ Story Points.")
    w_bv = st.slider("Gewicht Geschäftswert", *bounds("wbv_slider"), step=0.25, key="wbv_slider")
    w_tc = st.slider("Gewicht Zeitkritikalität", *bounds("wtc_slider"), step=0.25, key="wtc_slider")
    w_rr = st.slider("Gewicht Risikominderung", *bounds("wrr_slider"), step=0.25, key="wrr_slider")
    p = st.slider("Abweichung je Bewertung (%)", *bounds("p_slider"), step=5, key="p_slider",
                  help="Für die Rangstabilität: Wahrscheinlichkeit, dass eine Bewertungsstufe oder ein Aufwand um eine Stufe abweicht.")
    alpha = st.slider("Gewichts-Unsicherheit (α, kleiner = unsicherer)", *bounds("alpha_slider"), key="alpha_slider",
                      help="Für die Rangstabilität: Konzentration der gestörten Gewichte (Dirichlet). Bei 2 weichen die Gewichte stark ab, bei 50 kaum.")
    st.header("🗓️ Kapazität")
    cap = st.slider("Story Points je Sprint", *bounds("cap_slider"), key="cap_slider", help="Planungskapazität; zugleich das Mittel der simulierten Velocity.")
    k = st.slider("Sprints im Quartal", *bounds("k_slider"), key="k_slider")
    st.header("📈 Velocity und Zuwachs")
    hist = st.slider("Sprints in der Historie", *bounds("hist_slider"), key="hist_slider", help="So viele vergangene Sprints kennt die Prognose.")
    cv = st.slider("Streuung der Velocity (Variationskoeffizient, %)", *bounds("cv_slider"), step=5, key="cv_slider")
    growth = st.slider("Zuwachs je Sprint (% der Velocity)", *bounds("growth_slider"), step=5, key="growth_slider",
                       help="Neuer Umfang, der in jedem Sprint zum Backlog dazukommt, in Prozent der mittleren Velocity.")

sync_query_params({
    "n_slider": int(n), "dep_slider": float(dep), "enabler_slider": float(enabler), "big_slider": int(big), "corr_slider": float(corr), "seed_input": int(seed),
    "wbv_slider": float(w_bv), "wtc_slider": float(w_tc), "wrr_slider": float(w_rr), "p_slider": int(p), "alpha_slider": int(alpha),
    "cap_slider": int(cap), "k_slider": int(k), "hist_slider": int(hist), "cv_slider": int(cv), "growth_slider": int(growth),
})

settings = Settings(int(n), float(dep), float(enabler), int(big), float(corr), int(seed), float(w_bv), float(w_tc), float(w_rr), int(p), int(alpha),
                    int(cap), int(k), int(hist), int(cv), int(growth))
with st.spinner("Rechne den exakten Plan …"):
    a = _analysis(settings.n, settings.dep, settings.enabler, settings.big, settings.corr, settings.seed, settings.w_bv, settings.w_tc, settings.w_rr,
                  settings.cap, settings.k)
inst = a.inst
exact_plan = a.plans["exakt"]
planned_sp = int(sum(inst.sp[i] for i in range(inst.n) if exact_plan.sprint[i] >= 0))

if a.violations:
    st.error("Der Prüfer hat verletzte Regeln gefunden: " + "; ".join(a.violations))

# --- Ergebnis ------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 🎯 Ergebnis: Quartalsplan")
m1, m2, m3, m4 = st.columns(4)
# Delta immer als „mein Wert minus Referenz“; die Farbe regelt delta_color="inverse" (Vorzeichen-Falle, DEMO-PLAYBOOK §2) — hier höhere Werte sind besser, also "normal".
m1.metric("Exakter Plan", f"{exact_plan.value:.0f}", delta="Referenz", delta_color="off", help="Summe der Werte der gewählten Items (bester gefundener Plan).")
m2.metric("Nach Score", f"{a.plans['score'].value:.0f}", delta=f"{a.plans['score'].value - exact_plan.value:+.0f} gegen exakt", delta_color="normal", help="Reihenfolge nach Score (Wert ÷ Story Points), Sprint für Sprint gefüllt.")
m3.metric("Erbende Priorität", f"{a.plans['erbe'].value:.0f}", delta=f"{a.plans['erbe'].value - exact_plan.value:+.0f} gegen exakt", delta_color="normal")
m4.metric(f"Items im Plan (von {inst.n})", f"{sum(1 for x in exact_plan.sprint if x >= 0)}", delta=f"{planned_sp} Story Points", delta_color="off")
col_a, col_b = st.columns(2)
with col_a:
    st.markdown("**Quartalswert je Verfahren**")
    st.plotly_chart(build_plan_values(a.plans), width="stretch", key="chart_plan_values")
with col_b:
    st.markdown("**Belegte Story Points je Sprint (exakter Plan)**")
    st.plotly_chart(build_sprint_loads(inst.sp, a.values, exact_plan.sprint, settings.cap, settings.k), width="stretch", key="chart_sprint_loads")

plan_rows = []
for i in np.argsort([(x if x >= 0 else 99) for x in exact_plan.sprint], kind="stable"):
    if exact_plan.sprint[i] >= 0:
        plan_rows.append({"Sprint": exact_plan.sprint[i] + 1, "Item": inst.key(int(i)), "Rang nach Score": int(a.rank[i]), "Story Points": inst.sp[i],
                          "Wert": float(a.values[i]), "Vorgänger": ", ".join(inst.key(p) for p in inst.preds[i])})
plan_df = pd.DataFrame(plan_rows)
with st.expander("📋 Der exakte Plan Sprint für Sprint"):
    st.dataframe(plan_df, hide_index=True, width="stretch", height=320)
    st.download_button("⬇️ Plan als CSV", plan_df.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig"), "backlog_plan.csv", "text/csv")

# --- Kernfrage -----------------------------------------------------------------------------------------------------------------------------

st.markdown("## ❓ Kernfrage: Wie viel Wert lässt die Reihenfolge nach Score liegen?")
kind, text = ev.verdict_plan(a.plans["score"].gap, a.plans["erbe"].gap, a.n_edges, a.exact.optimal)
getattr(st, kind)(text)
kind1, text1 = ev.verdict_sprint1(*a.sprint1)
getattr(st, kind1)(text1)
st.caption(
    f"Dieses Backlog: {a.n_edges} Abhängigkeiten, bei {100 * a.with_pred:.0f} % der Items mindestens ein Vorgänger; "
    f"{100 * a.reachable:.0f} % der Items haben eine Vorgängerkette, die in {settings.k} Sprints Platz hat."
)
messreihe = _messreihe()
dep_rows = [r for r in messreihe["plan"] if set(r["settings"]) == {"dep"}]
st.markdown(f"**🔬 Vorgerechnet: die Lücke wächst mit den Abhängigkeiten** ({messreihe['meta']['n_seeds']} feste Backlogs je Punkt, übrige Regler auf dem Standard; die Achse nennt den Reglerwert, die Tabelle zusätzlich den gemessenen Wert)")
st.plotly_chart(build_dep_sweep(dep_rows), width="stretch", key="chart_dep_sweep")
sweep_table = pd.DataFrame([{
    "Regler: Poisson-Mittel": r["settings"]["dep"], "Gemessen: Vorgänger je Item": r["edges_per_item"], "Score: Lücke (%)": r["score"]["mean"], "Score: Median (%)": r["score"]["median"], "Score: Anteil über 5 %": 100 * r["share_over_5"],
    "Erbende Priorität: Lücke (%)": r["erbe"]["mean"], "Sprint 1 allein (%)": r["sprint1_gap"]["mean"],
} for r in dep_rows])
st.dataframe(sweep_table, hide_index=True, width="stretch", column_config={
    "Regler: Poisson-Mittel": st.column_config.NumberColumn(format="%.2f"), "Gemessen: Vorgänger je Item": st.column_config.NumberColumn(format="%.2f"),
    "Score: Lücke (%)": st.column_config.NumberColumn(format="%.1f"), "Score: Median (%)": st.column_config.NumberColumn(format="%.1f"),
    "Score: Anteil über 5 %": st.column_config.NumberColumn(format="%.0f %%"),
    "Erbende Priorität: Lücke (%)": st.column_config.NumberColumn(format="%.1f"), "Sprint 1 allein (%)": st.column_config.NumberColumn(format="%.1f"),
})
other_rows = [r for r in messreihe["plan"] if set(r["settings"]) != {"dep"}]
if other_rows:
    st.caption("Weitere Zellen der Messreihe (Vorgänger, Blocker-Faktor, Größe der Items, Zahl der Items): " + "; ".join(
        f"{r['label']}: Score {_de(r['score']['mean'])} %, erbend {_de(r['erbe']['mean'])} %" for r in other_rows) + ". Lücke = Prozent unter dem exakten Quartalswert, Mittel über die festen Backlogs.")

st.markdown("---")

# --- Reihenfolge begründen -----------------------------------------------------------------------------------------------------------------

st.markdown("## 🧭 Reihenfolge begründen")
stab = _stability(settings.n, settings.dep, settings.enabler, settings.big, settings.corr, settings.seed, settings.w_bv, settings.w_tc, settings.w_rr,
                  settings.cap, settings.k, settings.p, settings.alpha)
classes = A.classify(stab["p_quarter"])
summary = ev.stability_summary(stab)
kind2, text2 = ev.verdict_stability(summary, settings.p)
getattr(st, kind2)(text2)
st.caption(
    f"Gestört wird {C.STAB_DRAWS}-mal: Gewichte mit α = {settings.alpha}, jede Bewertungsstufe und jeder Aufwand mit {settings.p} % um eine Stufe. "
    f"Die Menge kommt allein aus der Rangfolge (ohne Abhängigkeiten): Das Quartal umfasst nach Score {summary['n_quarter']} Items, Sprint 1 {summary['n_sprint']}. "
    f"Annahmefrei: {100 * summary['near_cut']:.0f} % der Items liegen innerhalb von ±10 % des Schwellenscores. "
    f"Wackelnde Items (mehr als {100 * C.STAB_OUT:.0f} % und weniger als {100 * C.STAB_SAFE:.0f} % der Störungen): {summary['shaky_quarter']} beim Quartal, {summary['shaky_sprint']} bei Sprint 1."
)
st.plotly_chart(build_stability(stab["p_quarter"], a.order, classes), width="stretch", key="chart_stability")

table_rows = []
for i in a.order:
    i = int(i)
    sprint = exact_plan.sprint[i]
    table_rows.append({
        "Rang": int(a.rank[i]), "Item": inst.key(i), "Epic": inst.epic[i] + 1, "SP": inst.sp[i],
        COMPONENTS[0]: inst.comps[i][0], COMPONENTS[1]: inst.comps[i][1], COMPONENTS[2]: inst.comps[i][2],
        "Wert": float(a.values[i]), "Score": float(a.score[i]), "Vorgänger": ", ".join(inst.key(p) for p in inst.preds[i]),
        "Plan": f"Sprint {sprint + 1}" if sprint >= 0 else "–", "Im Quartal bei Störung (%)": 100 * float(stab["p_quarter"][i]), "Einstufung": str(classes[i]),
        "Begründung": ev.explain_item(a, i, settings.k),
    })
table_df = pd.DataFrame(table_rows)
st.dataframe(table_df, hide_index=True, width="stretch", height=420, column_config={
    "Wert": st.column_config.NumberColumn(format="%.2f"), "Score": st.column_config.NumberColumn(format="%.2f"),
    "Im Quartal bei Störung (%)": st.column_config.NumberColumn(format="%.0f %%"),
})
st.caption("Die Einstufung beschreibt die Menge nach Score ohne Abhängigkeiten; die Spalte „Plan“ und die Begründung beschreiben den exakten Plan mit Abhängigkeiten.")

st.markdown("**Warum steht Item A vor Item B?**")
cut = max(0, min(inst.n - 1, int(stab["quarter0"].sum())))
pick_a, pick_b = st.columns(2)
fmt = lambda i: f"{inst.key(i)} (Rang {a.rank[i]}, Score {_de(a.score[i], 2)})"  # noqa: E731
item_a = pick_a.selectbox("Item A", [int(i) for i in a.order], index=0, format_func=fmt, key="pair_a")
item_b = pick_b.selectbox("Item B", [int(i) for i in a.order], index=min(cut, inst.n - 1), format_func=fmt, key="pair_b")
pr = ev.pair_reason(inst, settings.weights, item_a, item_b)
pair_df = pd.DataFrame({"Bewertungsteil": list(COMPONENTS), f"Beitrag {inst.key(item_a)}": pr["beitrag_i"], f"Beitrag {inst.key(item_b)}": pr["beitrag_j"],
                        "Unterschied": pr["differenz"]})
st.dataframe(pair_df, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="%.2f") for c in pair_df.columns[1:]})
if item_a == item_b:
    st.info("Item A und Item B sind dasselbe Item.")
else:
    st.markdown(
        f"Score {inst.key(item_a)}: **{_de(pr['score_i'], 2)}** ({inst.sp[item_a]} Story Points), Score {inst.key(item_b)}: **{_de(pr['score_j'], 2)}** ({inst.sp[item_b]} Story Points). "
        f"Den größten Unterschied macht der Bewertungsteil **{pr['wichtigster']}**. Ein Beitrag ist Eigenwertfaktor × Gewicht × Stufe ÷ Story Points."
    )

st.markdown("---")

# --- Termin ---------------------------------------------------------------------------------------------------------------------------------

st.markdown("## 📅 Termin und Zusage")
fc = _forecast(settings.seed, settings.cap, settings.k, settings.hist, settings.cv, settings.growth, planned_sp)
kind3, text3 = ev.verdict_forecast(settings.k, fc["p_with"], fc["p_without"], fc["p_true"], fc["w"], fc["commit_with"])
getattr(st, kind3)(text3)
f1, f2, f3, f4 = st.columns(4)
f1.metric("Punktprognose", f"Sprint {fc['punkt']}", delta=f"Quartal hat {settings.k} Sprints", delta_color="off", help="Umfang ÷ mittlere Velocity der Historie, aufgerundet.")
f2.metric("85-%-Band (Sprint)", f"Sprint {fc['q85_with']}", delta=f"50 %: Sprint {fc['q50_with']}; ohne Zuwachs: {fc['q85_without']}", delta_color="off",
          help="Sprint, bis zu dem der Umfang mit 85 % (bzw. 50 %) Wahrscheinlichkeit fertig ist, Bootstrap der Historie mit Zuwachs; zum Vergleich das 85-%-Band ohne Zuwachs.")
f3.metric("Zusage (85 %)", f"{fc['commit_with']:.0f} SP", delta=f"ohne Zuwachs: {fc['commit_without']:.0f} SP", delta_color="off",
          help="Story Points, die in der Zeit des Quartals mit 85 % Wahrscheinlichkeit mindestens geschafft werden (Bootstrap der Historie).")
f4.metric("Fertig im Quartal", f"{100 * fc['p_with']:.0f} %", delta=f"wahrer Prozess: {100 * fc['p_true']:.0f} %", delta_color="off",
          help="Wahrscheinlichkeit, dass der Umfang des Plans nach den Sprints des Quartals fertig ist (Band mit Zuwachs), gegen den wahren Prozess der Demo.")
t1, t2 = st.columns(2)
with t1:
    st.markdown("**Velocity-Historie**")
    st.plotly_chart(build_history(fc["v"], fc["a"], float(settings.cap)), width="stretch", key="chart_history")
with t2:
    st.markdown("**Wahrscheinlichkeit, bis zu einem Sprint fertig zu sein**")
    st.plotly_chart(build_forecast_cdf(fc, settings.k), width="stretch", key="chart_cdf")
held, total = fc["backtest"]
if total == 0:
    st.caption(f"Rückprüfung auf der eigenen Historie: Bei {settings.hist} Sprints gibt es keinen Ursprung (nötig: mindestens {C.BACKTEST_MIN_HISTORY + min(C.BACKTEST_HORIZON, settings.k)} Sprints).")
else:
    st.caption(
        f"Rückprüfung auf der eigenen Historie: Die Zusage für die nächsten {min(C.BACKTEST_HORIZON, settings.k)} Sprints hätte an {held} von {total} Ursprüngen gehalten "
        f"(Soll bei {100 * C.COMMIT_LEVEL:.0f} %: {100 * C.COMMIT_LEVEL * total:.1f} von {total})."
    )

st.markdown("**🔬 Wie belastbar ist ein 85-%-Band bei so kurzer Historie?**")
st.caption(f"Misst nach, wie oft die drei Prognosen gehalten hätten: {C.COVERAGE_TRIALS} Versuche je Länge der Historie, jeder mit frischer Historie und frischer Zukunft aus dem wahren Prozess, "
           f"Umfang {fc['w']:.0f} Story Points. Dauert einige Sekunden.")
cov_args = (settings.cap, settings.cv, settings.growth, fc["w"])
if st.button("Trefferquoten nachmessen", key="coverage_start"):
    st.session_state["coverage_done"] = cov_args
if st.session_state.get("coverage_done") == cov_args:
    with st.spinner("Messe Trefferquoten …"):
        cov_rows = _coverage(*cov_args)
    st.plotly_chart(build_coverage(cov_rows), width="stretch", key="chart_coverage")
    cov_df = pd.DataFrame([{"Sprints Historie": r["h"], **{F.METHOD_LABELS[m]: 100 * r[m]["hit"] for m in F.METHODS}} for r in cov_rows])
    st.dataframe(cov_df, hide_index=True, width="stretch", column_config={F.METHOD_LABELS[m]: st.column_config.NumberColumn(format="%.0f %%") for m in F.METHODS})
    st.caption("Die Bänder sollen 85 % halten; die Punktprognose hat kein Versprechen. Fehlerbalken: Standardfehler der Trefferquote.")

st.markdown("---")

# --- Methodenvergleich ---------------------------------------------------------------------------------------------------------------------

with st.expander("🔧 Wie wir das erreichen – vollständiger Methodenvergleich"):
    tab_score, tab_erbe, tab_exact = st.tabs(["Reihenfolge nach Score", "Erbende Priorität", "🧮 Exakt (HiGHS)"])
    with tab_score:
        st.markdown(
            "Die Items werden nach Score (Wert ÷ Story Points) sortiert. Sprint für Sprint wird in dieser Reihenfolge gefüllt: Ein Item kommt in den Sprint, wenn es noch frei ist, "
            "in die restliche Kapazität passt und alle Vorgänger in früheren Sprints stehen; sonst wird es übersprungen. "
            f"Ergebnis hier: Quartalswert **{a.plans['score'].value:.0f}**, {_de(a.plans['score'].gap)} % unter dem exakten Plan."
        )
    with tab_erbe:
        st.markdown(
            "Dieselbe Füllung, aber ein Vorgänger erbt den höchsten Score seiner (auch mittelbaren) Nachfolger. Das ist eine naheliegende Faustregel: „Blocker bekommen die Priorität dessen, was sie blockieren“. "
            "In der vorgerechneten Messreihe (Tabelle oben und README; 80 Items, sechs Sprints à 30 Story Points) senkt sie die Lücke bis zu einem Poisson-Mittel von einem Vorgänger je Item deutlich; bei 25 % großen Items und bei 150 Items zeigte sie keinen sicheren Unterschied zur Reihenfolge nach Score. "
            "Eine mögliche Deutung (nicht gemessen): Der Vorgänger belegt Kapazität für einen Nachfolger, der im Quartal nicht mehr drankommt. "
            f"Ergebnis hier: Quartalswert **{a.plans['erbe'].value:.0f}**, {_de(a.plans['erbe'].gap)} % unter dem exakten Plan."
        )
    with tab_exact:
        if a.exact.optimal:
            status = "Optimalität bewiesen."
        else:
            status = (f"Zeitgrenze von {C.SOLVER_TIME_LIMIT:.0f} s erreicht: bester gefundener Plan, obere Schranke {a.exact.bound:.1f} "
                      f"({_de(100 * (a.exact.bound - exact_plan.value) / exact_plan.value)} % über dem Plan).")
        st.markdown(
            "Ein gemischt-ganzzahliges Programm (HiGHS über `scipy.optimize.milp`) wählt Items und Sprints gleichzeitig. "
            "Die Vorrangbedingung steht kumulativ („Item i steht bis Sprint t“ höchstens „Vorgänger steht bis Sprint t − 1“), das ist straffer als die einfache Form; in einem Vormessungsfall mit 60 Items rechnete sie 1,9 s statt 55 s (Einzelfall, README). "
            f"Status: **{status}** Plan: Quartalswert **{exact_plan.value:.0f}**."
        )

with st.expander("📐 Mathematische Formulierung"):
    # erklaerseite:lesehilfe:start (erzeugt von tools/set_demo_explainer.py (Website-Repo) aus tools/content/explainers/backlog-planung-erklaert.json, nicht von Hand ändern)
    st.markdown(
        r"""
**Lesehilfe.** Gegeben sind $n$ Items mit Story Points, drei Bewertungsteilen und Vorgängern; gesucht ist, welche Items in welchen der $K$ Sprints stehen, damit die Summe der Werte möglichst groß ist.

| Symbol | Bedeutung |
|---|---|
| $s_i$ | Story Points von Item $i$ |
| $c_{i1}, c_{i2}, c_{i3}$ | Geschäftswert, Zeitkritikalität, Risikominderung von Item $i$ |
| $w_1, w_2, w_3$ | Gewichte der Bewertungsteile |
| $f_i$ | Eigenwertfaktor (Blocker-Faktor bei Items, die andere blockieren, sonst 1) |
| $E$ | Menge der Paare $(p, i)$: $p$ ist Vorgänger von $i$ |
| $C$, $K$ | Kapazität je Sprint, Zahl der Sprints |
| $x_{it}$ | 1, wenn Item $i$ in Sprint $t$ steht |

[Schritt für Schritt erklärt, mit Herleitung und Literatur](https://sebastianhanisch.net/backlog-planung-erklaert.html#fachleute)
        """
    )
    # erklaerseite:lesehilfe:end
    st.markdown(
        "**Lesehilfe.** Gegeben sind $n$ Items mit Story Points, drei Bewertungsteilen und Vorgängern; gesucht ist, welche Items in welchen der $K$ Sprints stehen, "
        "damit die Summe der Werte möglichst groß ist."
    )
    st.markdown(
        "| Symbol | Bedeutung |\n|---|---|\n"
        "| $s_i$ | Story Points von Item $i$ |\n| $c_{i1}, c_{i2}, c_{i3}$ | Geschäftswert, Zeitkritikalität, Risikominderung von Item $i$ (Stufen 1, 2, 3, 5, 8, 13, 20) |\n"
        "| $w_1, w_2, w_3$ | Gewichte der Bewertungsteile |\n| $f_i$ | Eigenwertfaktor (Blocker-Faktor bei Items, die andere blockieren, sonst 1) |\n"
        "| $E$ | Menge der Paare $(p, i)$: $p$ ist Vorgänger von $i$ |\n| $C$, $K$ | Kapazität je Sprint, Zahl der Sprints |\n| $x_{it}$ | 1, wenn Item $i$ in Sprint $t$ steht |"
    )
    st.latex(r"v_i = f_i \sum_{c=1}^{3} w_c\, c_{ic}, \qquad \text{Score}_i = \frac{v_i}{s_i}")
    st.latex(r"\max \sum_{i=1}^{n} v_i \sum_{t=1}^{K} x_{it}")
    st.latex(r"\sum_{t=1}^{K} x_{it} \le 1 \qquad \text{für alle } i")
    st.latex(r"\sum_{i=1}^{n} s_i\, x_{it} \le C \qquad \text{für alle } t")
    st.latex(r"\sum_{u \le t} x_{iu} \;\le\; \sum_{u < t} x_{pu} \qquad \text{für alle } (p, i) \in E,\; t = 1, \dots, K")
    st.latex(r"x_{it} \in \{0, 1\}")
    st.markdown(
        "**Prognose.** $V_u$ ist die Velocity und $A_u$ der Zuwachs in Sprint $u$, $W$ der Umfang des Plans. Die Fertigstellung ist der erste Sprint, in dem die Nettoleistung den Umfang erreicht; "
        "das Band zieht dafür aus der Historie mit Zurücklegen ganze Sprints (Velocity und Zuwachs desselben Sprints zusammen):"
    )
    st.latex(r"T = \min \Big\{ t : \sum_{u=1}^{t} (V_u - A_u) \ge W \Big\}")
    st.markdown("Die Zusage mit 85 % Sicherheit ist das 15-%-Quantil der Summe der Nettoleistung über die Sprints des Quartals.")
    st.markdown(
        "Der Plan ist ein vollständiges Modell mit Binärvariablen, Einmal-Bedingung, Kapazität und Vorrang. Nicht darin: Teilbarkeit von Items, Teamfähigkeiten, Items über mehrere Sprints, mehrere Ziele."
    )

with st.expander("⚠️ Annahmen, Grenzen und bekannte Probleme"):
    st.markdown(ASSUMPTIONS_MARKDOWN)

st.markdown("---")
st.caption(
    "Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – "
    "Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). "
    "Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html)."
)
