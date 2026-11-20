"""Plotly-Abbildungen. Alle Achsen sind gesperrt (fixedrange), damit Touch-Geräte beim Scrollen nicht am Diagramm hängen bleiben."""

import numpy as np
import plotly.graph_objects as go

import blp_constants as C
import blp_forecast as F

PLAN_NAMES = {"score": "Reihenfolge nach Score", "erbe": "Erbende Priorität", "exakt": "Exakter Plan"}
CLASS_COLORS = {"sicher": C.COLOR_PLAN, "wackelt": C.COLOR_WARN, "sicher draußen": C.COLOR_OTHER}
METHOD_COLORS = {"punkt": C.COLOR_BAD, "band_ohne_zuwachs": C.COLOR_WARN, "band_mit_zuwachs": C.COLOR_PLAN}


def lock_axes(fig):
    fig.update_xaxes(fixedrange=True)
    fig.update_yaxes(fixedrange=True)
    return fig


def _base(fig, height=340, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
                      legend=dict(orientation="h", y=-0.25))
    return lock_axes(fig)


def build_plan_values(plans: dict):
    """Quartalswert je Verfahren; Beschriftung mit dem Abstand zum exakten Plan."""
    names = [PLAN_NAMES[k] for k in ("score", "erbe", "exakt")]
    vals = [plans[k].value for k in ("score", "erbe", "exakt")]
    text = [f"{plans[k].value:.0f}" + (f" ({plans[k].gap:.1f} % darunter)".replace(".", ",") if plans[k].gap > 0 else "") for k in ("score", "erbe", "exakt")]
    fig = go.Figure(go.Bar(x=names, y=vals, text=text, textposition="outside", cliponaxis=False, marker_color=[C.COLOR_OTHER, C.COLOR_OTHER, C.COLOR_PLAN],
                           hovertemplate="%{x}: %{y:.1f}<extra></extra>"))
    fig.update_yaxes(title_text="Quartalswert", rangemode="tozero")
    return _base(fig, height=300, legend=False)


def build_sprint_loads(sp, values, sprint, cap: int, k: int):
    """Belegte Story Points je Sprint im exakten Plan (Balken) gegen die Kapazität (gestrichelt); die Hover-Beschriftung nennt Items und Wert."""
    sprint = np.asarray(sprint)
    sp = np.asarray(sp)
    loads = [int(sp[sprint == s].sum()) for s in range(k)]
    cnt = [int((sprint == s).sum()) for s in range(k)]
    val = [float(np.asarray(values)[sprint == s].sum()) for s in range(k)]
    xs = [f"Sprint {s + 1}" for s in range(k)]
    fig = go.Figure(go.Bar(x=xs, y=loads, marker_color=C.COLOR_PLAN, customdata=list(zip(cnt, val)),
                           hovertemplate="%{x}: %{y} Story Points, %{customdata[0]} Items, Wert %{customdata[1]:.1f}<extra></extra>", name="Belegt"))
    fig.add_trace(go.Scatter(x=xs, y=[cap] * k, mode="lines", line=dict(color=C.COLOR_BAD, dash="dash"), name="Kapazität", hoverinfo="skip"))
    fig.update_yaxes(title_text="Story Points", range=[0, cap * 1.12])
    return _base(fig, height=300)


def build_stability(prob, order, classes):
    """Anteil der Störungen, in denen ein Item in der Quartalsmenge bleibt, in Rangfolge; Farbe = Einstufung."""
    prob = np.asarray(prob)
    ranks = list(range(1, len(order) + 1))
    p_by_rank = [float(prob[i]) for i in order]
    c_by_rank = [classes[i] for i in order]
    fig = go.Figure(go.Bar(x=ranks, y=[100 * p for p in p_by_rank], marker_color=[CLASS_COLORS[c] for c in c_by_rank],
                           hovertemplate="Rang %{x}: %{y:.0f} % der Störungen<extra></extra>"))
    fig.add_hline(y=100 * C.STAB_SAFE, line=dict(color="rgba(128,128,128,0.6)", dash="dot"))
    fig.add_hline(y=100 * C.STAB_OUT, line=dict(color="rgba(128,128,128,0.6)", dash="dot"))
    fig.update_xaxes(title_text="Rang nach Score")
    fig.update_yaxes(title_text="in der Quartalsmenge (%)", range=[0, 105])
    return _base(fig, height=300, legend=False)


def build_history(v, a, mu: float):
    """Velocity-Historie (Balken), Zuwachs je Sprint (Punkte) und die mittlere Planungskapazität (gestrichelt)."""
    xs = list(range(1, len(v) + 1))
    fig = go.Figure(go.Bar(x=xs, y=list(v), marker_color=C.COLOR_PLAN, name="Velocity", hovertemplate="Sprint %{x}: %{y:.1f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=xs, y=list(a), mode="markers", marker=dict(color=C.COLOR_WARN, size=9), name="Zuwachs", hovertemplate="Sprint %{x}: %{y:.1f}<extra></extra>"))
    fig.add_hline(y=mu, line=dict(color=C.COLOR_BAD, dash="dash"))
    fig.update_xaxes(title_text="Sprint der Historie", dtick=1 if len(v) <= 12 else 2)
    fig.update_yaxes(title_text="Story Points", rangemode="tozero")
    return _base(fig, height=280)


def build_forecast_cdf(res: dict, k: int):
    """Wahrscheinlichkeit, bis Sprint s fertig zu sein: Band mit Zuwachs, Band ohne Zuwachs, wahrer Prozess; senkrecht das Quartalsende."""
    xs = list(range(1, res["horizon"] + 1))
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=100 * res["cdf_without"], mode="lines", line=dict(color=C.COLOR_WARN, width=2, shape="hv"), name="Band, Zuwachs ignoriert"))
    fig.add_trace(go.Scatter(x=xs, y=100 * res["cdf_with"], mode="lines", line=dict(color=C.COLOR_PLAN, width=3, shape="hv"), name="Band mit Zuwachs"))
    fig.add_trace(go.Scatter(x=xs, y=100 * res["cdf_true"], mode="lines", line=dict(color="rgba(128,128,128,0.9)", width=2, dash="dot", shape="hv"), name="wahrer Prozess"))
    fig.add_vline(x=k, line=dict(color=C.COLOR_BAD, dash="dash"))
    fig.add_hline(y=100 * C.COMMIT_LEVEL, line=dict(color="rgba(128,128,128,0.5)", dash="dot"))
    fig.update_xaxes(title_text="Sprint", dtick=1)
    fig.update_yaxes(title_text="fertig bis zu diesem Sprint (%)", range=[0, 102])
    return _base(fig, height=320)


def build_coverage(rows: list):
    """Trefferquote der drei Prognosen je Länge der Historie; Soll beim 85-%-Band: 85 %."""
    xs = [r["h"] for r in rows]
    fig = go.Figure()
    for m in F.METHODS:
        fig.add_trace(go.Scatter(x=xs, y=[100 * r[m]["hit"] for r in rows], mode="lines+markers", line=dict(color=METHOD_COLORS[m], width=3), name=F.METHOD_LABELS[m],
                                 error_y=dict(type="data", array=[100 * r[m]["se"] for r in rows], visible=True),
                                 hovertemplate="%{x} Sprints Historie: %{y:.0f} %<extra></extra>"))
    fig.add_hline(y=100 * C.COMMIT_LEVEL, line=dict(color="rgba(128,128,128,0.6)", dash="dot"))
    fig.update_xaxes(title_text="Sprints in der Historie", type="category", categoryorder="array", categoryarray=xs)
    fig.update_yaxes(title_text="Trefferquote (%)", range=[0, 105])
    return _base(fig, height=320)


def build_dep_sweep(rows: list):
    """Vorgerechnet: Lücke der Reihenfolge nach Score und der erbenden Priorität zum exakten Plan je Abhängigkeitsdichte (Mittel, Fehlerbalken = Standardfehler)."""
    xs = [r["settings"]["dep"] for r in rows]
    fig = go.Figure()
    for key, name, color in (("score", "Reihenfolge nach Score", C.COLOR_BAD), ("erbe", "Erbende Priorität", C.COLOR_PLAN)):
        fig.add_trace(go.Scatter(x=xs, y=[r[key]["mean"] for r in rows], mode="lines+markers", line=dict(color=color, width=3), name=name,
                                 error_y=dict(type="data", array=[r[key]["se"] for r in rows], visible=True), hovertemplate="Poisson-Mittel %{x}: %{y:.1f} %<extra></extra>"))
    fig.update_xaxes(title_text="Regler: Poisson-Mittel der Vorgänger je Item", type="category", categoryorder="array", categoryarray=xs)
    fig.update_yaxes(title_text="Lücke zum exakten Plan (%)", rangemode="tozero")
    return _base(fig, height=320)
