"""Vorgerechnete Messreihe der Demo (mit dem Code der Demo, auf den festen Seeds `SWEEP_SEEDS`). Schreibt blp_messreihe.json.

Aufruf (aus dem Repo-Ordner): python tools/messreihe.py [Prozesse]
Die App liest die Datei (Diagramm „vorgerechnet“), tests/test_claims.py rechnet Stichproben davon neu und die README nennt genau diese Zahlen."""

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import blp_algorithm as A  # noqa: E402
import blp_constants as C  # noqa: E402
import blp_evaluation as ev  # noqa: E402
import blp_forecast as F  # noqa: E402
from blp_scenario import Settings, instance_of  # noqa: E402

PLAN_CELLS = [
    ("dep=0", dict(dep=0.0)), ("dep=0,1", dict(dep=0.1)), ("dep=0,25", dict(dep=0.25)), ("dep=0,5 (Standard)", dict(dep=0.5)), ("dep=1", dict(dep=1.0)),
    ("dep=1, Blocker-Faktor 0,2", dict(dep=1.0, enabler=0.2)), ("dep=1, große Items 25 %", dict(dep=1.0, big=25)), ("dep=1, n=150", dict(dep=1.0, n=150)),
]
STAB_CELLS = [(0, 50), (0, 20), (0, 5), (0, 2), (20, 20), (40, 20), (40, 2)]
COVERAGE_GROWTH = (0, 10)


def _plan_one(args):
    kw, seed = args
    s = Settings(seed=seed, **kw)
    a = ev.analyse(s)
    g1, e1 = a.sprint1
    return {"seed": seed, "gap_score": a.plans["score"].gap, "gap_erbe": a.plans["erbe"].gap,
            "sprint1_gap": ev.gap_percent(g1, e1), "optimal": a.exact.optimal,
            "bound_gap": (100.0 * (a.exact.bound - a.plans["exakt"].value) / a.plans["exakt"].value) if not a.exact.optimal and a.plans["exakt"].value > 0 else 0.0,
            "edges_per_item": a.n_edges / a.inst.n, "with_pred": a.with_pred, "reachable": a.reachable}


def _stab_one(args):
    p, alpha, seed = args
    s = Settings(seed=seed)
    inst = instance_of(s)
    stab = A.rank_stability(inst, s.weights, s.cap, s.k, p, alpha, C.STAB_DRAWS, seed + 7)
    return ev.stability_summary(stab)


def _cov_one(args):
    h, growth, w, seed = args
    return F.coverage(h, float(C.DEFAULT_CAP), float(C.DEFAULT_CV), float(growth), w, C.COVERAGE_TRIALS * 2, seed)


def _ms(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "se": float(x.std(ddof=1) / np.sqrt(len(x))), "median": float(np.median(x)), "p90": float(np.percentile(x, 90))}


def _coverage_rows(ex, w):
    jobs = [(h, g, w, 5000 + 17 * h + g) for g in COVERAGE_GROWTH for h in C.COVERAGE_HISTORIES]
    rows = []
    for (h, g, _, _), res in zip(jobs, ex.map(_cov_one, jobs)):
        rows.append({"h": h, "growth": g, "w": w, "trials": C.COVERAGE_TRIALS * 2, **{m: {"hit": res[m][0], "se": res[m][1]} for m in F.METHODS}})
        print("cov", w, h, g, {m: round(res[m][0], 2) for m in F.METHODS}, flush=True)
    return rows


def _plan_umfang() -> float:
    base = ev.analyse(Settings())
    return float(sum(base.inst.sp[i] for i in range(base.inst.n) if base.plans["exakt"].sprint[i] >= 0))


def main():
    procs = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 6
    path = os.path.join(os.path.dirname(HERE), C.MESSREIHE_FILE)
    if "--coverage-only" in sys.argv:       # nur die Trefferquoten neu rechnen und in die vorhandene Datei schreiben (Plan und Stabilität bleiben)
        with open(path, encoding="utf-8") as f:
            out = json.load(f)
        w = _plan_umfang()
        with ProcessPoolExecutor(max_workers=procs) as ex:
            out["meta"]["coverage_w"] = w
            out["coverage"] = _coverage_rows(ex, w)
            out["coverage_double_w"] = _coverage_rows(ex, 2 * w)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        return
    t0 = time.time()
    out = {"meta": {"seeds": [C.SWEEP_SEEDS[0], C.SWEEP_SEEDS[-1]], "n_seeds": len(C.SWEEP_SEEDS), "numpy": np.__version__, "defaults": {
        "n": C.DEFAULT_N, "cap": C.DEFAULT_CAP, "k": C.DEFAULT_K, "cv": C.DEFAULT_CV, "growth": C.DEFAULT_GROWTH}}, "plan": [], "stability": [], "coverage": []}
    with ProcessPoolExecutor(max_workers=procs) as ex:
        for label, kw in PLAN_CELLS:
            rows = list(ex.map(_plan_one, [(kw, sd) for sd in C.SWEEP_SEEDS], chunksize=2))
            gs, ge = np.array([r["gap_score"] for r in rows]), np.array([r["gap_erbe"] for r in rows])
            out["plan"].append({
                "label": label, "settings": kw, "n": len(rows), "score": _ms(gs), "erbe": _ms(ge), "diff_erbe_minus_score": _ms(ge - gs),
                "share_over_5": float((gs > 5).mean()), "sprint1_gap": _ms([r["sprint1_gap"] for r in rows]), "not_proven": int(sum(not r["optimal"] for r in rows)),
                "max_bound_gap": float(max(r["bound_gap"] for r in rows)), "edges_per_item": float(np.mean([r["edges_per_item"] for r in rows])),
                "with_pred": float(np.mean([r["with_pred"] for r in rows])), "reachable": float(np.mean([r["reachable"] for r in rows])),
            })
            print(label, round(out["plan"][-1]["score"]["mean"], 1), round(out["plan"][-1]["erbe"]["mean"], 1), round(time.time() - t0), "s", flush=True)
        for p, alpha in STAB_CELLS:
            rows = list(ex.map(_stab_one, [(p, alpha, sd) for sd in C.SWEEP_SEEDS], chunksize=2))
            out["stability"].append({"p": p, "alpha": alpha, "n": len(rows), "safe_quarter": _ms([r["safe_quarter"] for r in rows]),
                                     "safe_sprint": _ms([r["safe_sprint"] for r in rows]), "shaky_quarter": _ms([r["shaky_quarter"] for r in rows]),
                                     "shaky_sprint": _ms([r["shaky_sprint"] for r in rows]), "near_cut": _ms([r["near_cut"] for r in rows]),
                                     "n_quarter": _ms([r["n_quarter"] for r in rows]), "n_sprint": _ms([r["n_sprint"] for r in rows])})
            print("stab", p, alpha, round(out["stability"][-1]["safe_quarter"]["mean"], 2), round(out["stability"][-1]["safe_sprint"]["mean"], 2), flush=True)
        w = _plan_umfang()
        out["meta"]["coverage_w"] = w
        out["coverage"] = _coverage_rows(ex, w)
        out["coverage_double_w"] = _coverage_rows(ex, 2 * w)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("fertig", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
