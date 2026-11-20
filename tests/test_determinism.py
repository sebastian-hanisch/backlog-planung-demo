"""Gleiches Szenario mit gleichem Seed gibt in einem zweiten Prozess dieselben Ergebnisse (DEMO-PLAYBOOK §1d: Hash-Randomisierung darf nichts ändern)."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CODE = (
    "import json, blp_evaluation as ev\n"
    "a = ev.analyse(ev.Settings(dep=1.0, big=10))\n"
    "fc = ev.forecast_analysis(ev.Settings(), 150)\n"
    "print(json.dumps({'score': a.plans['score'].sprint, 'erbe': a.plans['erbe'].sprint, 'exakt_wert': a.plans['exakt'].value,"
    " 'q85': fc['q85_with'], 'p': fc['p_with'], 'commit': fc['commit_with']}))\n"
)


def _run(hashseed: str) -> dict:
    env = dict(os.environ, PYTHONHASHSEED=hashseed)
    out = subprocess.run([sys.executable, "-c", CODE], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_two_processes_with_different_hash_seeds_agree():
    assert _run("1") == _run("2")
