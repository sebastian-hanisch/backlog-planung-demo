"""Gemeinsame Fixtures: die Mini-Instanz, an der jede Einheit von Hand geprüft wird (DEMO-PLAYBOOK §1b)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def mini():
    """4 Items, Story Points 3, 2, 3, 2, Werte 1, 10, 4, 3; Item 1 braucht Item 0; Kapazität 5, zwei Sprints.

    Handrechnung: Alle vier Items passen zusammen in zwei Sprints (Sprint 1 = Items 0 und 3 mit 5 Story Points, Sprint 2 = Items 1 und 2 mit 5), Quartalswert 1 + 10 + 4 + 3 = 18.
    Scores: 1/3, 5, 4/3, 3/2. Nach Score zuerst Item 1 (blockiert), dann 3, 2, 0: Sprint 1 = {3, 2} (Wert 7), Sprint 2 = {0} (Wert 1), Quartalswert 8.
    Mit erbender Priorität erbt Item 0 den Score 5 von Item 1: Reihenfolge 1, 0, 3, 2, Sprint 1 = {0, 3}, Sprint 2 = {1, 2}, Quartalswert 18."""
    return {"sp": (3, 2, 3, 2), "values": np.array([1.0, 10.0, 4.0, 3.0]), "preds": ((), (0,), (), ()), "cap": 5, "k": 2}
