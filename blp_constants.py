"""Konstanten: Regler-Grenzen, feste Annahmen, Farben und Presets."""

# --- Backlog -----------------------------------------------------------------------------------------------------------------------------
N_MIN, N_MAX, DEFAULT_N = 30, 150, 80                  # Items im Backlog; Löser am Maximum: 150 Items x 8 Sprints = 1.200 Binärvariablen (HiGHS, Zeitgrenze unten)
DEP_MIN, DEP_MAX, DEFAULT_DEP = 0.0, 1.5, 0.5          # Poisson-Mittel der Vorgänger je Item (gemessen etwas weniger: doppelte Vorgänger entfallen, das erste Item hat keinen)
ENABLER_MIN, ENABLER_MAX, DEFAULT_ENABLER = 0.2, 1.0, 1.0  # Faktor auf den Eigenwert von Items, die andere blockieren
BIG_MIN, BIG_MAX, DEFAULT_BIG = 0, 30, 5               # Anteil großer Items (13 und 21 Story Points) in Prozent
CORR_MIN, CORR_MAX, DEFAULT_CORR = 0.0, 0.8, 0.3       # Rangkorrelation zwischen Bewertung und Aufwand (latenter Faktor)
SEED_MAX, DEFAULT_SEED = 999999, 35

# --- Bewertung (WSJF) ---------------------------------------------------------------------------------------------------------------------
W_MIN, W_MAX, DEFAULT_W = 0.25, 3.0, 1.0               # Gewicht je Bewertungsteil (Geschäftswert, Zeitkritikalität, Risikominderung)
P_MIN, P_MAX, DEFAULT_P = 0, 40, 20                    # Wahrscheinlichkeit in Prozent, dass eine Bewertung um eine Stufe abweicht
ALPHA_MIN, ALPHA_MAX, DEFAULT_ALPHA = 2, 50, 20        # Dirichlet-Konzentration der Gewichte: kleiner = unsicherer
SCALE = (1, 2, 3, 5, 8, 13, 20)                        # WSJF-Skala der drei Bewertungsteile
SCALE_P = (0.15, 0.25, 0.25, 0.15, 0.10, 0.07, 0.03)   # Häufigkeit der Stufen im erzeugten Backlog
SP_SMALL = (1, 2, 3, 5, 8)                             # Story Points der nicht großen Items
SP_SMALL_P = (0.18, 0.29, 0.29, 0.17, 0.07)
SP_BIG = (13, 21)                                      # Story Points der großen Items
SP_BIG_P = (0.7, 0.3)
STAB_DRAWS = 300                                       # Störungen je Auswertung der Rangstabilität
STAB_SAFE, STAB_OUT = 0.9, 0.1                         # "sicher" ab 90 % der Störungen, "sicher draußen" bis 10 %

# --- Kapazität ----------------------------------------------------------------------------------------------------------------------------
CAP_MIN, CAP_MAX, DEFAULT_CAP = 10, 60, 30             # Story Points je Sprint (Planungskapazität)
K_MIN, K_MAX, DEFAULT_K = 2, 8, 6                      # Sprints im Quartal
SOLVER_TIME_LIMIT = 8.0                                # Sekunden je exakter Lösung; danach "bester gefundener Plan" mit Schranke
SOLVER_REL_GAP = 1e-6
# --- Prognose ------------------------------------------------------------------------------------------------------------------------------
HIST_MIN, HIST_MAX, DEFAULT_HIST = 3, 24, 12           # Sprints Velocity-Historie
CV_MIN, CV_MAX, DEFAULT_CV = 5, 50, 30                 # Variationskoeffizient der Velocity in Prozent
GROWTH_MIN, GROWTH_MAX, DEFAULT_GROWTH = 0, 30, 10     # Scope-Zuwachs je Sprint in Prozent der mittleren Velocity
HORIZON = 40                                           # Sprints, die die Simulation höchstens betrachtet (danach "später")
N_MC = 1000                                            # Bootstrap-Läufe je Prognose
COVERAGE_TRIALS = 600                                  # Versuche der Abdeckungsmessung in der App (Standardfehler um 1,5 Punkte)
COVERAGE_HISTORIES = (3, 6, 12, 24)
BACKTEST_MIN_HISTORY = 4                               # früheste Historienlänge, ab der die Rückprüfung einen Ursprung setzt
BACKTEST_HORIZON = 3                                   # Sprints, die die Rückprüfung vorausschaut
COMMIT_LEVEL = 0.85                                    # Sicherheit der Zusagemenge

# --- Messreihe (vorgerechnet, tools/messreihe.py) -----------------------------------------------------------------------------------------
DEP_SWEEP = (0.0, 0.1, 0.25, 0.5, 1.0)                 # Abhängigkeitsdichten der vorgerechneten Reihe
SWEEP_SEEDS = tuple(range(100000, 100100))             # feste Instanzen: nie ein einzelner Seed als Befund
MESSREIHE_FILE = "blp_messreihe.json"

# --- Farben ---------------------------------------------------------------------------------------------------------------------------------
COLOR_PLAN = "#2F6B65"
COLOR_OTHER = "rgba(150,150,150,0.55)"
COLOR_LINE = "#4c78a8"
COLOR_WARN = "#d9822b"
COLOR_BAD = "#b2403f"

DEFAULT_PRESET = "Standardfall (Voreinstellung)"
PRESETS = {
    DEFAULT_PRESET: {},
    "Ohne Abhängigkeiten": {"dep": 0.0},
    "Viele Abhängigkeiten": {"dep": 1.0},
    "Blocker mit wenig Eigenwert": {"dep": 1.0, "enabler": 0.2},
    "Große Items": {"dep": 1.0, "big": 25},
    "Zuwachs unterschätzt": {"growth": 20},
    "Kurze Historie": {"hist": 3},
}
PRESET_HELP = {
    DEFAULT_PRESET: "80 Items, im Mittel 0,5 Vorgänger je Item (Poisson-Mittel), sechs Sprints à 30 Story Points, Velocity-Historie von zwölf Sprints, 10 % Zuwachs je Sprint.",
    "Ohne Abhängigkeiten": "Kein Item braucht einen Vorgänger. Dann ist die Reihenfolge nach Wert je Story Point fast so gut wie der exakte Plan.",
    "Viele Abhängigkeiten": "Poisson-Mittel von einem Vorgänger je Item (gemessen 0,9): die Lücke der Reihenfolge nach Score ist deutlich größer als im Standardfall.",
    "Blocker mit wenig Eigenwert": "Ein Item, das andere blockiert, hat nur 20 % seines Wertes (technische Voraussetzungen). Die Lücke der Reihenfolge nach Score wächst weiter, und die erbende Priorität schließt anteilig weniger von ihr.",
    "Große Items": "25 % der Items haben 13 oder 21 Story Points; bei einem Vorgänger je Item bringt die einfache Reparatur (Vorgänger erben die Priorität) kaum noch etwas gegenüber der Reihenfolge nach Score.",
    "Zuwachs unterschätzt": "Jeden Sprint kommen 20 % einer Velocity an neuem Umfang dazu; das 85-%-Band ohne Zuwachs ist dann deutlich zu optimistisch.",
    "Kurze Historie": "Nur drei Sprints Historie: Die 85-%-Bänder halten dann etwa 80 % (Messreihe, Umfang 180 Story Points) und damit ihr Versprechen nicht.",
}
