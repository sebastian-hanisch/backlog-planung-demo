# Backlog planen – Reihenfolge, Quartal und Termin – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-backlog-planung-demo.streamlit.app/)**

Fall-Demo für die Website „Sebastian Hanisch – Operations Research und Machine Learning“ (`demos.html`). Vehikel ist ein **erfundenes Backlog**: Items mit Story Points, einer WSJF-Bewertung
(Geschäftswert, Zeitkritikalität, Risikominderung) und Abhängigkeiten, dazu eine Velocity-Historie. Die Demo baut daraus einen **Quartalsplan** unter Kapazität und Abhängigkeiten (Reihenfolge nach
Score, Reihenfolge mit erbender Priorität und exakter Plan per HiGHS), **begründet die Reihenfolge** (Zerlegung des Scores, Paarvergleich, Stabilität gegen Schätzfehler) und **prüft einen Termin**
(Bootstrap-Bänder aus der Velocity-Historie, mit und ohne Scope-Zuwachs, samt Nachmessung der Trefferquote).

## Warum dieses Problem

Ein Backlog hat mehr Items, als in ein Quartal passen, und manche Items brauchen andere zuerst. Wer nach Wert je Story Point sortiert und Sprint für Sprint auffüllt, wendet eine naheliegende Faustregel an.
Die Kernfrage der Demo: **Wie viel Wert lässt diese Reihenfolge gegenüber dem exakten Plan liegen, wie belastbar ist sie, wenn Bewertungen nur Schätzungen sind, und wie sicher ist ein Termin aus der Velocity?**
Die Demo beantwortet sie an erfundenen Daten; was sie für ein echtes Backlog bedeutet, hängt stark davon ab, wie viele Abhängigkeiten es hat, und von der Größe des Backlogs im Verhältnis zur Quartalskapazität (Abschnitt „Ehrliche Grenzen“).

## Befunde und Korrekturen gegenüber dem Plan

Vor dem Bau gab es eine Vormessung mit anderem Generator (Werte lognormal statt aus WSJF-Teilen, 100 Items, 150 Backlogs je Zelle; Ordner `backlog-planung/messreihe_vorab`, nicht in diesem Repo, **Messung dieser README, nicht im Test**).
Was der Bau daran geändert hat:

- **Die Größe der Lücke hängt am Generator.** Die Vormessung fand bei einem Poisson-Mittel von einem Vorgänger je Item (gemessen 0,9 Vorgänger je Item) im Mittel 17,0 % Lücke der Reihenfolge nach Score, die Demo mit WSJF-Werten und 80 Items bei demselben Reglerwert 12,2 % (Tabelle unten). Die Richtung stimmt in beiden, die Zahl der Vormessung steht deshalb nirgends in der App.
- **Vermutung widerlegt: „Planung nach mittlerer Velocity trifft nur etwa in der Hälfte der Fälle.“** Ohne Zuwachs trifft die auf ganze Sprints aufgerundete Punktprognose in 67 bis 70 % der Fälle (Vormessung 59 bis 75 %); die Hälfte gilt nur mit Zuwachs (42 bis 48 %).
- **Die einfache Reparatur ist keine allgemeine.** Die Vormessung deutete an, dass die erbende Priorität bei großen Backlogs kippt; die Demo bestätigt das nur als „kein sicherer Unterschied“ (Tabelle „Erbende Priorität minus Score“), nicht als Verschlechterung.
- **Formulierung des Plans.** Die Vorrangbedingung steht kumulativ („Item i steht bis Sprint t“ höchstens „Vorgänger steht bis Sprint t − 1“); in der Vormessung brauchte ein Fall mit 60 Items mit der schwachen Form 55 s und mit der kumulativen 1,9 s (Einzelfall, Messung dieser README).
- **Gleichstände des Lösers.** Items ohne Wertunterschied landeten in beliebigen Sprints. Ein Bonus für frühe Sprints im Ziel ließ die Optimalitätsbeweise in 8 s bei 16 von 100 Backlogs der Standardzellen scheitern (Zwischenmessung dieser README, nicht im Test); jetzt löst HiGHS ohne Bonus und `compact_plan` rückt den fertigen Plan nach vorn (Wert und Auswahl bleiben gleich).

## Modell

Ein Quartal hat $K$ Sprints mit je $C$ Story Points. Der Wert eines Items ist Eigenwertfaktor mal gewichtete Summe der drei Bewertungsteile, der Score der Wert je Story Point. Ein Plan ordnet jedem Item einen Sprint oder „nicht im Quartal“ zu;
ein gewähltes Item braucht alle Vorgänger gewählt und in einem früheren Sprint. Ziel: Summe der Werte der gewählten Items. Die Formeln stehen im 📐-Expander der App; der Plan ist ein vollständiges Modell (Binärvariablen, Einmal-Bedingung, Kapazität, Vorrang).
Die Prognose ist ein Bootstrap: Aus den letzten $h$ Sprints werden mit Zurücklegen ganze Sprints gezogen, Fertigstellung ist der erste Sprint, in dem die Nettoleistung (Velocity minus Zuwachs) den Umfang erreicht.

## Methodik

- **Reihenfolge nach Score:** nach Wert ÷ Story Points sortieren, Sprint für Sprint in dieser Reihenfolge füllen (ein Item kommt in den Sprint, wenn es frei ist, hineinpasst und alle Vorgänger in früheren Sprints stehen; sonst wird es übersprungen).
- **Erbende Priorität:** dasselbe, aber ein Vorgänger erbt den höchsten Score seiner (auch mittelbaren) Nachfolger.
- **Exakt:** gemischt-ganzzahliges Programm mit HiGHS (`scipy.optimize.milp`), Zeitgrenze 8 s je Plan; bei Zeitgrenze zeigt die App den besten gefundenen Plan mit oberer Schranke und sagt, dass die Lücken dann eher zu klein sind.
- **Rangstabilität:** 300 Störungen je Auswertung; Gewichte mal 3 · Dirichlet($\alpha$, $\alpha$, $\alpha$), jede Bewertungsstufe und jeder Aufwand rutscht mit der gewählten Wahrscheinlichkeit um eine Stufe. Die Mengen (Quartal, Sprint 1) entstehen allein aus der Rangfolge, ohne Abhängigkeiten.
- **Prognose:** Punktprognose (Rest ÷ mittlere Velocity, aufgerundet), 85-%-Band mit der reinen Velocity (Zuwachs ignoriert) und 85-%-Band mit der Nettoleistung (Velocity und Zuwachs desselben Sprints zusammen gezogen); dazu die Zusagemenge (15-%-Quantil der Nettoleistung über die Sprints des Quartals) und eine Rückprüfung auf der eigenen Historie (rollender Ursprung).

## Befunde (gemessen, keine Behauptungen)

Alle Zahlen dieses Abschnitts stammen aus `blp_messreihe.json`, erzeugt von `tools/messreihe.py` (`python tools/readme_tables.py` druckt die Tabellen). Grundlage der Plan-Zellen: 100 feste Backlogs (`SWEEP_SEEDS`), 80 Items (150 in der letzten Zelle), sechs Sprints à 30 Story Points, Gewichte 1, 1, 1; **Lücke** = Prozent, die der Quartalswert des Verfahrens unter dem des exakten Plans liegt (Basis: der exakte Plan).
Die Zellen der Spalten „Mittel“ sind der Mittelwert über die 100 Backlogs, „SE“ ist der Standardfehler des Mittels; Median, 90-%-Quantil und Anteile sind als solche benannt. Die Zellenbezeichnung „dep“ ist der Reglerwert (Poisson-Mittel der Vorgänger je Item); die Spalte „Vorgänger je Item“ nennt den gemessenen Wert. numpy-Version der Messreihe: 2.5.3; die Zufallsströme können sich zwischen Versionen ändern, die Tests prüfen deshalb Bänder und Stichproben.

**Lücke der Reihenfolge nach Score und der erbenden Priorität zum exakten Plan**

| Zelle | Vorgänger je Item | Items mit Vorgänger | Lücke nach Score (Mittel ± SE) | Median | 90 % der Backlogs unter | Backlogs mit Lücke über 5 % | Lücke erbende Priorität (Mittel ± SE) | Sprint 1 allein (Mittel) |
|---|---|---|---|---|---|---|---|---|
| dep=0 | 0,00 | 0 % | 0,3 ± 0,0 % | 0,3 % | 0,7 % | 0 % | 0,3 ± 0,0 % | 0,09 % |
| dep=0,1 | 0,10 | 9 % | 1,5 ± 0,2 % | 1,1 % | 3,0 % | 5 % | 0,7 ± 0,1 % | 0,12 % |
| dep=0,25 | 0,24 | 22 % | 3,2 ± 0,2 % | 3,0 % | 6,2 % | 22 % | 1,3 ± 0,1 % | 0,11 % |
| dep=0,5 (Standard) | 0,47 | 39 % | 7,3 ± 0,4 % | 6,4 % | 13,5 % | 65 % | 2,4 ± 0,2 % | 0,13 % |
| dep=1 | 0,91 | 63 % | 12,2 ± 0,5 % | 11,5 % | 19,2 % | 92 % | 4,1 ± 0,3 % | 0,42 % |
| dep=1, Blocker-Faktor 0,2 | 0,91 | 63 % | 18,3 ± 0,6 % | 17,2 % | 26,1 % | 100 % | 11,9 ± 0,7 % | 0,49 % |
| dep=1, große Items 25 % | 0,91 | 63 % | 14,0 ± 0,6 % | 12,6 % | 23,0 % | 95 % | 12,9 ± 0,6 % | 0,82 % |
| dep=1, n=150 | 0,91 | 63 % | 13,8 ± 0,5 % | 13,6 % | 20,2 % | 99 % | 14,3 ± 0,6 % | 0,17 % |

**Erbende Priorität minus Score** (Differenz der Lücken in Prozentpunkten, Mittel ± SE über dieselben Backlogs; negativ = die erbende Priorität ist besser)

| Zelle | Erbende Priorität minus Score (Punkte, Mittel ± SE) |
|---|---|
| dep=0 | 0,00 ± 0,00 |
| dep=0,1 | -0,80 ± 0,18 |
| dep=0,25 | -1,89 ± 0,27 |
| dep=0,5 (Standard) | -4,92 ± 0,47 |
| dep=1 | -8,07 ± 0,56 |
| dep=1, Blocker-Faktor 0,2 | -6,33 ± 0,98 |
| dep=1, große Items 25 % | -1,12 ± 0,86 |
| dep=1, n=150 | 0,48 ± 0,79 |

| Frage | Befund (Voraussetzung im selben Satz) | Test |
|---|---|---|
| Wie gut ist die Reihenfolge nach Score ohne Abhängigkeiten? | Im Mittel 0,3 % unter dem exakten Quartalswert (Median 0,3 %, 90 % der 100 Backlogs unter 0,7 %, kein Backlog über 5 %), bei 80 Items und sechs Sprints à 30 Story Points. | `test_without_dependencies_the_rank_rule_is_nearly_optimal` |
| Wächst die Lücke mit den Abhängigkeiten? | Ja, in allen fünf Dichten monoton: 0,3, 1,5, 3,2, 7,3 und 12,2 % bei einem Poisson-Mittel von 0, 0,1, 0,25, 0,5 und 1 (gemessen 0, 0,10, 0,24, 0,47 und 0,91 Vorgänger je Item; Mittel über 100 Backlogs). Bei 0,5 haben etwa 65 % (Standardfehler etwa 5 Punkte), bei 1 etwa 92 % (Standardfehler etwa 3 Punkte) der Backlogs eine Lücke über 5 %. | `test_gap_grows_with_the_dependency_density`, `test_stichprobe_stimmt_mit_der_messreihe_ueberein` |
| Wie viel verliert ein einzelner Sprint? | Wenn nur Sprint 1 betrachtet wird (Items ohne Vorgänger, Rucksack), liegt die Auffüllung nach Score in jeder der acht Zellen im Mittel unter 1 % unter dem besten Sprint (größter Zellenmittelwert 0,82 %). Das sagt nichts über das, was Sprint 1 für die Folgesprints freischaltet. | `test_sprint_one_alone_is_nearly_optimal_in_every_cell` |
| Hilft die erbende Priorität? | Bei einem Poisson-Mittel von einem Vorgänger je Item senkt sie die Lücke um 8,07 ± 0,56 Punkte (12,2 → 4,1 %), bei Blocker-Faktor 0,2 um 6,33 ± 0,98 Punkte (18,3 → 11,9 %). Bei 25 % großen Items (−1,12 ± 0,86) und bei 150 Items (+0,48 ± 0,79) ist der Unterschied zur Reihenfolge nach Score nicht von null zu trennen (Betrag unter dem Doppelten des Standardfehlers); das Vorzeichen bei 150 Items ist nicht gesichert. | `test_inherited_priority_helps_except_with_big_items_and_big_backlogs` |
| Wie stabil ist die Quartalsmenge, wie stabil Sprint 1? | In allen sieben Störungszellen sind weniger Items von Sprint 1 „sicher“ (in mindestens 90 % der Störungen drin) als von der Quartalsmenge; Quartal 70 bis 97 %, Sprint 1 18 bis 89 % (Mittel über 100 Backlogs, 300 Störungen je Backlog). | `test_sprint_one_is_less_stable_than_the_quarter_in_every_cell` |
| Wie viele Items liegen nahe an der Schwelle, ohne Annahme über die Störungen? | Im Mittel 7,4 % der 80 Items liegen innerhalb von ±10 % des Schwellenscores der Quartalsmenge (Quartalsmenge im Mittel 62,8 Items, Sprint 1 im Mittel 16,1 Items). | `test_near_cut_share_is_reported_from_the_messreihe` |
| Trifft die Punktprognose? | Ohne Zuwachs in 67 bis 70 % der Fälle, mit 10 % Zuwachs je Sprint in 42 bis 48 % (Umfang 180 Story Points, Velocity im Mittel 30 bei 30 % Streuung, je 1.200 Versuche). | `test_point_forecast_hit_rates` |
| Hält das 85-%-Band sein Versprechen? | Bei einem Umfang von 180 Story Points (sechs Sprints Dauer) ohne Zuwachs 81, 86, 91 und 92 % bei 3, 6, 12 und 24 Sprints Historie. Mit Zuwachs und mit der reinen Velocity gerechnet nur 63 bis 71 %, mit der Nettoleistung gerechnet 80, 85, 88 und 91 %. Bei drei Sprints Historie liegt es in beiden Fällen unter 85 %. Bei doppeltem Umfang (360 Story Points) liegen die Quoten tiefer (Tabelle unten): ohne Zuwachs 74, 81, 85 und 88 %. | `test_band_hit_rates_and_the_growth_effect` |
| Gilt das auch bei stärkerem Zuwachs? | Bei 20 % Zuwachs je Sprint, 12 Sprints Historie und 300 Versuchen hält das Band ohne Zuwachs weniger als 70 % (Preset „Zuwachs unterschätzt“). | `test_preset_growth_underestimated_band_misses` |

**Stabilität** (Mittel über 100 Backlogs; „sicher“ = in mindestens 90 % der Störungen in der Menge; Wackelkandidaten = in mehr als 10 % und weniger als 90 %)

| Abweichung je Bewertung | Gewichts-α | Quartal: sicher (Mittel) | Sprint 1: sicher (Mittel) | Wackelkandidaten Quartal | Wackelkandidaten Sprint 1 |
|---|---|---|---|---|---|
| 0 % | 50 | 97 % | 89 % | 3,7 | 3,7 |
| 0 % | 20 | 96 % | 84 % | 4,6 | 5,2 |
| 0 % | 5 | 93 % | 72 % | 7,9 | 8,8 |
| 0 % | 2 | 90 % | 61 % | 11,0 | 12,4 |
| 20 % | 20 | 81 % | 36 % | 21,0 | 21,1 |
| 40 % | 20 | 71 % | 23 % | 30,1 | 29,8 |
| 40 % | 2 | 70 % | 18 % | 31,6 | 31,2 |

**Trefferquoten der Prognosen** (Anteil der Versuche, in denen die wahre Fertigstellung nicht später liegt als die Prognose bzw. das 85-%-Quantil; Umfang 180 Story Points, 1.200 Versuche je Zeile, Standardfehler höchstens 1,4 Punkte)

| Zuwachs je Sprint | Sprints Historie | Punktprognose | 85-%-Band, Zuwachs ignoriert | 85-%-Band mit Zuwachs |
|---|---|---|---|---|
| 0 % | 3 | 67 % | 81 % | 81 % |
| 0 % | 6 | 68 % | 86 % | 86 % |
| 0 % | 12 | 70 % | 91 % | 90 % |
| 0 % | 24 | 67 % | 92 % | 92 % |
| 10 % | 3 | 48 % | 63 % | 80 % |
| 10 % | 6 | 43 % | 67 % | 85 % |
| 10 % | 12 | 42 % | 68 % | 88 % |
| 10 % | 24 | 43 % | 71 % | 91 % |

**Trefferquoten bei doppeltem Umfang** (360 Story Points, sonst wie oben: Velocity im Mittel 30 bei 30 % Streuung, Quartalsdauer entsprechend länger, 1.200 Versuche je Zeile)

| Zuwachs je Sprint | Sprints Historie | Punktprognose | 85-%-Band, Zuwachs ignoriert | 85-%-Band mit Zuwachs |
|---|---|---|---|---|
| 0 % | 3 | 62 % | 74 % | 74 % |
| 0 % | 6 | 62 % | 81 % | 80 % |
| 0 % | 12 | 63 % | 85 % | 84 % |
| 0 % | 24 | 64 % | 88 % | 87 % |
| 10 % | 3 | 42 % | 54 % | 74 % |
| 10 % | 6 | 34 % | 54 % | 78 % |
| 10 % | 12 | 31 % | 55 % | 83 % |
| 10 % | 24 | 28 % | 56 % | 88 % |

Die Presets „Ohne Abhängigkeiten“, „Viele Abhängigkeiten“, „Blocker mit wenig Eigenwert“, „Große Items“, „Zuwachs unterschätzt“ und „Kurze Historie“ stützen sich auf diese Zellen (`test_preset_help_texts_match_the_messreihe`).
Von den 800 Plan-Läufen der Messreihe wurde die Optimalität in 14 innerhalb der Zeitgrenze nicht bewiesen; dort lag die obere Schranke im Höchstfall 0,33 % über dem gefundenen Plan, die genannten Lücken sind in diesen Fällen entsprechend eher zu klein (`test_unproven_runs_are_few_and_close`). Die Zahl hängt von der Rechnerlast ab (8 s Zeitgrenze): ein unabhängiger Nachlauf unter anderer Last fand 19 statt 14 nicht bewiesene Läufe bei sonst gleichen Mittelwerten und Medianen der Lücken.

## Ehrliche Grenzen

**Annahmen**

- Das Backlog ist erfunden: Story Points aus 1, 2, 3, 5, 8 (und 13, 21 bei den „großen“ Items), drei Bewertungsteile je Item auf der WSJF-Skala 1, 2, 3, 5, 8, 13, 20, Abhängigkeiten zufällig (jeder Vorgänger wird mit 70 % Wahrscheinlichkeit unter den früheren Items desselben Epics gezogen, falls es welche gibt, sonst unter allen früheren Items; ein Epic umfasst 5 bis 10 Items).
- Ein Vorgänger muss in einem früheren Sprint stehen als sein Nachfolger; ein Item, dessen Vorgängerkette länger ist als das Quartal, kommt nie in den Plan.
- Der Wert eines Items ist sein Eigenwertfaktor mal die gewichtete Summe der drei Bewertungsteile; Ziel des Plans ist die Summe der Werte aller im Quartal gewählten Items. Mehr als ein Ziel (etwa Wert und Risiko) gibt es nicht.
- Die Velocity der Historie ist lognormal mit dem gewählten Variationskoeffizienten, von Sprint zu Sprint unabhängig, mit der Planungskapazität als Mittel; der Zuwachs je Sprint ist ein eigener Zufall. Diesen wahren Prozess kennt die Demo, ein echtes Team nicht.

**Grenzen**

- Keine Teamfähigkeiten, keine Items, die über mehrere Sprints laufen, keine Teilbarkeit von Items, keine Schwankung der Kapazität innerhalb des Plans; die Kapazität je Sprint ist fest.
- Die Störungen der Rangstabilität (Gewichte, Stufen der Bewertung und des Aufwands) sind angenommen. Belegt ist nur, wie die Stabilität von ihnen abhängt, nicht, wie groß die Bewertungsfehler in einem echten Backlog sind.
- Die Velocity hat keine Autokorrelation und keinen Trend; die gemessenen Trefferquoten der Bänder gelten nur für diesen Prozess (in der Vormessung außerhalb der Demo senkte eine Autokorrelation von 0,4 sie um etwa 3 bis 9 Punkte, in einer Nachbildung mit dem Prozess der Demo teils um mehr; ein Trend wurde nicht gemessen).
- Die Zufallsströme von numpy können sich zwischen Versionen ändern; die vorgerechneten Zahlen gelten für den in der Messreihe genannten Stand, die Tests prüfen Bänder.

**Bekannte Probleme und Unsicherheiten**

- Nur an erfundenen Daten geprüft, an keinem echten Jira-Backlog. Wie viele Abhängigkeiten ein echtes Backlog hat, beeinflusst stark, wie groß die Lücke der Reihenfolge nach Score ist (bei sonst gleichen Reglern; auch die Größe des Backlogs im Verhältnis zur Quartalskapazität ändert sie deutlich).
- Bei vielen großen Items kann die Zeitgrenze des exakten Lösers die Optimalität nicht beweisen; die App nennt das und zeigt die obere Schranke, die Lücken sind dann eher zu klein.
- Die Diagramme wurden nicht mit echten Mausklicks bedient, nur gelesen und per Regler geändert.

## Verifikation

- **Kern:** jede Regel als eigene Funktion gegen die Handrechnung der Mini-Instanz (`tests/conftest.py`: exakt 18, nach Score 8, erbende Priorität 18); unabhängiger Zulässigkeitsprüfer, der auch in der App läuft; Randfälle (n = 1, n = 2, Items größer als die Kapazität, Kapazitätsgrenze inklusive, alle Werte gleich).
- **Orakel** (`tests/test_oracle_backlog_planung.py`): der exakte Plan gegen die Vollaufzählung aller Zuordnungen (40 kleine Instanzen) und gegen ein anders formuliertes CP-SAT-Modell (8 Instanzen mit 30 Items); Sprint 1 gegen die Aufzählung aller Teilmengen; Fertigstellungssprint, Quantile, Zusagemenge, Rückprüfung und Trefferquote gegen Python-Schleifen mit denselben Zufallszahlen; Rangstabilität über Eigenschaften.
- **Verdikte:** reine Funktionen, Schwellen und jede Zahl im Text an handgesetzten Werten (`tests/test_verdicts.py`).
- **Presets, Layout, Oberfläche:** vollständig, Werte innerhalb der Reglergrenzen, aktives Preset hervorgehoben, jede Regleränderung hebt die Markierung auf; AppTest-Rauchtest (jeder Button, jeder Regler am Minimum und Maximum), Permalink mit Begrenzen, Nachmessung der Trefferquoten per Klick (`tests/test_app_behaviour.py`).
- **Zahl → Test:** `tests/test_claims.py` rechnet Stichproben der Messreihe neu und prüft die Tabellen und Befundsätze der README gegen `blp_messreihe.json`; Zahlen der Vormessung und Zwischenmessungen (Früh-Bonus, 55 s gegen 1,9 s) stehen nicht im Test.
- **Hash-Randomisierung:** dasselbe Szenario in zwei Prozessen mit anderem `PYTHONHASHSEED` gibt dasselbe Ergebnis.

Die Suite hat 245 Tests.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `.github/workflows/tests.yml` | CI: Push, Pull Request, wöchentlicher Canary |
| `.gitignore` | venv, Caches, Streamlit-Secrets |
| `.streamlit/config.toml` | Streamlit-Einstellungen (keine Nutzungsstatistik) |
| `app.py` | Streamlit-App (Gerüst nach DEMO-PLAYBOOK §2) |
| `blp_algorithm.py` | Kern: Score, Rangfolge, Füllung, exakter Plan (HiGHS), Prüfer, Rangstabilität |
| `blp_constants.py` | Regler-Grenzen, feste Annahmen, Farben, Presets |
| `blp_evaluation.py` | Analyse, Begründungen je Item, Paarvergleich, Prognose, Verdikte |
| `blp_forecast.py` | Fertigstellung, Bootstrap, Zusagemenge, Trefferquote, Rückprüfung |
| `blp_layout.py` | Fester Kopf (Stylesheet) |
| `blp_messreihe.json` | Vorgerechnete Messreihe (von `tools/messreihe.py`) |
| `blp_presets.py` | Permalink (Begrenzen), Presets (Schnellstart in der Seitenleiste, aktives Preset hervorgehoben), Zufalls-Seed-Button |
| `blp_scenario.py` | Einstellungen, Backlog-Erzeugung, wahrer Prozess der Velocity |
| `blp_texts.py` | Text „Annahmen, Grenzen und bekannte Probleme“ (App und README gleich) |
| `blp_visualization.py` | Plotly-Abbildungen (Achsen gesperrt) |
| `requirements-dev.txt` | Laufzeit plus pytest und OR-Tools (nur für die Gegenprobe) |
| `requirements.txt` | Laufzeit-Bibliotheken (ungepinnt) |
| `tools/messreihe.py`, `tools/readme_tables.py` | Messreihe rechnen, README-Tabellen drucken |
| `tests/` | Kern, Orakel, Verdikte, Szenario, Auswertung, Randfälle, Presets, Layout, App, Messreihe-Aussagen, Determinismus, Footer, Laufzeit-Importe |

## Bewusst nicht umgesetzt

- **Werkzeug für echte Jira-Daten** (Datei einlesen, Spalten erkennen): eigenes Repo, nicht Teil dieser Demo.
- **Quantil-Kapazität im Plan** (mit dem 15-%-Quantil der Velocity statt dem Mittel planen) und die Frage, wie viele zugesagte Items dann fertig werden: nicht gemessen.
- **Mehrere Ziele** (Wert und Risiko), Teamfähigkeiten, Items über mehrere Sprints, Teilbarkeit.
- **Autokorrelation und Trend der Velocity.**
- **PDF-Export:** der Plan lässt sich als CSV laden.

## Lokal ausführen

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
streamlit run app.py
```

Die CI läuft mit Python 3.12; lokal wurde mit 3.14 getestet. Die in der Streamlit Cloud eingestellte Python-Version ist hier nicht festgelegt. <!-- lint-ok: dezimalpunkt -->  

## Tests ausführen

```bash
pip install -r requirements-dev.txt
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly, NumPy, pandas und SciPy (HiGHS).

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
