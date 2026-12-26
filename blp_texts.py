"""Texte, die in der App und in der README gleich lauten (ein Test vergleicht sie)."""

ASSUMPTIONS_MARKDOWN = """\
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
"""
