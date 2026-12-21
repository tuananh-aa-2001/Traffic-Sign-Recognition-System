# Abschlusspräsentation: Ablauf, Zeitplan und Live-Demo

Gehört zu `praesentationen/03_abschlusspraesentation.pptx` (gebaut mit `scripts/auswertung/abschlusspraesentation_bauen.py`). Die Sprechernotizen stehen in der Präsentation selbst.

## Zeitplan (20 Minuten)

Geschätzt aus den Sprechernotizen bei 120 Wörtern pro Minute, plus Zeit für Klicks und die Demo.

| Folien | Inhalt | Minuten | bis |
|---|---|---|---|
| 1–2 | Titel; Stand 15.12. (Antwort auf die Forschungsfrage, Modell A) | 2,0 | 2:00 |
| 3 | Labels von Hand geprüft, seltene Klassen nachgeladen (Prüfwerkzeug) | 1,5 | 3:30 |
| 4–6 | Endergebnis mit Beispielen, Makro-F1 je Klasse, was geholfen hat | 4,0 | 7:30 |
| 7 | Synthetische Zusatzbilder | 1,5 | 9:00 |
| 8 | YOLO-Detektor für ganze Fotos | 1,5 | 10:30 |
| 9 | Texterkennung (OCR) für Zusatzschilder mit Schrift | 1,0 | 11:30 |
| 10 | **Live-Demo** | 6,0 | 17:30 |
| 11 | Fazit und Grenzen | 1,5 | 19:00 |
| 12–13 | Quellen, Dank | 0,5 | 19:30 |

Seit der Zwischenpräsentation gekürzt: Problem, Forschungsfrage, Verwandte Arbeiten, Daten, Training, E1 und die E4-Lernkurve wurden am 15.12. gezeigt oder stehen im Bericht; Folie 2 fasst sie zusammen. Folien haben eine Aussage als Titel, ein Bild oder Diagramm und kaum Text; das Gesagte steht in den Sprechernotizen.

Puffer: 0,5 Minuten. Wird es bei der Generalprobe zu lang, zuerst die Demo auf Fotos 1, 6 und Szene 7 beschränken.

## Live-Demo (Folie 10, etwa 6 Minuten)

Vorher starten, nicht erst während des Vortrags:

```powershell
.\venv\Scripts\python scripts/demo/webapp.py      # öffnet http://127.0.0.1:8000
```

Fotos in `praesentationen/demo_fotos/` (ganze Straßenfotos aus dem echten Testsatz, Mapillary, CC BY-SA 4.0; nicht im Repo). Jeweils „Foto wählen“, den Schildmast mit der Maus umrahmen, „Erkennen“.

| Nr. | Foto | Was zu sehen ist | Was ich sage |
|---|---|---|---|
| 1 | `1_ueberholverbot_lkw.jpg` | Überholverbot + LKW, Bus, Anhänger → gilt nur für LKW über 3,5 t, Bus, PKW mit Anhänger | Ein ganzes Foto, ich wähle nur den Mast. Die Regel kommt aus der StVO-Tabelle, nicht aus dem Netz. |
| 2 | `2_bei_naesse.jpg` | Schleudergefahr + Bei Nässe (95 %) → Bedingung „nur bei Nässe“ | Diese Klasse hatte anfangs kein einziges echtes Bild; erkannt wird sie erst seit dem gezielten Nachladen. |
| 3 | `3_parken_schwerbehinderte.jpg` | Parken + Schwerbehinderte → gilt nur für Schwerbehinderte mit Parkausweis | Grad-CAM einblenden: Die Karte zeigt, welche Bildbereiche die stärkste Zusatzzeichen-Vorhersage tragen. |
| 4 | `4_abschleppen_fehler.jpg` | Eingeschränktes Halteverbot + Abschleppen: der vordere Mast wird jetzt erkannt (69 %), der zweite Mast mit demselben Zusatzzeichen nicht | Früher hielt das Netz Abschleppen für „PKW frei“; die synthetischen Zusatzbilder haben das behoben, aber noch nicht zuverlässig. |
| 6 | `6_szene_kreuzung_bus.jpg` | Gefahrenstelle + Bus, erkannt als „Straßenbahn“ (74 %) → falsche Regel | Ehrlicher Fehlerfall: Bus- und Straßenbahn-Piktogramm sehen sich ähnlich. Genau das steht unter Grenzen. |
| 9 | `9_vorfahrt_stop80m_unsicher.jpg` | Vorfahrt gewähren (87 %) + „STOP 80 m“: Modell A allein schwankt zwischen „Text“ und „Zeitangabe“; die Texterkennung liest „STOP 80m“ → Entfernung, Regel „Halt in 80m“, nicht mehr unsicher | Zeigt die zweite Stufe: Wo das Netz zu wenige Beispiele hatte, liest OCR die Schrift. Mastrahmen eng ziehen, nicht die automatische Suche nehmen (teilt den Mast in zwei Rahmen). Mit `--ohne-ocr` gestartet wäre es wieder der unsichere Grenzfall. |

Stand 21.12.2026 mit Modell A `endmodell_synth`; Fotos 1–3 unverändert richtig (91–95 %).

### Ganze Szenen mit automatischer Suche (nur wenn `models/yolo_mast.pt` vorhanden)

Volle Straßenszenen aus dem Testsatz mit Fußgängern, Radfahrern und Autos (ebenfalls in `demo_fotos/`, nicht im Repo). Statt zu rahmen: „Schilder automatisch finden“, dann auf einen gefundenen Rahmen klicken.

| Nr. | Foto | Erwartung mit Hand-Rahmen |
|---|---|---|
| 5 | `5_szene_fussgaenger_bus.jpg` | Fußgänger, Radfahrer, Ampel; Gefahrenstelle + Bus wird als Straßenbahn gelesen (wie Foto 6) |
| 7 | `7_szene_stadt_lkw.jpg` | Geradeaus + LKW → gilt nur für LKW über 3,5 t (89 %) |
| 8 | `8_szene_altstadt_rad.jpg` | Fußgängerzone + Rad frei → Fahrrad ausgenommen (83 %) |

Geprüft am 21.12.2026 mit `models/yolo_mast.pt`: Der Detektor findet in allen vier Szenen die Hauptmasten (Szene 5: 4 Rahmen, 6: 3, 7: 12, 8: 2). **Für die Demo Szene 7 nehmen:** 12 Schilder gefunden, Geradeaus + LKW (93 %), Vorfahrtstraße, Tempo 30 und Parken richtig. Bei Szene 8 schneidet der Rahmen die unteren Zusatzschilder ab (erkannt wird nur Fußgängerzone + Rad frei). Kleine Fehlrahmen (z. B. „Stop“ 27 %) sind als „unsicher“ markiert. Falls der Knopf versagt: mit der Maus rahmen.

Falls etwas nicht klappt: In der Beispielleiste der App liegen 16 echte Testbeispiele als ganze Fotos, ein Klick wählt den Mast vor und erkennt sofort. Fällt die App ganz aus, Folie 10 zeigt dasselbe Beispiel wie Foto 1 als Bild.

## Checkliste Vortragsrechner

- [ ] Repo auf dem Stand von master, `venv` installiert (`pip install -r requirements.txt`)
- [ ] `models/multitask/modell.pth` vorhanden (nicht im Repo, aus `multitask_ergebnisse/<Modell A>/modell.pth` kopieren)
- [ ] `praesentationen/demo_fotos/` vorhanden
- [ ] Web-App einmal gestartet und alle vier Fotos durchprobiert (die erste Erkennung dauert etwas länger)
- [ ] App läuft ohne Internet; WLAN testweise aus
- [ ] Browser-Zoom so, dass Foto und Ergebnis nebeneinander passen (bei Beamer mit 1280 Pixel Breite etwa 90 %)
- [ ] Präsentation im Referentenmodus, Animationen per Klick
- [ ] Generalprobe mit Stoppuhr: Ziel 17–18 Minuten
