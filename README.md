# Kontexterkennung von Schildkombinationen

**Haupt- und Zusatzzeichen mit Multi-Task-Lernen aus synthetischen und echten Daten, geprüft an Straßenfotos aus NRW.**

Projekt im Modul *Deep Learning Applications in Computer Vision* (DLACV), FH Aachen, Fachbereich 5, Wintersemester 2026/27.

Ein Verkehrszeichen gilt oft nur zusammen mit seinem Zusatzzeichen: „Überholverbot“ plus „LKW, Bus, PKW mit Anhänger“ gilt nur für diese Fahrzeuge, „Gehweg“ plus „Radfahrer frei“ erlaubt auch das Radfahren. Bekannte Benchmarks wie GTSRB enthalten nur das Hauptschild. Dieses Projekt erkennt die ganze Kombination und leitet daraus ab, für welche Zielgruppe (LKW, PKW, Bus, Fahrrad, Fußgänger …) die Regel gilt.

**Forschungsfrage:** Ab wie vielen echten Bildern je Zusatzzeichen erkennt ein mit synthetischen Daten trainiertes Multi-Task-Modell Zusatzzeichen auf echten Fotos so gut, dass sich die betroffene Zielgruppe ableiten lässt?

**Ziel:** Aus einem Foto Hauptschild und Zusatzzeichen erkennen und daraus ableiten, für wen die Regel gilt, mit möglichst wenigen echten Bildern. Startpunkt der Lernkurve sind null echte Bilder, also das, was Synset allein leistet.

---

## Stand (21.12.2026)

Ausführlich im Projektbericht [`docs/bericht.md`](docs/bericht.md).

| Baustein | Stand |
|---|---|
| GTSRB-Baseline (ResNet-18, 43 Klassen) | fertig: 99,36 % auf dem GTSRB-Testset, 17 ms je Schild auf der Laptop-CPU ([Details](docs/gtsrb_baseline.md)) |
| Echte Fotos (Mapillary) | 3.921 Ausschnitte Training, 717 Validierung, 651 Test (Aachen/Eifel/Köln, alle von Hand geprüft); seltene Zusatzzeichen gezielt nachgeladen |
| Modell A (`endmodell_synth`) | Zielgruppe richtig 93,4 %, Zusatzzeichen Makro-F1 0,70 auf dem echten Test, mit synthetischen Zusatzbildern trainiert ([Ergebnisse](#ergebnisse)) |
| Synthetische Zusatzbilder | 18.600 Bilder für 26 Zusatzzeichen aus amtlichen Vorlagen; als Ergänzung leicht besser und stabiler, als Ersatz für echte Fotos deutlich schlechter (3 Varianten × 3 Seeds) |
| E1 (Synset gegen GTSRB) | fertig: Synset-Modell verliert auf GTSRB 6,5 Pp., GTSRB-Modell auf Synset 13 Pp. |
| E4 Lernkurve | fertig (3 Seeds): ab etwa 100 echten Bildern je Zusatzzeichen ist die Kurve flach, Zielgruppe richtig rund 94 % |
| Demonstrator | Web-App (FastAPI + eigene Oberfläche): zuerst die Antwort „für wen gilt die Regel“, dann Erkennung und Grad-CAM, Vergleich mit dem Testlabel, [Abschnitt 8](#8-demonstrator) |
| YOLO-Detektor (Prototyp) | YOLOv8n findet 97,7 % der 650 geprüften Testmasten im ganzen Foto; mit Modell A dahinter Zielgruppe 87,3 % (Hand-Rahmen 93,4 %) |
| Texterkennung (Prototyp) | EasyOCR liest Zusatzschilder mit Schrift und zerlegt den Text in Ausnahmen, Bedingungen und Hinweise; Zusatzzeichen exakt 85,8 → 87,2 % (mit Ausschlussregel Länge/Entfernung), Schrift-Schilder 21 statt 12 von 38 |
| Weitere Läufe | Oversampling seltener Klassen und gestapelter Zusatzschilder allein (`multitask_selten5`): schlechter (Zielgruppe 91,4 %); vorheriges Modell A `multitask_selten`: Zielgruppe 94,5 %, Makro-F1 0,64 |
| Präsentationen | Zwischenpräsentation 15.12.2026 (`praesentationen/02_…`), Abschlusspräsentation 19.01.2027 mit 13 Folien (`praesentationen/03_…`, Ablauf in `praesentationen/abschluss_ablauf.md`) |

---

## Daten

| Quelle | Inhalt | Rolle | Lizenz |
|---|---|---|---|
| [Synset Signset Germany](https://huggingface.co/datasets/FraunhoferIOSB/Synset-Signset-Germany) (Cycles) | 84.400 gerenderte Bilder, 211 Hauptschild-Klassen (209 verschiedene Namen), 20 % mit Schild darunter | Hauptschild und „Zusatzschild vorhanden?“ | CC BY 4.0 |
| Mapillary, gezielte Suche in 66 deutschen Städten | bis 150 Fotos je Zusatzzeichen mit Zielgruppe | welches Zusatzzeichen | CC BY-SA 4.0 |
| Mapillary, 21 Regionen in NRW | 654 Fotos | **Test:** Aachen, Eifel, Köln; übrige Regionen Training/Validierung | CC BY-SA 4.0 |
| GTSRB | 51.800 echte Ausschnitte, 43 Klassen | Baseline, Vergleich synthetisch gegen echt beim Hauptschild | – |
| Synthetische Zusatzbilder (eigener Generator) | 18.600 Bilder: Synset-Hauptschild + amtliche Vorlage des Zusatzzeichens auf echtem Hintergrund | welches Zusatzzeichen, ergänzend | Vorlagen gemeinfrei (Wikimedia Commons), Hauptschilder CC BY 4.0 |

**Warum echte Fotos fürs Zusatzzeichen?** Die Synset-Ausschnitte sind auf das Hauptschild zugeschnitten. In einer Stichprobe von 170 Bildern mit Zusatzschild war dieses jedes Mal am unteren Bildrand abgeschnitten; sichtbar ist im Median ein Streifen von 0,30 Hauptschildhöhen. Per Augenschein war das Zusatzzeichen nur in 9 von 42 Bildern erkennbar, bei Zusatzzeichen mit Zielgruppe in 1 von 16. Synset lehrt also, *ob* ein Zusatzschild da ist, kaum aber *welches*.

**Split nach Ort:** Ausschnitte aus Aachen, Eifel und Köln sind der feste Testsatz und kommen nie ins Training (auch nicht über die Deutschland-Suche). Das Modell wird an Bonn, Düsseldorf, Münster, Berlin, München und Hamburg ausgewählt, nie am Test. Dasselbe Schild steht oft auf mehreren Fotos, ein zufälliger Split würde den Test schönen.

**Zuordnung Mapillary → Synset:** [`configs/mapillary_to_synset.csv`](configs/) ordnet 85 Mapillary-Hauptschilder und 31 Zusatzzeichen den Synset-Klassen zu, mit Sicherheitsstufe und Begründung je Zeile (lokal, wegen `*.csv` in `.gitignore`).

Fotos, Ausschnitte und vorbereitete Synset-Daten liegen nicht im Repo (Größe, Lizenz CC BY-SA); die Skripte unten erzeugen sie neu.

---

## Modell A: ein Netz, drei Köpfe

```
Bild 128×128 ──► ResNet-18 (ImageNet) ──┬─► Hauptschild      209 Klassen, Softmax        ◄ Synset (+ echte, wenn zuordenbar)
                                        ├─► Zusatz vorhanden? 1 Logit, Sigmoid            ◄ Synset + echte
                                        └─► Zusatzzeichen     27 Klassen, Multi-Label     ◄ echte Ausschnitte
                                                                      │
                                                                      ▼
                                                  Regel + Zielgruppe (Tabelle nach StVO)
```

Maskierter Verlust: Jeder Kopf lernt nur aus Bildern, die sein Label haben.

$$L = \lambda_1 L_\text{haupt} + \lambda_2\, m_\text{da} L_\text{da} + \lambda_3\, m_\text{zusatz} L_\text{zusatz}, \quad m \in \{0, 1\}$$

- Eingabe 128×128 statt 48×48 wie bei GTSRB, damit Text und Sinnbild des Zusatzschilds lesbar bleiben.
- Zusatz-Kopf als Multi-Label (gestapelte Zusatzschilder), Focal Loss gegen seltene Klassen.
- Je Batch ca. 30 % echte Ausschnitte, damit sie neben 84.400 Synset-Bildern nicht untergehen.
- Augmentierung ohne Spiegeln (Pfeile und Richtungen würden falsch).
- Klassenliste des Zusatz-Kopfs: [`src/data/zusatz_klassen.py`](src/data/zusatz_klassen.py), 27 Klassen (26 Zusatzzeichen und „andere“).
- Echte Ausschnitte mit Pfeilen, seltenen Zusatzzeichen oder mehreren Zusatzschildern werden öfter gezogen (`--pfeil-faktor`, `--selten-faktor`, `--mehrfach-faktor`).

---

## Ablauf

### 0. Umgebung

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests          # 39 Tests
```

Alle Befehle mit dem Python aus `venv` ausführen; dem System-Python fehlen OpenCV und TensorBoard.

Für Mapillary einen Client-Token anlegen (https://www.mapillary.com/dashboard/developers) und in `mapillary_token.txt` speichern (steht in `.gitignore`).

### 1. Echte Fotos sammeln

```powershell
python scripts/daten/scrape_mapillary.py --quelle mapillary                      # 21 Regionen in NRW (Test + Training)
python scripts/daten/scrape_mapillary.py --quelle zielgruppen                    # 15 Zielgruppen-Zusatzzeichen in 66 Städten
python scripts/daten/scrape_mapillary.py --quelle zielgruppen --testregionen     # dieselben Zeichen nur in Aachen, Eifel, Köln
```

### 2. Schildkombinationen ausschneiden

```powershell
python scripts/daten/crop_signs.py mapillary
```

Nutzt die Schild-Umrisse von Mapillary: Hauptschild plus die Zusatzzeichen direkt darunter, 10 % Rand. Zusatzzeichen ohne erkanntes Hauptschild werden per Farbsuche gerettet (`crops/mapillary_gerettet/`).

### 3. Labels von Hand prüfen

```powershell
python scripts/daten/review_crops.py --split test        # zuerst der Testsatz
python scripts/daten/review_crops.py                     # dann die Trainingsausschnitte
python scripts/daten/review_crops.py --statistik         # Zählung je Klasse und Split
python scripts/daten/review_crops.py --split train --klassen "Bei Nässe"   # nur Ausschnitte mit diesem Vorschlag
python scripts/daten/hauptschild_nachlabeln.py          # Hauptschild für Mapillary "unbekannt" nachtragen (138 Test, 420 Training)
```

Fenster mit Ausschnitt, Umgebung und Vorschlag; Enter bestätigt, Tasten korrigieren. Ergebnisse in `crops/geprueft.csv`.

### 4. Synset vorbereiten

```powershell
python scripts/daten/prepare_synset.py --split validation
python scripts/daten/prepare_synset.py --split train      # liest 7,4 GB, besser auf Colab
```

Liest die Parquet-Datei Zeilengruppe für Zeilengruppe (auch direkt von Hugging Face) und speichert die Bilder als 128×128-Array in `data/synset/`.

### 5. Modell A trainieren

```powershell
python scripts/training/train_multitask.py --smoke           # Probelauf auf der CPU (ca. 20 s)
```

Das eigentliche Training läuft auf Google Colab: [`notebooks/train_multitask_colab.ipynb`](notebooks/train_multitask_colab.ipynb). Vorher `python scripts/daten/pack_colab_data.py` ausführen und `data/colab_daten.zip` nach `MyDrive/dlacv_gtsrb/` hochladen. Ergebnis: `results/multitask/ergebnis.json` (Kennzahlen je Kopf, F1 je Zusatzzeichen, gestapelte Zusatzschilder).

### 6. Experiment E1

```powershell
python scripts/auswertung/experiment_e1.py --smoke             # Probelauf auf der CPU
python scripts/auswertung/experiment_e1.py                     # auf Colab (früherer Notebook-Stand)
```

Trainiert die GTSRB-Architektur (ResNet-18, 48×48) auf den 43 Synset-Klassen, die den GTSRB-Klassen entsprechen (Label 0–42, Namen geprüft), und vergleicht mit dem GTSRB-Modell in einer 2×2-Tabelle (trainiert auf Synset/GTSRB × getestet auf Synset/GTSRB). Ergebnis: `results/e1/ergebnis.json`.

---

### 7. Experiment E4 (Lernkurve)

```bash
python scripts/auswertung/experiment_e4.py --smoke                                          # Probelauf
python scripts/auswertung/experiment_e4.py --config configs/colab_multitask.yaml --ziel results/e4   # auf Colab: Abschnitt 9
```

Trainiert A je Stufe neu mit höchstens 0 / 25 / 50 / 100 / 150 / allen echten Trainingsausschnitten je Zusatzzeichen („keins“ zählt als Klasse; 508 / 865 / 1.497 / 1.730 / 3.921 Ausschnitte), 8 Epochen je Stufe, mit Pfeil-Oversampling. Ergebnis: `results/e4/lernkurve.json` und `lernkurve.png`. Mit `--seed N --stufen 25 50 150 --ziel …_seedN` werden Stufen mit anderem Seed wiederholt (Colab-Abschnitte 9 und 9b).

### 8. Demonstrator

```powershell
.\venv\Scripts\python scripts/demo/webapp.py                   # öffnet http://127.0.0.1:8000
.\venv\Scripts\python scripts/demo/webapp.py --modell models/multitask_selten/modell.pth --port 8000   # vorheriges Modell
.\venv\Scripts\python scripts/auswertung/webapp_pruefung.py   # prüft alle Beispielausschnitte gegen die Testlabels -> results/webapp_pruefung/bericht.html
```

Web-App mit FastAPI-Backend (`src/demo/webapp.py`) und eigener Oberfläche (`src/demo/web/`), läuft lokal auf der CPU und ohne Internet.

- **Bedienen:** Foto laden oder hineinziehen, den Schildmast mit der Maus umrahmen, „Erkennen“. Der Browser schneidet den Rahmen aus und schickt nur den Ausschnitt an `POST /api/erkennen`; das Modell sieht nie das ganze Foto. Eine Statuszeile unter dem Foto sagt, was als Nächstes zu tun ist; „Rahmen löschen“ entfernt die Auswahl.
- **Ergebnis:** oben die Antwort „Für wen gilt die Regel?“ nach der StVO-Tabelle (gilt für, ausgenommen, nicht betroffen, Bedingungen, Hinweise), darunter Hauptschild, Zusatzzeichen ab 50 % und eine Grad-CAM-Karte, in den Details die drei wahrscheinlichsten Hauptschilder und knappe Kandidaten. Bei unsicheren Ergebnissen erscheint ein Hinweis.
- **Beispiele:** je eins pro Zusatzzeichen aus dem echten Testsatz (Aachen, Eifel, Köln) als ganzes Straßenfoto mit markiertem Mast. Ein Klick wählt den geprüften Mast vor, erkennt ihn und zeigt, ob das Ergebnis mit dem Testlabel übereinstimmt.
- **„Schilder finden“ (optional):** Liegen YOLO-Gewichte unter `models/yolo_mast.pt` (oder `--detektor PFAD`) und ist `ultralytics` installiert, findet ein Detektor (YOLOv8n, eine Klasse „schildmast“, Colab-Abschnitt 15) die Masten im ganzen Foto (`POST /api/finden`); ein Klick auf einen gelben Rahmen erkennt ihn. Er findet 97,7 % der 650 geprüften Testmasten; mit Modell A dahinter sind 79,4 % der Zusatzzeichen exakt und 87,3 % der Zielgruppen richtig (Hand-Rahmen: 85,5 % und 93,4 %; Bericht 5.8).
- **Texterkennung (optional):** Ist `easyocr` installiert und Modell A bei der Art eines Zusatzschilds unsicher, liest `src/demo/ocr.py` den Ausschnitt und zerlegt den ganzen Text in Ausnahmen („Lieferverkehr frei“), Bedingungen („Mo–Fr 7–19 h“, „mit Parkschein“) und Hinweise („Halt in 80 m“). So gewonnene Zeichen tragen den Vermerk „gelesen“ statt einer Prozentzahl. Ohne Rahmen (ganzes Foto) läuft keine Texterkennung. Zusammen mit einer Ausschlussregel („Länge einer Strecke“ und „Entfernung“ kommen nie gemeinsam vor) Zusatzzeichen exakt auf dem Test 85,8 → 87,2 %; abschalten mit `--ohne-ocr`.

Ohne YOLO-Gewichte, `ultralytics` oder `easyocr` läuft die Web-App ohne die jeweilige Funktion. Logik in `src/demo/vorhersage.py` und `src/demo/ocr.py`, Tests in `tests/test_demo.py`, `tests/test_webapp.py` und mit dem echten Modell `tests/test_webapp_echt.py`. Die ältere Gradio-Fassung `scripts/demo/app.py` läuft weiterhin.

---

## Evaluation

Umfang am 20.11.2026 gekürzt: Kern sind E1 und E4, E4 beantwortet die Forschungsfrage.

| | Vergleich | Metrik | Status |
|---|---|---|---|
| E1 | Synset gegen GTSRB beim Hauptschild (Klassen 0–42) | Accuracy, Makro-F1 | Kern |
| E2 | A auf der Synset-Validierung | Accuracy je Kopf | Kern (fällt beim Training mit ab) |
| E4 | Lernkurve: 0 / 25 / 50 / 100 / 150 echte Bilder je Zusatzzeichen | Zusatz exakt, Zielgruppe korrekt (Test) | Kern |
| E7 | Laufzeit von A als ONNX auf der Laptop-CPU | ms je Schild | ein Messwert |
| E5, E6 | Bedingungen; Kombinations-Prior, Focal Loss gegen Kreuzentropie | – | gestrichen |

## Ergebnisse

Rohdaten: [`multitask_ergebnisse/`](multitask_ergebnisse/) (JSON, Logs, Verlaufskurven; Gewichte nicht im Repo).

**Modell A** (`endmodell_synth`: nachgeladene seltene Klassen, Oversampling von Pfeilen, seltenen Klassen und mehreren Zusatzschildern, dazu 20 % synthetische Zusatzbilder je Epoche), echter Test (Aachen, Eifel, Köln), bestes Modell aus Epoche 14 von 15. In Klammern das vorherige Modell `multitask_selten`:

| Kennzahl | Wert |
|---|---|
| Hauptschild richtig (n = 619) | 98,4 % (98,2 %) |
| Zusatzschild vorhanden richtig (n = 650) | 99,4 % (99,7 %) |
| alle Zusatzzeichen exakt (n = 650) | 85,8 % (86,2 %) |
| Zielgruppe richtig (n = 560) | 93,4 % (94,5 %) |
| Zusatzzeichen Micro-/Makro-F1 | 0,91 / 0,70 (0,91 / 0,64) |

Häufige Zusatzzeichen (LKW/Bus/Anhänger, PKW, Rad frei, Schwerbehinderte) erreichen F1 ≥ 0,97. Gezieltes Nachladen seltener Zusatzzeichen hob den Makro-F1 von 0,54 auf 0,64, synthetische Bilder zusammen mit Oversampling auf 0,70 („Abschleppen“ von 0 auf 0,60). Mehrere Zusatzschilder untereinander bleiben die größte Schwäche: 1 von 19 exakt, 16 von 38 Einzelzeichen erkannt.

**Synthetische Zusatzbilder**, gemessen auf 507 Ausschnitten aus acht zurückgehaltenen Regionen, 3 Seeds (Bericht, Abschnitt 5.7):

| | nur echt | echt + synthetisch | nur synthetisch | nur synthetisch, Generator v2 |
|---|---|---|---|---|
| Zusatzzeichen exakt | 84,0 % | 84,4 % | 70,8 % | 72,7 % |
| Makro-F1 | 0,57 | 0,61 | 0,34 | 0,40 |
| Zielgruppe richtig | 77,5 % | 81,4 % | 47,3 % | 51,2 % |

Als Ersatz reichen gezeichnete Zusatzzeichen nicht (Pfeile, Zahlen, Text fast nie erkannt), als Ergänzung helfen sie leicht. Der verbesserte Generator v2 (wechselnde Zahlen, kräftigere Farben, Schärfe wie echte Fotos) verringert den Abstand nur wenig. Zusätzlich gestapelte synthetische Zusatzschilder (v3) ändern bei Schildern mit zwei Zusatzzeichen nichts Messbares: 27,0 statt 25,4 % ganz richtig, innerhalb der Streuung (n = 21). Eigene Schwellen je Klasse haben geschadet, eine Begrenzung der Ausschnitte ohne Zusatzzeichen nichts gebracht (Bericht, Abschnitt 5.6).

**E1**, ResNet-18 (48×48) auf den 43 gemeinsamen Klassen, Accuracy (Makro-F1):

| trainiert auf ↓ / getestet auf → | Synset-Validierung (n = 4.300) | GTSRB-Test (n = 12.630) |
|---|---|---|
| Synset | 98,9 % (0,99) | 92,4 % (0,89) |
| GTSRB | 86,4 % (0,87) | 99,4 % (0,99) |

Synthetisches Training überträgt sich besser auf echte Bilder (−6,5 Pp.) als echtes auf synthetische (−13,0 Pp.). Größter Abfall Synset → GTSRB: Fußgänger (−46 Pp.), Ende Überholverbot 3,5 t (−29 Pp.); GTSRB → Synset vor allem Gefahrzeichen: Fußgänger (−33 Pp.), Radfahrer kreuzen (−32 Pp.), Doppelkurve (−28 Pp.).

**E4 Lernkurve** (Forschungsfrage), A je Stufe neu trainiert (8 Epochen, Pfeil-Oversampling), echter Test (n = 651), Mittelwert ± Standardabweichung über 3 Seeds:

| höchstens echte Bilder je Zusatzzeichen | Ausschnitte | Zusatz exakt | Zielgruppe richtig | Makro-F1 |
|---|---|---|---|---|
| 0 (nur Synset) | 0 | 0,0 % | 0,0 % | 0,08 |
| 25 | 508 | 80,3 ± 1,1 % | 87,4 ± 1,3 % | 0,62 |
| 50 | 865 | 84,7 ± 0,9 % | 91,8 ± 0,7 % | 0,70 |
| 100 | 1.497 | 87,8 ± 1,7 % | 94,6 ± 0,4 % | 0,66 |
| 150 | 1.730 | 86,7 ± 0,5 % | 94,2 ± 0,4 % | 0,67 |
| alle | 3.921 | 83,6 % | 92,3 % | 0,55 |

Stufen 0 und „alle“ je ein Lauf.

![Lernkurve E4](docs/bilder/lernkurve.png)

**Antwort auf die Forschungsfrage:** Synset allein erkennt kein Zusatzzeichen auf echten Fotos, weil das Zusatzschild dort abgeschnitten ist. Schon 25 echte Bilder je Zusatzzeichen heben „Zielgruppe richtig“ auf 87 %, 50 auf rund 92 %, ab etwa 100 ist die Kurve mit rund 94 % flach. Die Seed-Streuung liegt bei höchstens 1,3 Punkten. Die Stufe „alle“ liegt bei 8 Epochen unter 150, weil über die Hälfte der echten Ausschnitte kein Zusatzzeichen hat; mit 15 Epochen verschwindet der Unterschied.

---

## Projektstruktur

```
├── scripts/                   alle Skripte, immer vom Projektordner aus starten (python scripts/…)
│   ├── daten/
│   │   ├── scrape_mapillary.py   Fotos von Mapillary laden (NRW-Regionen, Zielgruppen in Deutschland)
│   │   ├── crop_signs.py         Schildkombinationen aus Gesamtfotos ausschneiden
│   │   ├── review_crops.py       Prüfwerkzeug für die Ausschnitte
│   │   ├── hauptschild_nachlabeln.py  Hauptschild für Ausschnitte ohne Mapillary-Hauptschild
│   │   ├── hauptschild_auto.py   dasselbe automatisch mit Modell A (Schwelle geeicht)
│   │   ├── prepare_synset.py     Synset Signset Germany vorbereiten
│   │   ├── synset_auswahl.py     Synset-Hauptschilder für die synthetischen Zusatzbilder auswählen
│   │   ├── synthetische_zusatzbilder.py  synthetische Zusatzbilder aus amtlichen Vorlagen
│   │   ├── mapillary_erkennungen_nachladen.py  Mapillary-Schilderkennungen je Foto (für den Detektor)
│   │   ├── yolo_daten.py         YOLO-Datensatz „schildmast“ aus Ausschnitten und Mapillary-Erkennungen
│   │   └── pack_colab_data.py    echte, synthetische und YOLO-Daten für Colab verpacken
│   ├── training/
│   │   ├── train_multitask.py    Modell A trainieren und auswerten
│   │   └── train_gtsrb.py        GTSRB-Baseline: Training
│   ├── auswertung/
│   │   ├── experiment_e1.py      E1: Synset gegen GTSRB beim Hauptschild
│   │   ├── experiment_e4.py      E4: Lernkurve über die Zahl echter Bilder
│   │   ├── detektor_ende_zu_ende.py  YOLO-Detektor + Modell A auf den ganzen Testfotos
│   │   ├── ocr_auswertung.py     Texterkennung auf den Testausschnitten (mit/ohne OCR)
│   │   ├── evaluate_gtsrb.py     GTSRB-Baseline: Auswertung
│   │   ├── export_onnx_gtsrb.py  GTSRB-Baseline: ONNX-Export
│   │   ├── demo_video.py         Live-Demo der GTSRB-Baseline (Video/Webcam)
│   │   ├── zwischenpraesentation_bauen.py  erzeugt praesentationen/02_zwischenpraesentation.pptx
│   │   ├── abschlusspraesentation_bauen.py erzeugt praesentationen/03_abschlusspraesentation.pptx
│   │   ├── berichtsbilder.py     Abbildungen für docs/bericht.md
│   │   └── folienbau.py          Bausteine für die Folien (Vorlage, Diagramme, Animationen)
│   └── demo/
│       ├── webapp.py             Demonstrator als Web-App (startet src/demo/webapp.py)
│       └── app.py                ältere Gradio-Fassung des Demonstrators
├── multitask_ergebnisse/      Ergebnisse von Colab (JSON, Logs, Plots; ohne Gewichte)
├── configs/
│   ├── multitask.yaml         Konfiguration Modell A
│   ├── synset_klassen.json    Synset-Klassennamen (von prepare_synset.py)
│   └── gtsrb.yaml             Konfiguration GTSRB-Baseline
├── src/
│   ├── data/
│   │   ├── multitask_data.py  Datensätze Synset und echte Ausschnitte
│   │   ├── crop_records.py    Split und Labels der echten Ausschnitte
│   │   ├── zusatz_klassen.py  Klassenliste des Zusatz-Kopfs
│   │   └── …                  GTSRB-Datenlader, CLAHE, Augmentierung
│   ├── models/
│   │   ├── multitask.py       MultiTaskResNet und maskierter Verlust
│   │   └── resnet_gtsrb.py    GTSRB-Baseline
│   ├── training/              Trainer und Metriken der Baseline; zusatz_metriken.py für Zusatzzeichen und Zielgruppe
│   ├── demo/
│   │   ├── vorhersage.py      Vorhersage, Regel und Grad-CAM für den Demonstrator
│   │   ├── ocr.py             Texterkennung für Zusatzschilder mit Schrift und Deutung des Texts
│   │   ├── webapp.py          FastAPI-Backend der Web-App
│   │   └── web/               Oberfläche (HTML, CSS, JS; offline)
│   └── utils/
│       ├── rahmen.py          Rahmen-Hilfen (IoU, Zuordnung) für die Detektor-Auswertung
│       └── zielgruppen.py     Zielgruppen-Tabelle nach StVO, Regel als Text
├── tests/                     Unit-Tests (Metriken, Zielgruppen, Demonstrator, Web-App)
├── notebooks/
│   ├── train_multitask_colab.ipynb
│   └── train_gtsrb_colab.ipynb
├── praesentationen/           Präsentationen (.pptx)
└── docs/                      Projektbericht (bericht.md) und Dokumentation der GTSRB-Baseline
```

Nur lokal (in `.gitignore`): `real_world_mapillary/`, `crops/`, `data/`, `models/`, `results/`, `kurs/`, `mapillary_token.txt`.

---

## Quellen

1. A. Sielemann, L. Loercher, M.-L. Schumacher, S. Wolf, M. Roschani, J. Ziehn und J. Beyerer, „Synset Signset Germany: A synthetic dataset for German traffic sign recognition,“ in *Proc. IEEE ITSC*, 2024, S. 3383–3390, doi: 10.1109/ITSC58415.2024.10920175.
2. J. Stallkamp, M. Schlipsing, J. Salmen und C. Igel, „Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition,“ *Neural Networks*, Bd. 32, S. 323–332, 2012, doi: 10.1016/j.neunet.2012.02.016.
3. K. He, X. Zhang, S. Ren und J. Sun, „Deep residual learning for image recognition,“ in *Proc. IEEE CVPR*, 2016, S. 770–778, doi: 10.1109/CVPR.2016.90.
4. T.-Y. Lin, P. Goyal, R. Girshick, K. He und P. Dollár, „Focal loss for dense object detection,“ in *Proc. IEEE ICCV*, 2017, S. 2999–3007, doi: 10.1109/ICCV.2017.324.
5. R. R. Selvaraju et al., „Grad-CAM: Visual explanations from deep networks via gradient-based localization,“ in *Proc. IEEE ICCV*, 2017, S. 618–626, doi: 10.1109/ICCV.2017.74.
6. Mapillary, Straßenfotos verschiedener Nutzer (Urheber je Bild in `real_world_mapillary/labels.csv`), Lizenz CC BY-SA 4.0, https://www.mapillary.com. Zugriff: 18.11.2026.
7. Wikimedia Commons, amtliche Vorlagen der Zusatzzeichen nach VzKat als SVG (66 Dateien, gemeinfrei; Liste in `configs/zusatz_vorlagen.json`). [Online]. Verfügbar: https://commons.wikimedia.org. Zugriff: 15.12.2026.
