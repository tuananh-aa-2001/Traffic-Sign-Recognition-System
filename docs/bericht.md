# Kontexterkennung von Schildkombinationen

**Haupt- und Zusatzzeichen mit Multi-Task-Lernen aus synthetischen und echten Daten**

Projektbericht im Modul *Deep Learning Applications in Computer Vision* (DLACV), FH Aachen, Fachbereich 5, Wintersemester 2026/27
Tuan Nguyen · Stand: 21.12.2026

---

## Kurzfassung

Ein Verkehrszeichen gilt in Deutschland oft nur zusammen mit dem Zusatzzeichen darunter. Ein Überholverbot mit dem Zusatzzeichen „LKW, Bus, PKW mit Anhänger“ gilt nicht für normale PKW. Verbreitete Datensätze wie GTSRB enthalten aber nur das Hauptschild. Dieses Projekt erkennt Hauptschild und Zusatzzeichen gemeinsam mit einem Multi-Task-Netz (ResNet-18 mit drei Köpfen) und leitet über eine Tabelle nach StVO ab, für welche Verkehrsteilnehmer die Regel gilt. Das Hauptschild lernt das Netz aus dem synthetischen Datensatz Synset Signset Germany, die Zusatzzeichen aus echten, von Mapillary ausgeschnittenen und teilweise von Hand geprüften Fotos sowie aus 18.600 selbst erzeugten Bildern mit Zusatzzeichen.

Auf 650 echten Testfotos aus Aachen, der Eifel und Köln, die nie im Training vorkommen, erkennt das Modell das Hauptschild zu 98,4 %. Bei 85,8 % der Bilder stimmen alle Zusatzzeichen exakt. Bei 93,4 % der Schilder, deren Zusatzzeichen die Zielgruppe ändert, stimmt die abgeleitete Zielgruppe. Eine Lernkurve über die Zahl echter Trainingsbilder beantwortet die Forschungsfrage: Ohne echte Bilder erkennt das Netz kein einziges Zusatzzeichen. Bis 50 Bilder je Zusatzzeichen kommt der größte Teil des Gewinns dazu, ab etwa 100 Bildern bleibt die Zielgruppen-Genauigkeit bei rund 94 %. Synthetische Zusatzbilder allein reichen nicht, ergänzen die echten Fotos aber: Sie heben den Makro-F1 über alle Zusatzzeichen von 0,61 auf 0,70. Ein lokal laufender Demonstrator als Web-App zeigt Erkennung, Regel und Grad-CAM für beliebige Fotos. Als Prototyp findet dort ein YOLO-Detektor 97,7 % der Schildmasten im ganzen Foto, und eine Texterkennung liest Zusatzschilder mit Schrift, für die es zu wenige echte Trainingsbilder gibt.

---

## 1 Einleitung

### 1.1 Problem

Ein Hauptschild allein beschreibt die Regel oft nicht vollständig. Drei Beispiele:

| Hauptschild | Zusatzzeichen | Regel |
|---|---|---|
| Gehweg | Radfahrer frei | auch Radfahrende dürfen fahren |
| Überholverbot | LKW, Bus, PKW mit Anhänger | gilt nur für diese Fahrzeuge |
| Tempo 70 | Motorrad | gilt nur für Krafträder |

Ein System, das nur das Hauptschild erkennt, liest diese Regeln falsch. Für Fahrerassistenz, Kartendienste oder die Prüfung von Beschilderung muss die ganze Kombination erkannt werden.

### 1.2 Forschungsfrage und Ziel

> **Ab wie vielen echten Bildern je Zusatzzeichen erkennt ein mit synthetischen Daten trainiertes Multi-Task-Modell Zusatzzeichen auf echten Fotos so gut, dass sich die betroffene Zielgruppe ableiten lässt?**

Ziel ist ein Modell, das aus einem Ausschnitt eines Schildmasts Hauptschild und Zusatzzeichen erkennt und daraus ableitet, für wen die Regel gilt, und zwar mit möglichst wenigen echten Bildern. Startpunkt der Lernkurve sind null echte Bilder, also das, was der synthetische Datensatz allein leistet.

### 1.3 Beiträge

- Eine Datenpipeline, die aus Mapillary-Fotos Kombinationen aus Haupt- und Zusatzschild ausschneidet, sie nach Ort in Training, Validierung und Test trennt und fehlende Labels nachträgt.
- Ein Multi-Task-Modell mit maskiertem Verlust, das synthetische Bilder (Hauptschild) und echte Bilder (Zusatzzeichen) in einem Netz verbindet.
- Eine Ableitung der Zielgruppe aus den erkannten Zeichen über eine Tabelle nach StVO, mit eigenen Metriken dafür.
- Ein Generator für synthetische Zusatzbilder aus amtlichen Vorlagen, mit dem sich prüfen lässt, ob gezeichnete Zusatzzeichen echte Fotos ersetzen oder ergänzen.
- Zwei Experimente: E1 prüft, ob synthetische Bilder für das Hauptschild reichen, E4 beantwortet die Forschungsfrage als Lernkurve mit drei Seeds.
- Ein Demonstrator als Web-App, der lokal und ohne Internet läuft, mit zwei Prototypen: einem YOLO-Detektor für Schildmasten im ganzen Foto und einer Texterkennung, die Zusatzschilder mit Schrift in Ausnahmen, Bedingungen und Hinweise zerlegt.

---

## 2 Verwandte Arbeiten

| Arbeit | Was sie bietet | Was für dieses Ziel fehlt | Nutzung hier |
|---|---|---|---|
| GTSRB [1] | rund 51.800 echte Ausschnitte, 43 Hauptschild-Klassen | Zusatzzeichen | Baseline und Vergleich in E1 |
| Mapillary Traffic Sign Dataset [3] | weltweite Straßenfotos, Zusatzschilder als eigene Klassen („complementary“) | Bezug zum Hauptschild darüber, keine Regel | Klassennamen für die gezielte Suche nach echten Fotos über die Mapillary-API [2] |
| Synset Signset Germany [4] | 84.400 gerenderte deutsche Schilder, 211 Klassen | Label für das Zusatzzeichen; das Zusatzschild ist meist abgeschnitten | Training des Hauptschilds |
| Multi-Task-Lernen [5] | mehrere Aufgaben teilen eine Repräsentation | – | drei Köpfe auf einem Backbone |

GTSRB [1] ist der Standard-Benchmark für die Klassifikation einzelner Verkehrszeichen und enthält nur Hauptschilder. Der Mapillary Traffic Sign Dataset [3] führt Zusatzschilder als eigene Klassen, behandelt sie aber als unabhängige Objekte; ob ein Zusatzschild zum Hauptschild darüber gehört und was die Kombination bedeutet, ist nicht Teil der Aufgabe. Synset Signset Germany [4] liefert synthetische Bilder deutscher Schilder in großer Menge. Die Metadaten nennen zwar auch das Schild darunter, im Bildausschnitt ist das Zusatzschild aber abgeschnitten (Abschnitt 3.1). Multi-Task-Lernen [5] erlaubt, mehrere Aufgaben mit unterschiedlich gelabelten Daten in einem Netz zu lernen. Als Backbone dient ResNet-18 [6], gegen seltene Klassen Focal Loss [7], zur Erklärung der Vorhersagen Grad-CAM [8].

Die Lücke, die dieses Projekt schließt: Kein verfügbarer Datensatz und kein mir bekanntes Modell verbindet Hauptschild und Zusatzzeichen zu einer Regel für eine Zielgruppe.

---

## 3 Daten

### 3.1 Quellen

| Quelle | Inhalt | Rolle | Lizenz |
|---|---|---|---|
| Synset Signset Germany [4] | 84.400 synthetische Trainingsbilder, 211 Hauptschild-Klassen (209 verschiedene Namen) | Hauptschild, „Zusatzschild vorhanden?“ | CC BY 4.0 |
| Mapillary [2], 21 Regionen in NRW | Straßenfotos mit Schilderkennungen | Test (Aachen, Eifel, Köln), sonst Training und Validierung | CC BY-SA 4.0 |
| Mapillary [2], gezielte Suche in 66 deutschen Städten | Fotos mit bestimmten Zusatzzeichen | welches Zusatzzeichen | CC BY-SA 4.0 |
| GTSRB [1] | 51.800 echte Ausschnitte, 43 Klassen | Baseline, E1 | – |
| Synthetische Zusatzbilder (eigener Generator) | 18.600 Bilder: 26 Zusatzzeichen à 600, 3.000 ohne Zusatzzeichen | welches Zusatzzeichen, ergänzend | Vorlagen [9] gemeinfrei, Hauptschilder aus [4] CC BY 4.0 |

**Warum echte Fotos für das Zusatzzeichen?** Die Synset-Ausschnitte sind auf das Hauptschild zugeschnitten. In einer Stichprobe von 170 Synset-Bildern mit Zusatzschild war dieses jedes Mal am unteren Bildrand abgeschnitten; sichtbar war im Median ein Streifen von 0,30 Hauptschildhöhen. Das Zusatzzeichen war nur in 9 von 42 geprüften Bildern erkennbar, bei Zusatzzeichen, die eine Zielgruppe nennen, in 1 von 16. Synset lehrt also, *ob* ein Zusatzschild da ist, kaum aber *welches*.

### 3.2 Ausschnitte aus echten Fotos

Mapillary liefert zu jedem Foto erkannte Schilder mit Bounding Box und Klasse. `scripts/daten/crop_signs.py` sucht zu jedem Hauptschild die Zusatzschilder direkt darunter und schneidet die Kombination mit etwas Rand aus. Zusatzschilder ohne erkanntes Hauptschild darüber werden über eine Farbsuche oberhalb „gerettet“ (Hauptschild dann „unbekannt“). Hauptschilder ohne Zusatzschild werden als Klasse „keins“ gespeichert, damit das Netz auch lernt, wann kein Zusatzzeichen da ist.

Eine Zuordnungstabelle (`configs/mapillary_to_synset.csv`) übersetzt 85 Mapillary-Hauptschilder in Synset-Klassen und 31 Mapillary-Zusatzzeichen in die 26 Klassen des Zusatz-Kopfs (`src/data/zusatz_klassen.py`).

### 3.3 Labels prüfen und ergänzen

Die Mapillary-Labels sind automatisch erzeugt und nicht immer richtig. Deshalb:

- **Test von Hand geprüft:** Alle 651 Testausschnitte wurden mit `scripts/daten/review_crops.py` einzeln angesehen; 637 Vorschläge waren richtig, 14 wurden korrigiert.
- **Hauptschilder nachgelabelt:** Bei 592 Ausschnitten kannte Mapillary das Hauptschild nicht, meist weil es keine Mapillary-Klasse dafür gibt. Ohne Label würde der Hauptschild-Kopf diese Bilder ignorieren, und der Test hätte nur 490 statt 620 Bilder mit Hauptschild-Label. Diese Labels sind KI-gestützt entstanden, nicht von Hand: 558 bestimmte der KI-Assistent Claude anhand von Kontaktbögen (420 im Training, 138 im Test); eingetragen wurden sie mit `scripts/daten/hauptschild_nachlabeln.py`. Die letzten 34, alle im Training, schlug Modell A mit `scripts/daten/hauptschild_auto.py` vor; der Assistent prüfte sie am Bild. Im Test wurde Modell A bewusst nicht eingesetzt, sonst würde es an seinen eigenen Vorhersagen gemessen. Die Schwelle des Werkzeugs wurde an den 138 vom Assistenten gelabelten Testausschnitten geeicht: Ab einer Wahrscheinlichkeit von 0,8 übernimmt es 91 % der Ausschnitte, und 96,8 % davon stimmen mit diesen Labels überein. Die Hauptschild-Labels im Test sind damit nicht von Hand geprüft; eine Stichprobe von Hand steht noch aus.
- **Training nur teilweise geprüft:** Im Training nutzt das Modell die Mapillary-Vorschläge auch ungeprüft; 163 der 3.921 Trainingsausschnitte sind von Hand geprüft.

### 3.4 Seltene Zusatzzeichen gezielt nachladen

Nach dem ersten Training hatten sechs Zusatzzeichen kaum oder gar keine echten Trainingsbilder und erreichten auf dem Test F1 = 0. Für sie wurden mit `scripts/daten/scrape_mapillary.py --quelle zielgruppen` gezielt Fotos aus deutschen Städten außerhalb der Testregionen geladen (höchstens 60 je Mapillary-Klasse). Daraus entstanden rund 600 neue Ausschnitte. Die 178 neuen Trainingsausschnitte dieser Klassen wurden von Hand geprüft (168 bestätigt, 3 korrigiert, 7 verworfen).

| Zusatzzeichen | echte Bilder vorher | nachher |
|---|---|---|
| Bei Nässe | 0 | 77 |
| Straßenbahn | 5 | 32 |
| Umweltzone frei | 7 | 31 |
| Abschleppen | 0 | 23 |
| Text (Anlieger frei u. a.) | 0 | 5 |
| Zeitangabe | 0 | 3 |

*Echte Bilder: Ausschnitte außerhalb des Tests (Training und Validierung).* Text und Zeitangabe sind auf Mapillary in Deutschland selten markiert und oft ohne erkanntes Hauptschild darüber; hier kamen nur drei bis fünf Ausschnitte zusammen.

### 3.5 Aufteilung nach Ort

| Teil | Regionen | Ausschnitte |
|---|---|---|
| Training | übriges Deutschland | 3.921 |
| Validierung | Bonn, Düsseldorf, Münster, Berlin, München, Hamburg | 717 |
| Test | Aachen, Eifel, Köln | 651 (alle geprüft) |

Getrennt wird nach Ort, nicht zufällig: Dasselbe Schild steht oft auf mehreren Fotos, ein zufälliger Split würde den Test schönen. Die Testregionen sind auch aus der gezielten Suche ausgeschlossen. Das Modell wird nur an der Validierung ausgewählt, nie am Test. Über die Hälfte der Trainingsausschnitte hat kein Zusatzzeichen („keins“).

---

### 3.6 Synthetische Zusatzbilder

Weil Synset das Zusatzschild abschneidet und für seltene Zusatzzeichen kaum echte Fotos existieren, erzeugt `scripts/daten/synthetische_zusatzbilder.py` eigene Bilder. Ein Hauptschild wird mit seiner Maske aus einem Synset-Bild ausgeschnitten, darunter kommt die amtliche Vorlage des Zusatzzeichens von Wikimedia Commons [9]. Hintergrund ist ein echtes Mapillary-Foto aus einer Trainingsregion. Danach folgen gemeinsame Perspektive, Helligkeitsangleichung, Unschärfe, Rauschen und JPEG-Kompression. Das Label ist durch die Konstruktion bekannt.

- 26 der 27 Klassen haben eine Vorlage, 66 Vorlagen insgesamt, bei Pfeilen mehrere Varianten mit ihrer realen Häufigkeit. „Abschleppen“ hat keine amtliche Vorlage.
- Das Hauptschild wird je zur Hälfte nach seiner echten Häufigkeit und gleichverteilt gezogen, damit es das Zusatzzeichen nicht verrät.
- 3.000 Bilder ohne Zusatzzeichen dienen als Gegenbeispiele, damit das Netz nicht „sieht künstlich aus = Zusatzzeichen“ lernt.
- Hintergründe aus Validierungs-, Test- und zurückgehaltenen Regionen sind ausgeschlossen.

## 4 Methode

### 4.1 Modell A: ein Netz, drei Köpfe

```
Ausschnitt 128×128 ─► ResNet-18 (ImageNet) ─┬─► Hauptschild        209 Klassen, Softmax      ◄ Synset (+ echte mit Label)
                                             ├─► Zusatz vorhanden?   1 Logit, Sigmoid           ◄ Synset + echte
                                             └─► Zusatzzeichen       26 Klassen, Multi-Label    ◄ echte Ausschnitte
                                                                          │
                                                                          ▼
                                                    Regel + Zielgruppe (Tabelle nach StVO)
```

Ein ResNet-18 [6], vortrainiert auf ImageNet, berechnet aus dem Ausschnitt einen gemeinsamen Merkmalsvektor. Daran hängen drei lineare Köpfe mit Dropout 0,3:

- **Hauptschild:** 209 Synset-Klassen, Softmax, Kreuzentropie mit Label Smoothing 0,1.
- **Zusatz vorhanden?:** ein Logit, binäre Kreuzentropie.
- **Zusatzzeichen:** 26 Klassen, Multi-Label mit Sigmoid (gestapelte Zusatzschilder), Focal Loss [7] mit γ = 2 gegen seltene Klassen. Ein Zusatzzeichen gilt als erkannt ab einer Wahrscheinlichkeit von 0,5.

Die Eingabe ist 128 × 128 Pixel groß statt 48 × 48 wie bei GTSRB, damit Text und Sinnbild des Zusatzschilds lesbar bleiben. Ausschnitte werden mit CLAHE kontrastverstärkt und auf ein Quadrat aufgefüllt (Letterbox), damit hohe Schildmasten nicht verzerrt werden.

### 4.2 Maskierter Verlust

Kein Datensatz liefert alle drei Labels. Synset kennt das Hauptschild, aber nicht das Zusatzzeichen; echte Ausschnitte kennen das Zusatzzeichen, aber nicht immer ein passendes Synset-Hauptschild. Jeder Kopf lernt deshalb nur aus Bildern, die sein Label haben:

$$L = \lambda_1\, m_\text{haupt} L_\text{haupt} + \lambda_2\, m_\text{da} L_\text{da} + \lambda_3\, m_\text{zusatz} L_\text{zusatz}, \qquad m \in \{0, 1\},\ \lambda_i = 1$$

### 4.3 Training

| Entscheidung | Begründung |
|---|---|
| je Batch rund 30 % echte Ausschnitte (gewichtetes Ziehen) | Synset hat rund zwanzigmal so viele Bilder; ohne Ausgleich gingen die echten unter |
| echte Ausschnitte mit Pfeil-Zusatzzeichen 5-mal so oft gezogen | Pfeile wurden im Test übersehen (Abschnitt 5.5) |
| Augmentierung: leichte Affintransformation, Farbe, Unschärfe; **kein Spiegeln** | Spiegeln würde Pfeile und Richtungen umkehren |
| AdamW, Lernrate 3·10⁻⁴, Weight Decay 10⁻⁴, Cosinus-Abklingen | Standardwahl für Feinabstimmung |
| 15 Epochen à 30.000 Bilder, Batch 64 | eine Epoche ist eine Stichprobe aus Synset und echten Bildern |
| Auswahl des besten Modells nach dem Mittel aus Hauptschild-Genauigkeit (Synset-Validierung) und exaktem Zusatz (echte Validierung) | beide Aufgaben zählen, der Test bleibt unberührt |

Trainiert wurde auf Google Colab mit einer T4-GPU (`notebooks/train_multitask_colab.ipynb`); ein Lauf dauert etwa 50 Minuten. Konfiguration: `configs/multitask.yaml`, Training: `scripts/training/train_multitask.py`.

### 4.4 Ableitung der Zielgruppe

Die Zielgruppe berechnet kein Netz, sondern eine Tabelle (`src/utils/zielgruppen.py`). Jedes Zusatzzeichen hat eine Wirkung nach StVO: *gilt nur für* (z. B. „LKW, Bus, Anhänger“), *ausgenommen* (z. B. „Rad frei“), *Bedingung* (z. B. „Bei Nässe“, „Zeitangabe“) oder *Hinweis*. Sinnbilder wirken unter Gefahrzeichen als Hinweis („Gefahr durch …“), sonst als Einschränkung. Aus Hauptschild und erkannten Zusatzzeichen entsteht so eine Regel mit den Feldern *gilt für*, *ausgenommen* und *nicht betroffen*. Der Vorteil gegenüber einem eigenen Netzkopf: Die Regel ist nachvollziehbar und braucht keine eigenen Trainingsdaten.

---

## 5 Experimente und Ergebnisse

### 5.1 Metriken

Alle Ergebnisse beziehen sich auf den echten Testsatz (Aachen, Eifel, Köln). Die Metriken des Zusatz-Kopfs sind in `src/training/zusatz_metriken.py` definiert und durch Unit-Tests abgesichert.

- **Hauptschild:** Accuracy über die 620 Testbilder mit Hauptschild-Label.
- **Zusatzschild vorhanden:** Accuracy über alle 651 Testbilder.
- **Zusatzzeichen exakt:** Anteil der Bilder, bei denen die Menge der erkannten Zusatzzeichen genau der echten entspricht (auch „keins“).
- **Zielgruppe richtig:** Anteil der Schilder, bei denen die aus der Erkennung abgeleitete Regel dieselben Felder *gilt für* und *ausgenommen* hat wie die Regel aus dem echten Label. Gezählt wird nur bei Schildern, deren Zusatzzeichen die Zielgruppe tatsächlich ändert (560 von 651), sonst wäre die Kennzahl durch die vielen Schilder ohne Zusatzzeichen geschönt.
- **Micro- und Makro-F1** über die Zusatzzeichen-Klassen; Makro-F1 gewichtet jede Klasse gleich und zeigt deshalb die seltenen.

### 5.2 Modell A

Bestes Modell aus Epoche 14 von 15 (Lauf `endmodell_synth`): nachgeladene seltene Klassen, Pfeile, seltene Klassen und mehrere Zusatzschilder je 5-mal so oft gezogen, dazu synthetische Zusatzbilder mit einem Anteil von 20 % je Epoche (Abschnitt 5.7). In Klammern das vorherige Modell `multitask_selten` ohne synthetische Bilder:

| Kennzahl | Wert |
|---|---|
| Hauptschild richtig (n = 619) | 98,4 % (98,2 %) |
| Zusatzschild vorhanden richtig (n = 650) | 99,4 % (99,7 %) |
| alle Zusatzzeichen exakt (n = 650) | 85,8 % (86,2 %) |
| Zielgruppe richtig (n = 560) | 93,4 % (94,5 %) |
| Zusatzzeichen Micro-F1 / Makro-F1 | 0,91 / 0,70 (0,91 / 0,64) |

Der Testsatz hat einen Ausschnitt weniger als beim vorherigen Modell, weil ein fehlerhafter Ausschnitt bei der Prüfung verworfen wurde. Außerdem wurden vier falsche Hauptschild-Labels (Überholverbot statt Beginn Umweltzone) korrigiert.

Das Hauptschild erkennt das Modell fast immer, obwohl es dafür überwiegend synthetische Bilder gesehen hat. Die Zusatzzeichen sind die schwierigere Aufgabe. Der Abstand zwischen Micro- und Makro-F1 zeigt, dass häufige Klassen gut und seltene schlecht erkannt werden (Abschnitt 5.5).

| erkannt | übersehen |
|---|---|
| ![Bahnübergang mit Pfeil rechts, richtig erkannt](../praesentationen/bilder/beispiel_richtig.png) | ![Radweg mit Doppelpfeil, Pfeil übersehen](../praesentationen/bilder/beispiel_falsch.png) |

*Zwei echte Testfotos (Mapillary [2], CC BY-SA 4.0). Rechts stimmt das Hauptschild, der Doppelpfeil wird übersehen. Das ist der typische Fehler: Zusatzzeichen werden eher übersehen als verwechselt.*

### 5.3 E1: Reichen synthetische Bilder für das Hauptschild?

E1 prüft die Annahme hinter dem Ansatz. Ein ResNet-18 (48 × 48) wird einmal nur auf Synset und einmal nur auf GTSRB trainiert und auf beiden Seiten getestet, jeweils auf den 43 gemeinsamen Klassen (`scripts/auswertung/experiment_e1.py`).

| trainiert auf ↓ / getestet auf → | Synset-Validierung (n = 4.300) | GTSRB-Test (n = 12.630) |
|---|---|---|
| Synset | 98,9 % (Makro-F1 0,99) | **92,4 %** (0,89) |
| GTSRB | 86,4 % (0,87) | 99,4 % (0,99) |

Ein Netz, das nur synthetische Bilder gesehen hat, erkennt 92,4 % der echten GTSRB-Testbilder, 7 Punkte weniger als ein Netz mit echten Bildern. In die andere Richtung ist der Verlust größer (−13 Punkte). Am stärksten fällt das Synset-Modell beim Fußgänger-Schild ab (−46 Punkte) und bei „Ende des Überholverbots für Fahrzeuge über 3,5 t“ (−29 Punkte). Für das Hauptschild reicht synthetisch also weitgehend; im Multi-Task-Modell kommen zusätzlich die echten Ausschnitte mit Hauptschild-Label dazu, daher die 98,2 %.

### 5.4 E4: Lernkurve, die Antwort auf die Forschungsfrage

Modell A wird je Stufe neu trainiert, mit höchstens 25, 50, 100, 150 oder allen echten Trainingsausschnitten je Zusatzzeichen („keins“ zählt dabei als Klasse), sonst gleichen Einstellungen inklusive Pfeil-Oversampling, aber nur 8 Epochen (`scripts/auswertung/experiment_e4.py`). Die Stufen 25, 50, 100 und 150 wurden mit drei Seeds wiederholt.

| höchstens echte Bilder je Zusatzzeichen | Ausschnitte | Zusatzzeichen exakt | Zielgruppe richtig | Makro-F1 |
|---|---|---|---|---|
| 0 (nur Synset)¹ | 0 | 0,0 % | 0,0 % | 0,08 |
| 25 | 508 | 80,3 ± 1,1 % | 87,4 ± 1,3 % | 0,62 |
| 50 | 865 | 84,7 ± 0,9 % | 91,8 ± 0,7 % | 0,70 |
| 100 | 1.497 | 87,8 ± 1,7 % | 94,6 ± 0,4 % | 0,66 |
| 150 | 1.730 | 86,7 ± 0,5 % | 94,2 ± 0,4 % | 0,67 |
| alle | 3.921 | 83,6 % | 92,3 % | 0,55 |

*Mittelwert ± Standardabweichung über drei Seeds; Stufe „alle“ ein Lauf. Seeds 1 und 2 der Stufe 100 liefen bereits mit der Klasse „Radverkehr beide Richtungen“ (45 zusätzliche Trainingsbilder, 6 umgelabelte Testbilder). ¹ Stufe 0 aus dem früheren Lauf ohne Pfeil-Oversampling (ohne echte Bilder gibt es nichts zu übersampeln).*

![Lernkurve E4](bilder/lernkurve.png)

**Antwort auf die Forschungsfrage:** Ohne echte Bilder erkennt das Netz kein einziges Zusatzzeichen, weil das Zusatzschild in Synset abgeschnitten ist. Schon 25 echte Bilder je Zusatzzeichen heben die Zielgruppen-Genauigkeit auf 87 %. Von 25 auf 50 Bilder kommen 4,4 Punkte dazu, von 50 auf 100 weitere 2,7 Punkte, danach nichts mehr (94,6 % bei 100, 94,2 % bei 150). Die Streuung der Zielgruppe zwischen den Seeds liegt bei höchstens 1,3 Punkten, die Sprünge bis 100 sind also größer als der Zufall. **Ab etwa 100 echten Bildern je Zusatzzeichen lässt sich die Zielgruppe in rund 94 % der Fälle richtig ableiten; mit 50 Bildern sind es bereits rund 92 %.**

Die Stufe „alle“ liegt etwas unter 150. Über die Hälfte aller echten Ausschnitte hat kein Zusatzzeichen, der Zusatz-Kopf sieht je Epoche also weniger Zusatzzeichen-Beispiele. Mit 15 statt 8 Epochen verschwindet der Effekt: Modell A mit allen Bildern und eine Gegenprobe mit höchstens 300 Ausschnitten ohne Zusatzzeichen liegen gleichauf (Abschnitt 5.6). Das Übergewicht bremst also das Lernen, begrenzt aber nicht das Ergebnis.

Eine frühere Lernkurve ohne Pfeil-Oversampling und ohne die nachgeladenen seltenen Klassen zeigte den Knick schon bei 50 Bildern (Zielgruppe 93,7 ± 0,5 % bei 50, 95,1 ± 0,7 % bei 150). Die Grundaussage bleibt gleich: Wenige Dutzend echte Bilder je Zusatzzeichen bringen den größten Teil des Gewinns.

### 5.5 Analyse je Klasse

![F1 je Zusatzzeichen](bilder/f1_je_klasse.png)

| Zusatzzeichen | echte Bilder | Testbilder | F1 |
|---|---|---|---|
| LKW, Bus, Anhänger | 317 | 174 | 1,00 |
| PKW | 138 | 75 | 0,97 |
| Rad frei | 191 | 158 | 0,98 |
| Schwerbehinderte | 128 | 49 | 0,97 |
| LKW | 151 | 52 | 0,89 |
| Pfeil rechts | 73 | 9 | 0,89 |
| Bus frei | 109 | 22 | 0,88 |
| Pfeil links | 38 | 7 | 0,73 |
| Länge einer Strecke | 103 | 23 | 0,81 |
| Bus | 132 | 41 | 0,67 |
| Pfeile beidseitig | 20 | 9 | 0,62 |
| Entfernung | 38 | 12 | 0,48 |
| Bei Nässe | 77 | 4 | 1,00 |
| Straßenbahn | 32 | 2 | 0,24 |
| Abschleppen | 23 | 7 | 0,60 |
| Umweltzone frei | 31 | 1 | 1,00 |
| Text (Anlieger frei u. a.) | 5 | 7 | 0,00 |
| Zeitangabe | 3 | 1 | 0,00 |

F1 des Endmodells `endmodell_synth`. Häufige Zusatzzeichen liegen nahe 1, seltene streuen stark. Das gezielte Nachladen (Abschnitt 3.4) hat Makro-F1 von 0,54 auf 0,64 gehoben, synthetische Bilder zusammen mit häufigerem Ziehen seltener Klassen auf 0,70. „Abschleppen“ (ohne synthetische Vorlage) steigt dabei von 0,00 auf 0,60. Das vorherige Modell las alle sieben Testbilder als „PKW frei“ (Wahrscheinlichkeit 0,6–0,8), weil das Piktogramm des Abschleppwagens ein Auto enthält und „PKW frei“ rund fünfmal so viele Trainingsbilder hat. Abschleppen liegt dabei mit 0,2–0,35 knapp darunter. „Umweltzone frei“ ist nach der Label-Korrektur richtig, „Entfernung“ und „Straßenbahn“ fallen. Mit einem bis neun Testbildern je seltener Klasse sind alle Werte dieser Klassen nur Tendenzen.

**Mehrere Zusatzzeichen untereinander:** Der Zusatz-Kopf ist Multi-Label und kann mehrere Zeichen gleichzeitig ausgeben. Praktisch gelingt das kaum: Von den 19 Testbildern mit zwei oder mehr Zusatzzeichen hat das vorherige Modell keines exakt richtig und 11 der 38 Einzelzeichen erkannt, das Endmodell eines exakt und 16 Einzelzeichen. Meist findet es nur das häufigere Zeichen, etwa „Länge einer Strecke“ ohne das Textschild darunter. Im Training haben nur 80 von 4.638 echten Ausschnitten (1,7 %) mehrere Zusatzzeichen, und das zweite Zeichen gehört oft zu einer seltenen Klasse. Seit dieser Analyse misst die Auswertung beides eigens (`mehrfach_exakt`, `mehrfach_einzel_erkannt`), und solche Ausschnitte können im Training häufiger gezogen werden (`--mehrfach-faktor`). Ein Lauf, der sie zusammen mit den seltenen Klassen fünfmal so oft zieht, erkennt 14 statt 11 der 38 Einzelzeichen, aber weiterhin kein Bild exakt, und verliert insgesamt 3,1 Punkte bei der Zielgruppe (Abschnitt 5.6). Häufigeres Ziehen derselben wenigen Bilder ersetzt keine zusätzlichen Beispiele.

**Pfeile:** Eine Verwechslungsmatrix der Pfeil-Klassen (`scripts/auswertung/verwechslung_pfeile.py`) zeigte, dass Pfeile kaum mit anderen Pfeilen verwechselt, sondern übersehen werden: Das Modell sagt „kein Pfeil“. Seit Pfeilbilder fünfmal so oft gezogen werden, erkennt es 16 statt 9 der 25 Pfeile im Test, ohne dass die Gesamtwerte sinken.

### 5.6 Was geholfen hat und was nicht

| Maßnahme | Ergebnis auf dem Test | Fazit |
|---|---|---|
| fehlende Hauptschilder nachlabeln | 620 statt 490 Testbilder mit Hauptschild-Label | geholfen |
| seltene Klassen gezielt nachladen | Makro-F1 0,54 → 0,64, Zielgruppe 93,6 → 94,5 % | geholfen |
| Pfeilbilder 5-mal so oft ziehen | 16 statt 9 von 25 Pfeilen erkannt, exakt unverändert | geholfen |
| zusätzlich seltene Klassen und mehrere Zusatzschilder 5-mal so oft ziehen | Zielgruppe 94,5 → 91,4 %, Makro-F1 0,64 → 0,61, mehrere Zusatzschilder weiter 0 von 19 exakt | geschadet |
| synthetische Zusatzbilder (Anteil 20 %) zum Oversampling dazu | gegenüber dem gleichen Lauf ohne synthetische Bilder: Zielgruppe 91,4 → 93,4 %, Makro-F1 0,61 → 0,70 | geholfen |
| eigene Entscheidungsschwelle je Klasse (auf der Validierung gesucht) | Zusatz exakt 86,5 → 71,9 %, Makro-F1 0,56 → 0,55 | geschadet |
| höchstens 300 Ausschnitte ohne Zusatzzeichen | exakt +0,9, Zielgruppe +0,6 Punkte, im Bereich der Seed-Streuung | nichts gebracht |

Die Schwellen je Klasse (`scripts/auswertung/schwellen_je_klasse.py`) passten sich auf der Validierung an wenige Beispiele seltener Klassen an und übertrugen sich nicht auf den Test. Mehr passende echte Daten halfen in diesem Projekt mehr als jede Feineinstellung.

### 5.7 Synthetische Zusatzbilder: ersetzen oder ergänzen?

Drei Varianten mit je drei Seeds (42, 1, 2) und 8 Epochen, sonst gleiche Einstellungen: **nur echt** (bisheriges Vorgehen), **echt + synthetisch** (synthetische Bilder machen 20 % jeder Epoche aus) und **nur synthetisch** (echte Ausschnitte nur ohne Zusatzzeichen). Um den Testsatz für das Endmodell unberührt zu lassen, wurden acht Regionen ganz aus dem Training genommen (Essen, Krefeld, Bonn, Magdeburg, Regensburg und das Sauerland, 507 echte Ausschnitte) und nur dort gemessen. Mittelwert ± Standardabweichung über die Seeds:

| | nur echt | echt + synthetisch | nur synthetisch | nur synthetisch, v2 |
|---|---|---|---|---|
| Zusatzzeichen exakt | 84,0 ± 1,7 % | 84,4 ± 0,2 % | 70,8 ± 0,9 % | 72,7 ± 0,2 % |
| Zusatzzeichen Makro-F1 | 0,57 ± 0,03 | 0,61 ± 0,01 | 0,34 ± 0,04 | 0,40 ± 0,03 |
| Zielgruppe richtig (n = 138) | 77,5 ± 3,3 % | 81,4 ± 2,1 % | 47,3 ± 5,6 % | 51,2 ± 1,1 % |
| Hauptschild richtig | 96,2 % | 96,9 % | 96,8 % | 97,4 % |

Synthetische Bilder **ersetzen** echte nicht: Ohne echte Bilder mit Zusatzzeichen erkennt das Netz einfache Piktogramme wie „LKW, Bus, Anhänger“ (F1 0,87), „Rad frei“ (0,88) und „Umweltzone frei“ (0,78), Pfeile, Zahlen und Text aber kaum („Pfeil rechts“ 0,05, „Länge einer Strecke“ 0,00). Als **Ergänzung** helfen sie leicht: Die Zielgruppe ist in allen drei Seeds besser, der Makro-F1 in zwei von drei, und die Ergebnisse streuen weniger. Beim exakten Treffer liegt der Unterschied im Bereich der Streuung. Deshalb wurde das Endmodell (Abschnitt 5.2) mit synthetischen Bildern trainiert; diese Entscheidung fiel vor dem Blick auf den Testsatz.

Danach wurde der Generator verbessert (v2): Entfernungs- und Längenschilder tragen wechselnde Zahlen in einer DIN-ähnlichen Schrift, die blassen Synset-Hauptschilder werden kräftiger gefärbt, und die Bilder sind fast so scharf wie echte Ausschnitte (Median der Laplace-Varianz 70 → 311, echt 418). „Nur synthetisch“ mit v2 (letzte Spalte) gewinnt 2 Punkte beim exakten Treffer und 4 bei der Zielgruppe, vor allem bei „Krafträder“ (F1 0,11 → 0,32), „Pfeile beidseitig“ (0,31 → 0,53) und „Schwerbehinderte“ (0,00 → 0,44). Zahlen bleiben schwach („Länge einer Strecke“ 0,12, „Entfernung“ 0,23), „Pfeil rechts“ unverändert bei 0,05, „PKW frei“ fällt von 0,49 auf 0,28. Der Abstand zu echten Bildern bleibt also groß; das Ergebnis „ergänzen statt ersetzen“ ändert sich nicht.

Zuletzt sollte der Generator die Schwäche bei mehreren Zusatzschildern (Abschnitt 5.5) angehen. In v3 hängt bei 15 % der Bilder eine zweite Platte unter oder über der ersten. Die Paare stammen je zur Hälfte aus echten Trainingskombinationen und aus typischen Begleitern (Pfeil, Entfernung, Länge, Zeitangabe, Text). Gemessen wurde „echt + synthetisch“ mit v3 gegen die bisherige Variante, auf denselben 507 Ausschnitten mit 21 Doppelschildern:

| | nur echt | echt + synthetisch | echt + synthetisch, v3 (gestapelt) |
|---|---|---|---|
| Doppelschild exakt (n = 21) | 17,5 ± 5,5 % | 25,4 ± 5,5 % | 27,0 ± 2,7 % |
| Einzelzeichen darin erkannt | 35,7 ± 4,8 % | 43,7 ± 1,4 % | 45,2 ± 2,4 % |
| Zusatzzeichen exakt | 84,0 ± 1,7 % | 84,4 ± 0,2 % | 84,2 ± 1,1 % |
| Zusatzzeichen Makro-F1 | 0,57 ± 0,03 | 0,61 ± 0,01 | 0,60 ± 0,02 |
| Zielgruppe richtig (n = 138) | 77,5 ± 3,3 % | 81,4 ± 2,1 % | 80,4 ± 0,7 % |

Synthetische Bilder überhaupt heben die Doppelschilder deutlich (17,5 → 25,4 %); das Stapeln bringt darüber hinaus 1,6 Punkte, im Mittel ein Drittel Schild je Seed und damit innerhalb der Streuung. Die übrigen Werte liegen ebenfalls innerhalb der Streuung. Das Endmodell bleibt deshalb ohne gestapelte Bilder. Mehr Realismus im Generator lohnt sich hier nicht mehr; für Doppelschilder fehlen echte Beispiele.

**Gezielte synthetische Bilder gegen eine Kontext-Verzerrung.** Die automatische Prüfung der Web-App (Abschnitt 6) zeigte als häufigsten Fehler, dass ein Bus-Zusatzzeichen unter dem Gefahrzeichen „Gefahrenstelle“ als Straßenbahn gelesen wird (10 Testbilder). Die Ursache liegt im Kontext der Trainingsdaten: Die 132 echten Bus-Ausschnitte hängen fast alle unter Parkschildern, keiner unter einer Gefahrenstelle; von den 32 Straßenbahn-Ausschnitten hängen dagegen 27 unter einer Gefahrenstelle. Das Netz hat also gelernt, dass ein Fahrzeug-Piktogramm unter diesem Hauptschild eine Straßenbahn ist. Neue echte Fotos helfen hier kaum, weil Mapillary nur nach dem Zusatzzeichen, nicht nach dem Hauptschild darüber filtern lässt. Deshalb habe ich gezielt je 300 synthetische Bilder „Gefahrenstelle + Bus“ und „Gefahrenstelle + Straßenbahn“ erzeugt (`synthetische_zusatzbilder.py --haupt Gefahrenstelle`) und das Endmodell sonst unverändert neu trainiert (Notebook Abschnitt 16).

| echter Test | Endmodell | + Bus/Straßenbahn unter Gefahrenstelle |
|---|---|---|
| Bus als Straßenbahn gelesen (Web-App-Prüfung) | 10 | 1 |
| F1 Bus / Straßenbahn | 0,67 / 0,24 | 0,78 / 0,57 |
| alle Zusatzzeichen exakt | 85,8 % | 86,5 % |
| Zielgruppe richtig | 93,4 % | 92,5 % |
| Makro-F1 | 0,70 | 0,68 |

Der gezielte Fehler verschwindet fast ganz, das Gesamtergebnis ändert sich aber nicht messbar: In der Web-App-Prüfung werden 13 Beispiele richtig und 16 andere falsch (etwa „Bus“ zusätzlich als „Bus frei“ oder übersehenes „Abschleppen“); die Unterschiede liegen in der Streuung zwischen einzelnen Läufen. Das Endmodell bleibt deshalb `endmodell_synth`. Der Versuch zeigt aber zweierlei: Die automatische Fehlerprüfung findet Kontext-Verzerrungen, die in den Gesamtzahlen untergehen, und synthetische Bilder können eine fehlende Kombination gezielt nachliefern, ohne echte Fotos zu ersetzen.

### 5.8 Ausblick-Prototyp: Schildmasten im ganzen Foto finden



Modell A braucht einen Ausschnitt um den Schildmast; im Demonstrator rahmt ihn bisher der Mensch. Als Prototyp sucht ein Detektor die Masten im ganzen Foto. Gewählt wurde YOLO [10] in der Variante YOLOv8n von Ultralytics [11], vortrainiert auf COCO, mit einer einzigen Klasse „Schildmast“.

**Daten.** Für jeden der 6.439 Ausschnitte ist sein Rahmen im Originalfoto bekannt. Ausgeschnitten wurde aber meist nur ein Mast je Foto: Von den Verkehrszeichen, die Mapillary in 493 Fotos erkannt hatte, lagen nur 26 % in einem eigenen Rahmen. Ein Detektor, der die übrigen Masten als Hintergrund lernt, würde viele Schilder übersehen. Deshalb wurden für alle 3.128 Fotos die Mapillary-Erkennungen nachgeladen (`scripts/daten/mapillary_erkennungen_nachladen.py`). Einzelne Verkehrszeichen von vorn, die übereinander hängen, werden zu einem Mast zusammengefasst und so breit gerandet wie die eigenen Ausschnitte (12 % seitlich, 10 % oben und unten, gemessen an 822 Masten). Rückseiten und Wegweiser zählen nicht. Masten, die nach dem Verkleinern auf 1.280 Pixel Breite niedriger als 12 Pixel sind, sind für Modell A zu klein; sie wurden grau übermalt (2.583 Masten), damit der Detektor sie weder als Ziel noch als Hintergrund lernt. Ergebnis: 10.032 Mastrahmen, davon 5.812 eigene Ausschnitte, im Median 34 Pixel hoch (`scripts/daten/yolo_daten.py`). Die Aufteilung folgt Abschnitt 3.5: 2.201 Fotos Training, 360 Validierung, 567 Test.

**Training.** Bildgröße 1.280 Pixel, weil die Masten klein sind, höchstens 50 Epochen mit Abbruch nach 15 Epochen ohne Verbesserung, auf einer T4 in Colab. Der Lauf ging über alle 50 Epochen (1,65 Stunden); das beste Validierungsergebnis lag in Epoche 37 (mAP50 0,622), danach stagnierte es.

**Ergebnis.** Auf den 567 Testfotos: Präzision 0,735, Recall 0,620, mAP50 0,681 (mAP50–95 0,482). Gezählt werden dabei alle Masten, also auch die automatisch aus Mapillary übernommenen. Ende-zu-Ende, also Detektor und danach Modell A, gemessen an den 650 von Hand geprüften Testmasten (`scripts/auswertung/detektor_ende_zu_ende.py`; übersehene Masten zählen als falsch):

| | Hand-Rahmen | Detektor + Modell A |
|---|---|---|
| Mast gefunden (IoU ≥ 0,5) | 100 % | 97,7 % (635 von 650) |
| Hauptschild richtig | 98,4 % | 96,3 % |
| alle Zusatzzeichen exakt | 85,5 % | 79,4 % |
| Zielgruppe richtig | 93,4 % | 87,3 % |

Wie genau der Rahmen sitzen muss, zeigt ein Vorversuch: Werden die Kanten der Hand-Rahmen zufällig um etwa 4 % verschoben, sinkt die Zielgruppe von 93,4 auf 92,1 %. Der Detektor findet also fast alle von Hand gerahmten Masten; der Verlust von gut sechs Prozentpunkten bei den Zusatzzeichen kommt vor allem von ungenauer sitzenden Rahmen, die einen Teil des Zusatzzeichens abschneiden oder ein fremdes Schild mitnehmen. Die 15 übersehenen Masten sind meist dicht stehende Schilder, bei denen der Detektor anders gruppiert als die Hand-Rahmen. Die niedrige Präzision gegen die Hand-Rahmen (0,35) ist kein echter Fehler: Die Stichprobe der „Fehlalarme“ zeigt fast nur echte Verkehrsschilder, die beim Labeln nicht gerahmt wurden. Für die Demo reicht der Detektor deshalb; das Hauptergebnis der Arbeit bleiben die Zahlen mit Hand-Rahmen.

---

## 6 Demonstrator

Der Demonstrator ist eine Web-App mit einem FastAPI-Backend (`src/demo/webapp.py`) und einer eigenen Oberfläche in HTML, CSS und JavaScript (`src/demo/web/`). Er läuft lokal auf der CPU und lädt keine externen Skripte oder Schriften, funktioniert also auch ohne Internet.

```powershell
.\venv\Scripts\python scripts/demo/webapp.py        # öffnet http://127.0.0.1:8000
```

Ablauf: Foto laden oder in das Feld ziehen, den Schildmast mit der Maus umrahmen (oder „Schilder finden“ und einen gefundenen Rahmen anklicken), „Erkennen“. Der Browser schneidet den Rahmen aus und schickt nur den Ausschnitt an `POST /api/erkennen`. Die Oberfläche zeigt zuerst die Antwort auf die eigentliche Frage, für wen die Regel gilt, darunter, was erkannt wurde. Die Antwort enthält die drei wahrscheinlichsten Hauptschilder, ob ein Zusatzschild da ist, die erkannten Zusatzzeichen mit Wahrscheinlichkeit, knappe Kandidaten zwischen 0,2 und 0,5, die Regel mit *gilt für*, *ausgenommen*, *nicht betroffen*, Bedingungen und Hinweisen sowie eine Grad-CAM-Karte [8]. Liegt das Hauptschild unter 50 % oder ein Zusatzzeichen knapp unter der Schwelle, erscheint ein Hinweis, das Ergebnis mit Vorsicht zu lesen. Eine Beispielleiste zeigt je ein echtes Testbeispiel pro Zusatzzeichen als ganzes Straßenfoto mit markiertem Mast; ein Klick wählt den geprüften Mast als Rahmen vor und erkennt ihn. Die Auswahl hängt nicht davon ab, ob das Modell das Beispiel erkennt; neben dem Ergebnis steht, ob es mit dem geprüften Testlabel übereinstimmt und bei einer Abweichung, ob Haupt- oder Zusatzzeichen abweicht.

![Demonstrator: Überholverbot mit LKW, Bus, Anhänger](../praesentationen/bilder/webapp.png)

*Beispiel aus dem Testsatz: Überholverbot mit Zusatzzeichen „LKW, Bus, Anhänger“ auf einer Autobahn. Das Modell erkennt beide Zeichen (je 91 %), die Regel gilt nur für LKW über 3,5 t, Busse und PKW mit Anhänger, nicht für PKW, Krafträder und Fahrräder; das Ergebnis stimmt mit dem Testlabel überein.*

**Texterkennung für Zusatzschilder mit Schrift.** Text- und Zeitschilder erkennt Modell A kaum, weil es nur wenige echte Bilder davon gibt (Abschnitt 5.5). Der Demonstrator hat dafür eine zweite Stufe (`src/demo/ocr.py`): Sieht Modell A ein Zusatzschild, ist aber bei der Art unsicher oder tippt auf eine Schrift-Klasse (Text, Zeitangabe, Entfernung, Länge einer Strecke, andere), liest EasyOCR [12] den Ausschnitt. Der ganze gelesene Text wird dann nicht einer festen Klasse zugeordnet, sondern nach den Mustern der amtlichen Zusatzzeichen in Bestandteile der Regel zerlegt: „… frei“ (Anlieger, Lieferverkehr, Taxi, Bewohner mit Parkausweis) wird zur Ausnahme, „nur …“ zur Zielgruppe, „mit Parkschein“ oder „mit Parkscheibe“ zur Bedingung, Uhrzeiten und Wochentage („Mo–Fr 7–19 h“, „werktags“) sowie Nässe oder Schnee werden zur Bedingung mit dem gelesenen Wortlaut, „80 m“ und „auf 2 km“ zum Hinweis; unter einem Gefahrzeichen gilt auch eine Zahl ohne gelesene Einheit („800“) als Entfernung. Was keinem Muster folgt, etwa „Vorsicht Schulkinder“ oder „Ausfahrt freihalten“, erscheint vollständig als Hinweis. Zeichen, die aus dem gelesenen Text stammen, tragen in der Oberfläche den Vermerk „gelesen“ statt einer Wahrscheinlichkeit des Netzes. So wird aus „Lieferverkehr frei, Mo–Fr 7–19 h“ unter einem Halteverbot die Regel „ausgenommen: Lieferverkehr · Zeit: Mo–Fr 7–19 h“. Auf den 650 Testausschnitten springt die Stufe 74-mal an und ändert vier Vorhersagen: drei werden richtig, eine bleibt falsch (aus „Länge einer Strecke“ wird Zeitangabe statt nichts); keine richtige Vorhersage wird falsch. Dazu kommt eine Ausschlussregel: „Länge einer Strecke“ und „Entfernung“ stehen in keinem Label zusammen (0 von 23); sagt das Netz beide voraus, bleibt nur das wahrscheinlichere (`src/demo/vorhersage.py`). Die Regel allein hebt alle Zusatzzeichen exakt von 85,8 auf 86,8 %, zusammen mit der Texterkennung auf 87,2 %; bei den 38 Testschildern mit Schrift-Klassen sind dann 21 statt 12 richtig. Einige Regeln (Ziffer „O“ als 0 lesen, „frei“ allein nicht als Text zählen, Gewichte nur zusammen mit anderem Text, weil „3,5 t“ meist auf dem Hauptschild steht) habe ich nach Durchsicht dieser Testfälle ergänzt; die Zahlen sind deshalb leicht optimistisch. Der eigentliche Engpass ist das Lesen: Ausschnitte unter etwa 90 Pixeln Höhe sind für die Texterkennung meist zu klein (`scripts/auswertung/ocr_auswertung.py`).

Die Vorhersagelogik (`src/demo/vorhersage.py`) ist von der Oberfläche getrennt und wie die API durch Tests abgedeckt (`tests/test_demo.py`, `tests/test_webapp.py`). Zusätzlich schickt `scripts/auswertung/webapp_pruefung.py` alle 477 Beispielausschnitte wie die Oberfläche an `/api/erkennen` und vergleicht mit den Testlabels: Hauptschild 98,1 %, Zusatzzeichen exakt 87,6 %, beides 86,4 % richtig; die 65 Fehlfälle stehen mit Vorschaubild in `results/webapp_pruefung/bericht.html`, eine feste Auswahl davon prüft `tests/test_webapp_echt.py` bei jedem Testlauf.

---

## 7 Diskussion und Grenzen

- **Kleine Testmengen bei seltenen Klassen:** Abschleppen, Umweltzone, Text, Zeitangabe, Straßenbahn und Bei Nässe haben im Test ein bis sieben Beispiele. Ihre F1-Werte sind Tendenzen, ein einzelnes Bild ändert sie stark.
- **Einzelne Läufe:** Das Endmodell und die Stufe „alle“ der Lernkurve beruhen auf je einem Lauf. Die Seed-Wiederholungen der übrigen Stufen zeigen eine Streuung von höchstens 1,3 Punkten bei der Zielgruppe und 1,7 Punkten beim exakten Zusatz; Unterschiede in dieser Größe zwischen einzelnen Läufen sind nicht belastbar.
- **Ungeprüfte Trainingslabels:** Im Training stammen die meisten Zusatzzeichen-Labels ungeprüft von Mapillary. Fehler darin begrenzen, was das Modell lernen kann; der Test ist dagegen vollständig geprüft.
- **Hauptschild-Labels im Test:** 138 Hauptschild-Labels im Test hat ein KI-Assistent ergänzt, nicht ein Mensch. Eine Zufallsstichprobe von 24 dieser Labels (Seed 2027) habe ich von Hand geprüft: alle 24 stimmen. Bei 24 von 24 liegt die Fehlerquote mit 95 % Sicherheit unter etwa 12 % (Dreierregel 3/n); auf alle 619 Testbilder mit Hauptschild-Label bezogen verschiebt das die Hauptschild-Genauigkeit höchstens um rund 2,7 Punkte, wahrscheinlich deutlich weniger.
- **Region:** Getestet wurde nur in Nordrhein-Westfalen. Schilder anderer Bundesländer sind in Training und Validierung enthalten, ein Test dort fehlt.
- **Mehrere Zusatzschilder:** Gestapelte Zusatzschilder erkennt das Modell fast nie vollständig (1 von 19 Testbildern exakt), weil sie im Training selten sind (Abschnitt 5.5). Synthetisch gestapelte Zusatzschilder haben daran nichts Messbares geändert (Abschnitt 5.7).
- **Ausschnitte statt ganzer Fotos:** Das Modell erwartet einen Ausschnitt des Schildmasts. Der YOLO-Detektor findet zwar 97,7 % der Testmasten, seine Rahmen sitzen aber ungenauer als von Hand; die Zielgruppe stimmt dann nur in 87,3 statt 93,4 % der Fälle (Abschnitt 5.8). Die Hauptergebnisse beruhen deshalb auf Hand-Rahmen.
- **Regeltabelle und Text-Zusatzzeichen:** Die Tabelle nach StVO deckt die 26 Klassen ab; seltene Sonderfälle fallen unter „andere“ oder „Text“. Die Texterkennung im Demonstrator (Abschnitt 6) liest solche Schilder, aber nur, wenn die Schrift groß genug ist: Bei Ausschnitten unter etwa 90 Pixeln Höhe bleibt sie meist unlesbar, und ihre Regeln sind von Hand geschrieben und an wenigen Beispielen geprüft.
- **Synthetische Daten:** E1 zeigt, dass Synset für das Hauptschild weitgehend reicht. Für das Zusatzzeichen reicht Synset nicht, weil das Zusatzschild abgeschnitten ist. Eigene synthetische Zusatzbilder ergänzen echte Fotos, ersetzen sie aber nicht (Abschnitt 5.7). Für „Gefahrgut“ gibt es keine echten Fotos; ob das Netz es allein aus synthetischen Bildern lernt, lässt sich nicht messen.

---

## 8 Fazit und Ausblick

Ein Multi-Task-Netz mit maskiertem Verlust verbindet synthetische Bilder für das Hauptschild mit wenigen echten Bildern für das Zusatzzeichen. Auf echten Testfotos aus fremden Regionen erkennt es das Hauptschild zu 98 % und leitet bei rund 93 % der relevanten Schilder die richtige Zielgruppe ab. Die Lernkurve beantwortet die Forschungsfrage: Ab etwa 100 echten Bildern je Zusatzzeichen stimmt die Zielgruppe in rund 94 % der Fälle, mit 50 Bildern sind es bereits rund 92 %, ohne echte Bilder 0 %. Gezielt nachgeladene echte Fotos haben mehr gebracht als Änderungen an Schwellen oder Klassengewichten. Synthetische Zusatzbilder ergänzen sie und verbessern vor allem seltene Klassen, ersetzen echte Fotos aber nicht. Zwei Prototypen im Demonstrator gehen über die Ausschnitte hinaus: Ein YOLO-Detektor findet 97,7 % der Schildmasten im ganzen Foto, und eine Texterkennung liest Zusatzschilder mit Schrift, wodurch zusammen mit einer Ausschlussregel bei den Testschildern mit Schrift 21 statt 12 von 38 richtig sind.

Nächste Schritte:

- synthetische Bilder für Pfeile, Zahlen und Text realistischer machen, weil diese bisher am schlechtesten übertragen werden,
- das Endmodell und die Stufe 100 der Lernkurve mit weiteren Seeds absichern,
- die Rahmen des Detektors genauer machen (zum Beispiel mit eigenen Hand-Rahmen als Trainingsziel statt Mapillary-Erkennungen), damit die Erkennung im ganzen Foto an die Hand-Rahmen heranreicht,
- die Texterkennung an einem eigenen, größeren Satz von Text-Zusatzschildern prüfen, statt an den 38 Testschildern, an denen die Regeln mitentwickelt wurden.

---

## Anhang: Reproduzieren

| Schritt | Befehl |
|---|---|
| Umgebung | `python -m venv venv` und `venv\Scripts\pip install -r requirements.txt` |
| echte Fotos laden | `python scripts/daten/scrape_mapillary.py` (Token in `mapillary_token.txt`, nicht im Repo) |
| seltene Klassen nachladen | `python scripts/daten/scrape_mapillary.py --quelle zielgruppen --max 60 --werte …` |
| Ausschnitte erzeugen | `python scripts/daten/crop_signs.py mapillary` |
| Labels prüfen | `python scripts/daten/review_crops.py` (mit `--klassen` nur bestimmte Klassen) |
| Hauptschilder nachlabeln | `python scripts/daten/hauptschild_nachlabeln.py`, Vorschläge: `python scripts/daten/hauptschild_auto.py --eichen` |
| Daten für Colab packen | `python scripts/daten/pack_colab_data.py` → `data/colab_daten.zip` nach Google Drive |
| synthetische Zusatzbilder | `python scripts/daten/synset_auswahl.py`, dann `python scripts/daten/synthetische_zusatzbilder.py --je-klasse 600 --keins 3000` |
| Training und E4 | `notebooks/train_multitask_colab.ipynb`, Abschnitte 1–10 |
| Versuch synthetische Bilder und Endmodell | dasselbe Notebook, Abschnitte 11 und 12; Generator v2 und v3 (gestapelte Zusatzschilder): Abschnitte 13 und 14 |
| YOLO-Detektor | `python scripts/daten/mapillary_erkennungen_nachladen.py`, `python scripts/daten/yolo_daten.py`, Training im Notebook Abschnitt 15 → `models/yolo_mast.pt`; Auswertung `python scripts/auswertung/detektor_ende_zu_ende.py --detektor models/yolo_mast.pt` |
| Texterkennung | `pip install easyocr`; Auswertung `python scripts/auswertung/ocr_auswertung.py` |
| E1 | `python scripts/auswertung/experiment_e1.py` |
| Tests | `python -m pytest tests` |
| Demonstrator | `python scripts/demo/webapp.py` |

Rohergebnisse (JSON, Logs, Verlaufskurven, ohne Gewichte) liegen lokal in `multitask_ergebnisse/`: `endmodell_synth` (Endmodell), `endmodell_synth_bus` (Versuch Bus unter Gefahrenstelle, Abschnitt 5.7), `multitask_selten` (vorheriges Modell), `e1`, `e4_pfeile`, `e4_pfeile_seed1`, `e4_pfeile_seed2`.

---

## Quellen

[1] J. Stallkamp, M. Schlipsing, J. Salmen und C. Igel, „Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition,“ *Neural Networks*, Bd. 32, S. 323–332, 2012, doi: 10.1016/j.neunet.2012.02.016.

[2] Mapillary, Straßenfotos verschiedener Nutzer, Lizenz CC BY-SA 4.0. [Online]. Verfügbar: https://www.mapillary.com. Zugriff: 18.11.2026.

[3] C. Ertler, J. Mislej, T. Ollmann, L. Porzi, G. Neuhold und Y. Kuang, „The Mapillary Traffic Sign Dataset for detection and classification on a global scale,“ in *Proc. ECCV*, 2020, S. 68–84, doi: 10.1007/978-3-030-58592-1_5.

[4] A. Sielemann, L. Loercher, M.-L. Schumacher, S. Wolf, M. Roschani, J. Ziehn und J. Beyerer, „Synset Signset Germany: A synthetic dataset for German traffic sign recognition,“ in *Proc. IEEE ITSC*, 2024, S. 3383–3390, doi: 10.1109/ITSC58415.2024.10920175. Daten: https://huggingface.co/datasets/FraunhoferIOSB/Synset-Signset-Germany. Zugriff: 17.11.2026.

[5] R. Caruana, „Multitask learning,“ *Machine Learning*, Bd. 28, S. 41–75, 1997, doi: 10.1023/A:1007379606734.

[6] K. He, X. Zhang, S. Ren und J. Sun, „Deep residual learning for image recognition,“ in *Proc. IEEE CVPR*, 2016, S. 770–778, doi: 10.1109/CVPR.2016.90.

[7] T.-Y. Lin, P. Goyal, R. Girshick, K. He und P. Dollár, „Focal loss for dense object detection,“ in *Proc. IEEE ICCV*, 2017, S. 2999–3007, doi: 10.1109/ICCV.2017.324.

[8] R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh und D. Batra, „Grad-CAM: Visual explanations from deep networks via gradient-based localization,“ in *Proc. IEEE ICCV*, 2017, S. 618–626, doi: 10.1109/ICCV.2017.74.

[9] Wikimedia Commons, amtliche Vorlagen der Zusatzzeichen nach VzKat als SVG (66 Dateien, gemeinfrei; Liste in `configs/zusatz_vorlagen.json`). [Online]. Verfügbar: https://commons.wikimedia.org. Zugriff: 15.12.2026.

[10] J. Redmon, S. Divvala, R. Girshick und A. Farhadi, „You only look once: Unified, real-time object detection,“ in Proc. IEEE CVPR, 2016, S. 779–788, doi: 10.1109/CVPR.2016.91.

[11] G. Jocher, A. Chaurasia und J. Qiu, Ultralytics YOLOv8, Software, Lizenz AGPL-3.0. [Online]. Verfügbar: https://github.com/ultralytics/ultralytics. Zugriff: 21.12.2026.

[12] JaidedAI, EasyOCR, Software, Version 1.7.2, Lizenz Apache-2.0. [Online]. Verfügbar: https://github.com/JaidedAI/EasyOCR. Zugriff: 21.12.2026.

Bibliografische Angaben geprüft über Crossref am 05.12.2026.
