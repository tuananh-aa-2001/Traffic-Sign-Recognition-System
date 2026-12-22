"""
Abschlusspräsentation (20 Minuten mit Demonstrator) aus der Einstiegspräsentation bauen.

Übernimmt Titel, Problem, Forschungsfrage, Ansatz (als Folie Modell A), Quellen und Dank aus
praesentationen/01_einstiegspraesentation.pptx und ergänzt die Ergebnisfolien. Alle Zahlen stehen unten als
Konstanten mit ihrer Herkunft in multitask_ergebnisse/; nach neuen Läufen dort anpassen und das Skript erneut
ausführen. Bilder: scripts/auswertung/folienbilder.py.

  python scripts/auswertung/abschlusspraesentation_bauen.py
"""

import os
import sys

from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.util import Emu, Pt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from folienbau import B, L, Folienbau, ersetze, fehlerbalken, nummern_umschreiben, setze_text, stil  # noqa: E402

SRC = "praesentationen/01_einstiegspraesentation.pptx"
OUT = "praesentationen/03_abschlusspraesentation.pptx"
BILDER = "praesentationen/bilder"
DATUM = "19.01.2027"          # Termin der eigenen Gruppe (19.01. oder 26.01.2027)

# Modell A: multitask_ergebnisse/endmodell_synth/ergebnis.json (echter Test)
A = {"haupt": "98,4 %", "da": "99,4 %", "exakt": "85,8 %", "zielgruppe": "93,4 %", "micro": "0,91", "makro": "0,70",
     "epoche": 14}
# E1: multitask_ergebnisse/e1/ergebnis.json
E1 = {"synset": (0.924, 0.989), "gtsrb": (0.994, 0.863)}      # (GTSRB-Test, Synset-Val)
# E4 mit Pfeil-Oversampling: multitask_ergebnisse/e4_pfeile*, Mittel über drei Seeds bei 25, 50, 150
E4_STUFEN = ["25", "50", "100", "150", "alle"]
E4 = {"Zielgruppe richtig": ((0.874, 0.918, 0.946, 0.942, 0.923), (0.013, 0.007, 0.004, 0.004, 0)),
      "Zusatzzeichen exakt": ((0.803, 0.847, 0.878, 0.867, 0.836), (0.011, 0.009, 0.017, 0.005, 0))}
# F1 je Klasse (endmodell_synth, Klassen mit Testbildern) und echte Ausschnitte der Klasse außerhalb des Tests
F1 = [("Abschleppen", 28, 0.6), ("Bei Nässe", 77, 1.0), ("Zeitangabe", 3, 0.0), ("Text (Anlieger frei)", 12, 0.0),
      ("Straßenbahn", 32, 0.23), ("Umweltzone frei", 31, 1.0), ("andere", 26, 0.0), ("Pfeil links", 38, 0.73),
      ("Entfernung", 38, 0.48), ("Pfeile beidseitig", 20, 0.61), ("Pfeil rechts", 73, 0.89), ("Bus", 132, 0.67),
      ("Bus frei", 109, 0.88), ("Schwerbehinderte", 128, 0.98), ("LKW", 151, 0.89), ("Rad frei", 192, 0.97),
      ("PKW", 138, 0.97), ("LKW, Bus, Anhänger", 317, 1.0), ("Krafträder", 129, 1.0), ("Landwirtschaft frei", 10, 0.91),
      ("Länge einer Strecke", 103, 0.81), ("Abknickende Vorfahrt", 20, 1.0),
      ("Radverkehr beide Richtungen", 49, 0.57)]
# Versuch synthetische Zusatzbilder: results/synth_alle, synth_v2, synth_v3 (echt_halte, Mittel über 3 Seeds)
SYNTH = [("", "nur echt", "echt + synthetisch", "nur synthetisch"),
         ("Zusatzzeichen exakt", "84,0 %", "84,4 %", "72,7 %"),
         ("Makro-F1", "0,57", "0,61", "0,40"),
         ("Zielgruppe richtig", "77,5 %", "81,4 %", "51,2 %")]

QUELLEN = [
    "[1] J. Stallkamp, M. Schlipsing, J. Salmen und C. Igel, „Man vs. computer: Benchmarking machine learning "
    "algorithms for traffic sign recognition,“ Neural Networks, Bd. 32, S. 323–332, 2012, "
    "doi: 10.1016/j.neunet.2012.02.016.",
    "[2] Mapillary, Straßenfotos der Nutzer mfa, mac_do, chuck, dsmm, bravewaffle, jakre73, uwekoch, baldur80, "
    "teddy73, LouCipher und descilla, Lizenz CC BY-SA 4.0. [Online]. Verfügbar: https://www.mapillary.com. "
    "Zugriff: 18.11.2026.",
    "[3] C. Ertler, J. Mislej, T. Ollmann, L. Porzi, G. Neuhold und Y. Kuang, „The Mapillary Traffic Sign Dataset "
    "for detection and classification on a global scale,“ in Proc. ECCV, 2020, S. 68–84, "
    "doi: 10.1007/978-3-030-58592-1_5.",
    "[4] A. Sielemann et al., „Synset Signset Germany: A synthetic dataset for German traffic sign recognition,“ "
    "in Proc. IEEE ITSC, 2024, S. 3383–3390, doi: 10.1109/ITSC58415.2024.10920175. Daten: "
    "https://huggingface.co/datasets/FraunhoferIOSB/Synset-Signset-Germany. Zugriff: 17.11.2026.",
    "[5] R. Caruana, „Multitask learning,“ Machine Learning, Bd. 28, S. 41–75, 1997, doi: 10.1023/A:1007379606734.",
    "[6] K. He, X. Zhang, S. Ren und J. Sun, „Deep residual learning for image recognition,“ in Proc. IEEE CVPR, "
    "2016, S. 770–778, doi: 10.1109/CVPR.2016.90.",
    "[7] T.-Y. Lin, P. Goyal, R. Girshick, K. He und P. Dollár, „Focal loss for dense object detection,“ in Proc. "
    "IEEE ICCV, 2017, S. 2999–3007, doi: 10.1109/ICCV.2017.324.",
    "[8] R. R. Selvaraju et al., „Grad-CAM: Visual explanations from deep networks via gradient-based "
    "localization,“ in Proc. IEEE ICCV, 2017, S. 618–626, doi: 10.1109/ICCV.2017.74.",
    "[9] Wikimedia Commons, amtliche Vorlagen der Zusatzzeichen nach VzKat als SVG (66 Dateien, gemeinfrei). "
    "[Online]. Verfügbar: https://commons.wikimedia.org. Zugriff: 15.12.2026.",
    "[10] J. Redmon, S. Divvala, R. Girshick und A. Farhadi, „You only look once: Unified, real-time object "
    "detection,“ in Proc. IEEE CVPR, 2016, S. 779–788, doi: 10.1109/CVPR.2016.91.",
    "[11] G. Jocher, A. Chaurasia und J. Qiu, Ultralytics YOLOv8, Software, AGPL-3.0. [Online]. Verfügbar: "
    "https://github.com/ultralytics/ultralytics. Zugriff: 21.12.2026.",
    "[12] JaidedAI, EasyOCR, Software, Version 1.7.2, Apache-2.0. [Online]. Verfügbar: "
    "https://github.com/JaidedAI/EasyOCR. Zugriff: 21.12.2026.",
    "Bibliografische Angaben geprüft über Crossref am 05.12. und 21.12.2026.",
]

f = Folienbau(SRC)
titel, problem, frage, daten_alt, ansatz, quellen, dank = f.alt

# ---------------------------------------------------------------- übernommene Folien
for sh in titel.shapes:
    if sh.has_text_frame:
        ersetze(sh, "Einstiegspräsentation", "Abschlusspräsentation")
        ersetze(sh, "24.11.2026", DATUM)
titel.notes_slide.notes_text_frame.text = (
    "Frage und Ansatz kennen Sie aus der Zwischenpräsentation; ich fasse sie in einer Folie zusammen und zeige dann "
    "nur, was seitdem dazugekommen ist: geprüfte Labels und nachgeladene seltene Klassen, synthetische "
    "Zusatzbilder, das Endmodell, einen Detektor für ganze Fotos, eine Texterkennung für Zusatzschilder mit Schrift "
    "und zum Schluss den Demonstrator live.")
for sh in dank.shapes:
    if sh.has_text_frame and "Einstiegspräsentation" in sh.text_frame.text:
        ersetze(sh, "Einstiegspräsentation", "Abschlusspräsentation")
        sh.width = Emu(6000000)
# Einstieg zitiert He, Lin, Selvaraju als [3]-[5]; in dieser Präsentation [6]-[8]
nummern_umschreiben([problem, frage, ansatz], {3: 6, 4: 7, 5: 8})
ansatz.shapes.title.text = "Stand 15.12.: ab etwa 100 echten Bildern"
ansatz.notes_slide.notes_text_frame.text = (
    "Kurz zur Erinnerung. Die Forschungsfrage: Ab wie vielen echten Bildern je Zusatzzeichen erkennt ein "
    "Multi-Task-Modell die Zusatzzeichen so gut, dass sich die betroffene Zielgruppe ableiten lässt? Die Antwort aus "
    "der Zwischenpräsentation gilt weiter: ab etwa 100 Bildern, mit 50 schon 92 Prozent. Modell A ist ein einziges Netz: Ein ResNet-18, vortrainiert auf ImageNet, sieht den Ausschnitt mit Haupt- und "
    "Zusatzschild in 128 mal 128 Pixeln. Daran hängen drei Köpfe: das Hauptschild, ob ein Zusatzschild da ist, und "
    "welche Zusatzzeichen, als Multi-Label mit Sigmoid. Der Verlust ist maskiert: Jeder Kopf lernt nur aus Bildern, "
    "die sein Label haben. Synset kennt das Hauptschild, aber nicht das Zusatzzeichen; echte Fotos und eigene "
    "synthetische Zusatzbilder kennen das Zusatzzeichen. Die Zielgruppe rechnet kein Netz aus, sondern eine Tabelle "
    "nach StVO.")
weg = []
for sh in ansatz.shapes:
    if sh.has_text_frame:
        ersetze(sh, "lernt aus: echte Fotos", "lernt aus: echte + synthetische")
        if sh.text_frame.text.startswith("Maskierter Verlust"):
            weg.append(sh)
for sh in weg:   # Form bleibt (Animation verweist darauf), nur ohne Text
    for para in list(sh.text_frame.paragraphs)[1:]:
        para._p.getparent().remove(para._p)
    for run in sh.text_frame.paragraphs[0].runs:
        run.text = ""
setze_text(quellen.placeholders[1], QUELLEN, 10)

# ---------------------------------------------------------------- Verwandte Arbeiten
s = f.neue_folie("Verwandte Arbeiten",
    "GTSRB ist der klassische Datensatz für Verkehrszeichen, kennt aber nur das Hauptschild. Ich nutze ihn in E1 als "
    "echten Vergleich. Der Mapillary-Datensatz führt Zusatzschilder als eigene Klassen, aber ohne Bezug zum "
    "Hauptschild darüber. Seine Klassennamen nutze ich, um echte Fotos gezielt zu suchen. Synset Signset Germany "
    "liefert synthetische deutsche Schilder in großer Menge, aber ohne Label für das Zusatzzeichen. Multi-Task-"
    "Lernen nach Caruana verbindet die Teile: Ein Netz lernt mehrere Aufgaben gemeinsam, jede aus den Daten, die "
    "für sie ein Label haben. Die Lücke, die ich schließe: Hauptschild und Zusatzzeichen zusammen zu einer Regel.")
tab = f.tabelle(s, [("Arbeit", "Was sie bietet", "Was fehlt", "Nutzung hier"),
                    ("GTSRB [1]", "Echte Fotos, 43 Hauptschilder", "Zusatzzeichen", "Vergleich in E1"),
                    ("Mapillary Traffic Sign Dataset [3]", "Zusatzschilder als eigene Klassen",
                     "Bezug zum Hauptschild", "Suche nach echten Fotos"),
                    ("Synset Signset Germany [4]", "Synthetische deutsche Schilder, 211 Klassen",
                     "Label für das Zusatzzeichen", "Training Hauptschild"),
                    ("Multi-Task-Lernen [5]", "Mehrere Aufgaben in einem Netz", "–", "Drei Köpfe, maskierter Verlust")],
                L, 1450000, B, 3200000, [3000000, 2900000, 2300000, B - 8200000], 16)
t = f.text(s, L, 4950000, B, 600000,
           "Lücke: Kein Datensatz verbindet Hauptschild und Zusatzzeichen zu einer Regel für eine Zielgruppe.", 18)
f.anim.append((s, [[tab], [t]]))
f.quelle(s, "Quellen: [1] Stallkamp et al., 2012 · [3] Ertler et al., ECCV 2020 · [4] Sielemann et al., IEEE ITSC "
            "2024 · [5] Caruana, Machine Learning 1997")
verwandt = s

# ---------------------------------------------------------------- Daten
s = f.neue_folie("Daten: synthetisch und echt",
    "Drei Datenquellen. Synset liefert gut 84.000 synthetische Trainingsbilder für das Hauptschild. Die echten "
    "Ausschnitte kommen von Mapillary: Fotos mit Schilderkennungen, aus denen ich die Kombination aus Haupt- und "
    "Zusatzschild ausschneide. Getrennt wird nach Ort: 651 Testbilder aus Aachen, der Eifel und Köln kommen nie ins "
    "Training. Validiert wird in sechs anderen Städten, trainiert im übrigen Deutschland. Unten echte Ausschnitte "
    "aus dem Testsatz.")
w = (B - 2 * 250000) // 3
gruppen = []
for k, (wert, label) in enumerate([("84.400", "synthetische Trainingsbilder (Synset), Hauptschild"),
                                   ("4.638", "echte Ausschnitte für Training und Validierung (Mapillary)"),
                                   ("651", "echte Testbilder aus Aachen, Eifel und Köln, nie im Training")]):
    gruppen.append(f.zahl(s, L + k * (w + 250000), 1400000, w, wert, label))
b = f.bild(s, f"{BILDER}/ausschnitte.png", L, 3100000, w=B)
f.anim.append((s, gruppen + [[b]]))
f.quelle(s, "Unten: echte Test-Ausschnitte. Validierung in sechs anderen Städten. "
            "Quellen: [2] Mapillary, Fotos CC BY-SA 4.0 · [4] Sielemann et al., 2024")
daten = s

# ---------------------------------------------------------------- Labels
s = f.neue_folie("Jeder Testausschnitt von Hand geprüft",
    "Die Labels von Mapillary reichen nicht. Alle 651 Testausschnitte habe ich von Hand geprüft und 14 korrigiert. "
    "Bei 592 Ausschnitten kannte Mapillary das Hauptschild nicht, die sind KI-gestützt nachgelabelt: 558 hat der "
    "KI-Assistent Claude auf Kontaktbögen bestimmt, die letzten 34 hat Modell A vorgeschlagen. Sechs Zusatzzeichen hatten kaum echte Bilder. Dafür habe "
    "ich gezielt nach Fotos gesucht und rund 600 neue Ausschnitte erzeugt. Bei Nässe hat jetzt 77 Bilder statt "
    "keinem. Text und Zeitangabe sind in Deutschland auf Mapillary selten markiert; da kamen nur drei bis fünf zusammen.")
b = f.bild(s, f"{BILDER}/pruefwerkzeug.png", L, 1400000, w=6400000)
tab = f.tabelle(s, [("Echte Bilder", "vorher", "nachher"),
                    ("Bei Nässe", "0", "77"), ("Straßenbahn", "5", "32"), ("Umweltzone frei", "7", "31"),
                    ("Abschleppen", "0", "23"), ("Text", "0", "5"), ("Zeitangabe", "0", "3")],
                L + 6700000, 1400000, B - 6700000, 3200000, [1900000, 950000, B - 6700000 - 2850000], 16)
f.anim.append((s, [[b], [tab]]))
f.quelle(s, "Eigenes Prüfwerkzeug: eine Taste je Zusatzzeichen. 651 Testausschnitte geprüft, 14 korrigiert; "
            "rund 600 Ausschnitte für seltene Klassen nachgeladen. Fotos: [2] Mapillary, CC BY-SA 4.0")
labels = s

# ---------------------------------------------------------------- Training
s = f.neue_folie("Training: wenige echte Bilder gezielt nutzen",
    "Ein paar Entscheidungen machen den Unterschied. Synset hat rund zwanzigmal so viele Bilder wie die echten "
    "Ausschnitte, deshalb ziehe ich je Batch 30 Prozent echte. Pfeile, seltene Klassen und Schilder mit mehreren "
    "Zusatzzeichen kommen fünfmal so oft. Dazu kommen eigene synthetische Zusatzbilder mit 20 Prozent je Epoche, "
    "dazu gleich mehr. Im Zusatz-Kopf nutze ich Focal Loss, damit seltene Zeichen nicht untergehen. Das beste Modell "
    "wähle ich nach der Validierung in sechs anderen Städten, nie nach dem Test. Ein Lauf dauert auf einer T4 in "
    "Colab etwa 50 Minuten.")
tab = f.tabelle(s, [("Entscheidung", "Warum"),
                    ("Je Batch 30 % echte Ausschnitte", "Synset hat rund 20-mal so viele Bilder"),
                    ("Pfeile, seltene Klassen, Mehrfachschilder 5-mal so oft", "Wenige echte Beispiele"),
                    ("20 % je Epoche synthetische Zusatzbilder", "Für seltene Zusatzzeichen kaum echte Fotos"),
                    ("Focal Loss γ = 2 im Zusatz-Kopf [7]", "Seltene Zusatzzeichen gehen sonst unter"),
                    ("Label Smoothing 0,1, Dropout 0,3", "Nicht an Synset überanpassen"),
                    ("15 Epochen à 30.000 Bilder, Start mit ImageNet", "Etwa 50 Minuten auf einer T4 (Colab)"),
                    ("Auswahl nach Validierung in 6 anderen Städten", "Der Test bleibt unberührt")],
                L, 1450000, B, 4480000, [5600000, B - 5600000], 16)
f.anim.append((s, [[tab]]))
f.quelle(s, "Quellen: [6] K. He et al., IEEE CVPR 2016 · [7] T.-Y. Lin et al., IEEE ICCV 2017")
training = s

# ---------------------------------------------------------------- Ergebnis
s = f.neue_folie("93 % der Zielgruppen richtig",
    f"Modell A, bestes Modell aus Epoche {A['epoche']} von 15, gemessen nur auf den echten Testfotos aus Aachen, "
    "der Eifel und Köln. Das Hauptschild erkennt es fast immer, obwohl es dafür nur synthetische Bilder gesehen hat. "
    "Ob ein Zusatzschild da ist, ebenfalls. Bei 86 Prozent der Bilder stimmen alle Zusatzzeichen exakt, und bei "
    "93 Prozent der Schilder, deren Zusatzzeichen die Zielgruppe ändert, stimmt die Zielgruppe. Micro-F1 ist "
    "mit 0,91 hoch, Makro-F1 mit 0,70 niedriger: Das liegt an den seltenen Klassen, dazu gleich mehr. Gegenüber dem "
    "vorherigen Modell ohne synthetische Zusatzbilder steigt Makro-F1 von 0,64 auf 0,70; die Zielgruppe liegt mit "
    "93,4 statt 94,5 Prozent im Bereich der Streuung eines einzelnen Laufs.")
h = 3100000
b1 = f.bild(s, f"{BILDER}/beispiel_richtig.png", L, 1400000, h=h)
b2 = f.bild(s, f"{BILDER}/beispiel_falsch.png", L + B - int(h * 1147 / 640), 1400000, h=h)
t = f.text(s, L, 4750000, B, 900000,
           [f"Hauptschild {A['haupt']} · Zusatzschild {A['da']} · Zusatzzeichen exakt {A['exakt']} · "
            f"Zielgruppe {A['zielgruppe']}"], 20)
f.anim.append((s, [[t], [b1], [b2]]))
f.quelle(s, f"Modell A, Epoche {A['epoche']}, 650 echte Testausschnitte aus Aachen, Eifel und Köln; Zielgruppe "
            "bei 560 Schildern, deren Zusatzzeichen sie ändert. Fotos: [2] Mapillary, CC BY-SA 4.0")
ergebnis = s

# ---------------------------------------------------------------- Beispiele
s = f.neue_folie("Was das Modell sieht und was es übersieht",
    "Zwei echte Testfotos. Links erkennt das Modell Hauptschild und Pfeil richtig. Rechts stimmt das Hauptschild, "
    "aber den Doppelpfeil übersieht es, obwohl er klar zu sehen ist. Das ist der typische Fehler: Zusatzzeichen "
    "werden eher übersehen als verwechselt.")
bw = (B - 300000) // 2
b1 = f.bild(s, f"{BILDER}/beispiel_richtig.png", L, 1500000, w=bw)
b2 = f.bild(s, f"{BILDER}/beispiel_falsch.png", L + bw + 300000, 1500000, w=bw)
f.anim.append((s, [[b1], [b2]]))
f.quelle(s, "Echte Testfotos aus der Region Aachen/Köln. Quelle: [2] Mapillary, Fotos CC BY-SA 4.0")
beispiele = s

# ---------------------------------------------------------------- E1
s = f.neue_folie("E1: Reicht Synset für das Hauptschild?",
    "E1 prüft die Annahme hinter dem Ansatz: Reicht Synset für das Hauptschild? Ein Klassifikator nur auf Synset "
    "erkennt 92,4 Prozent der echten GTSRB-Testbilder, einer auf echten GTSRB-Bildern 99,4 Prozent. Der Abstand ist "
    "da, aber klein, und in die andere Richtung ist er größer: Das GTSRB-Modell schafft auf Synset nur 86 Prozent. "
    "Am meisten verliert Synset beim Fußgänger-Schild. Für das Hauptschild reicht synthetisch also weitgehend.")
cd = CategoryChartData()
cd.categories = ["Test: echte GTSRB-Fotos", "Test: Synset (synthetisch)"]
cd.add_series("trainiert auf Synset", E1["synset"])
cd.add_series("trainiert auf GTSRB (echt)", E1["gtsrb"])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Emu(L), Emu(1400000), Emu(6400000), Emu(4500000), cd)
ch = gf.chart
stil(ch)
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 1.0, 0.8
ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0%", False
ch.value_axis.has_major_gridlines = True
for i, ser in enumerate(ch.plots[0].series):
    ser.format.fill.solid()
    ser.format.fill.fore_color.theme_color = MSO_THEME_COLOR.ACCENT_1 if i == 0 else MSO_THEME_COLOR.TEXT_1
    ser.data_labels.show_value = True
    ser.data_labels.number_format, ser.data_labels.number_format_is_linked = "0.0%", False
    ser.data_labels.position = XL_LABEL_POSITION.OUTSIDE_END
t = f.text(s, L + 6700000, 1500000, B - 6700000, 4300000,
           ["Nur Synset: 92,4 % auf echten GTSRB-Fotos.",
            "Echte GTSRB-Bilder: 99,4 %.",
            "Für das Hauptschild reicht synthetisch weitgehend, für das Zusatzzeichen nicht."], 18)
f.anim.append((s, [[gf], [(t, 0, 1)], [(t, 2, 2)]]))
f.quelle(s, "Gleiche 43 Klassen, Achse beginnt bei 80 %. Quellen: [1] Stallkamp et al., 2012 · [4] Sielemann et al., 2024")
e1 = s

# ---------------------------------------------------------------- E4
s = f.neue_folie("Antwort: ab etwa 100 echten Bildern",
    "Das ist die Antwort auf die Forschungsfrage. Ich trainiere dasselbe Modell wie Modell A mit höchstens 25, 50, "
    "100, 150 oder allen echten Bildern je Zusatzzeichen. Ohne echte Bilder geht gar nichts. Von 25 auf 50 steigt die "
    "Zielgruppe von 87 auf 92 Prozent, bis 100 auf 94 Prozent, danach kommt nichts mehr dazu. Alle Stufen außer "
    "„alle“ habe ich mit drei Seeds wiederholt: Die Zielgruppe schwankt um höchstens gut einen Punkt, die Sprünge bis 100 sind also "
    "größer als der Zufall. „Alle“ liegt etwas tiefer, weil diese Läufe nur 8 Epochen haben und bei „alle“ über die "
    "Hälfte der Bilder kein Zusatzzeichen hat.")
cd = CategoryChartData()
cd.categories = E4_STUFEN
for name, (werte, _) in E4.items():
    cd.add_series(name, werte)
t = f.text(s, L, 1350000, B, 500000, "Ohne echte Bilder erkennt das Netz kein Zusatzzeichen. "
           "Bis 50 Bildern je Zusatzzeichen kommt das meiste dazu, ab 100 nichts mehr.")
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Emu(L), Emu(1900000), Emu(B), Emu(4100000), cd)
ch = gf.chart
stil(ch)
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 1.0, 0.75
ch.value_axis.major_unit = 0.05
ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0%", False
ch.value_axis.has_major_gridlines = True
ch.category_axis.has_title = True
ch.category_axis.axis_title.text_frame.text = "echte Trainingsbilder je Zusatzzeichen (höchstens)"
for i, (ser, (_, std)) in enumerate(zip(ch.plots[0].series, E4.values())):
    farbe = MSO_THEME_COLOR.ACCENT_1 if i == 0 else MSO_THEME_COLOR.TEXT_1
    ser.smooth = False
    ser.format.line.color.theme_color = farbe
    ser.format.line.width = Pt(2.5)
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.theme_color = farbe
    ser.data_labels.position = XL_LABEL_POSITION.ABOVE if i == 0 else XL_LABEL_POSITION.BELOW
    ser.data_labels.number_format, ser.data_labels.number_format_is_linked = "0%", False
    ser.data_labels.font.size = Pt(10)
    ser.data_labels.show_value = True
    fehlerbalken(ser, std)
f.anim.append((s, [[gf], [t]]))
f.quelle(s, "Mit Pfeil-Oversampling wie Modell A, 8 Epochen. Fehlerbalken: Std. über drei Seeds, „alle“ "
            "ein Lauf. Zielgruppe nur bei Schildern, deren Zusatzzeichen sie ändert. Achse ab 75 %.")
e4 = s

# ---------------------------------------------------------------- Analyse je Klasse
s = f.neue_folie("Seltene Klassen drücken Makro-F1",
    "Die Aufschlüsselung je Klasse zeigt, wo das Modell noch scheitert. Häufige Zusatzzeichen wie Rad frei oder PKW "
    "liegen nahe 1. Das gezielte Nachladen hat Makro-F1 von 0,54 auf 0,64 gehoben, synthetische Zusatzbilder "
    "zusammen mit häufigerem Ziehen seltener Klassen auf 0,70. Abschleppen wird jetzt meist erkannt, vorher hielt "
    "das Netz es für PKW frei. Text und Zeitangabe erkennt es weiterhin nicht, Straßenbahn kaum. Bei einem bis "
    "neun Testbildern je seltener Klasse ist jeder Wert nur eine Tendenz.")
werte = sorted(F1, key=lambda w: (w[2], w[1]))
cd = CategoryChartData()
cd.categories = [f"{n} ({t})" for n, t, _ in werte]
cd.add_series("F1 auf echten Testfotos", [w[2] for w in werte])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Emu(L), Emu(1350000), Emu(6600000), Emu(4650000), cd)
ch = gf.chart
ch.font.size = Pt(9)
ch.has_legend = False
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 1.0, 0.0
ch.value_axis.has_major_gridlines = True
ch.category_axis.reverse_order = True
ch.plots[0].gap_width = 40
ser = ch.plots[0].series[0]
for i, (name, _, _) in enumerate(werte):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.theme_color = MSO_THEME_COLOR.TEXT_1 if "Pfeil" in name else MSO_THEME_COLOR.ACCENT_1
t = f.text(s, L + 6900000, 1600000, B - 6900000, 2000000,
           ["Abschleppen: F1 von 0 auf 0,60", "Text, Zeitangabe: ohne Texterkennung 0"], 18)
f.anim.append((s, [[gf], [t]]))
f.quelle(s, "F1 je Zusatzzeichen auf den echten Testfotos. In Klammern: echte Trainingsbilder der Klasse.")
analyse = s

# ---------------------------------------------------------------- Was geholfen hat
s = f.neue_folie("Daten halfen, Feinjustieren nicht",
    "Nicht jede Idee hat funktioniert. Geholfen haben mehr und bessere Daten: das Nachlabeln der Hauptschilder, das "
    "gezielte Nachladen seltener Klassen, das häufigere Ziehen der Pfeilbilder und synthetische Zusatzbilder: "
    "Gegenüber dem gleichen Lauf ohne sie steigt die Zielgruppe von 91,4 auf 93,4 Prozent. Nicht geholfen hat eine eigene "
    "Schwelle je Klasse, die ich auf der Validierung gesucht habe: Auf dem Test fiel der exakte Zusatz von 86 auf 72 "
    "Prozent. Auch weniger Bilder ohne Zusatzzeichen brachten nichts Messbares.")
tab = f.tabelle(s, [("Maßnahme", "Wirkung auf dem Test"),
                    ("Hauptschilder nachlabeln", "620 statt 490 Bilder mit Label"),
                    ("Seltene Klassen nachladen", "Makro-F1 0,54 auf 0,64"),
                    ("Pfeilbilder 5-mal so oft", "16 statt 9 von 25 Pfeilen"),
                    ("Synthetische Zusatzbilder", "Makro-F1 0,64 auf 0,70"),
                    ("Eigene Schwelle je Klasse", "schlechter: exakt 86 auf 72 %"),
                    ("Weniger Bilder ohne Zusatz", "kein Unterschied")],
                L, 1450000, B, 3900000, [4800000, B - 4800000], 18)
f.anim.append((s, [[tab]]))
geholfen = s

# ---------------------------------------------------------------- Synthetische Zusatzbilder
s = f.neue_folie("Synthetisch ergänzt, ersetzt nicht",
    "Auf Hinweis der Professorin habe ich eigene synthetische Zusatzbilder erzeugt: ein Hauptschild aus Synset, "
    "darunter die amtliche Vorlage des Zusatzzeichens, auf einem echten Straßenhintergrund, mit Perspektive, Licht "
    "und Unschärfe. 18.600 Bilder für 26 Zusatzzeichen. Getestet habe ich drei Varianten mit je drei Seeds, auf acht "
    "Regionen, die ganz aus dem Training genommen wurden. Ohne echte Zusatzbilder fällt die Zielgruppe auf rund 50 "
    "Prozent: Piktogramme wie LKW oder Rad frei klappen, Pfeile, Zahlen und Text kaum, auch nach einer verbesserten "
    "Version des Generators. Als Ergänzung helfen sie: Zielgruppe 81 statt 78 Prozent, und die Ergebnisse streuen "
    "weniger. Zuletzt habe ich zwei Zusatzschilder übereinander erzeugt, weil Doppelschilder die größte Schwäche "
    "sind. Das brachte 27 statt 25 Prozent, innerhalb der Streuung.")
b = f.bild(s, f"{BILDER}/synthetische_beispiele.png", L, 1350000, w=B)
tab = f.tabelle(s, SYNTH, L, 3550000, B, 1600000, [3100000, 2400000, 2600000, B - 8100000], 18)
f.anim.append((s, [[b], [tab]]))
f.quelle(s, "507 Ausschnitte aus 8 zurückgehaltenen Regionen, 3 Seeds. Vorlagen: [9] Wikimedia Commons · "
            "Hauptschilder: [4] Synset")
synth = s

# ---------------------------------------------------------------- YOLO-Detektor
s = f.neue_folie("Der Detektor findet 98 % der Schildmasten",
    "Bisher muss man den Schildmast von Hand umrahmen. Deshalb habe ich einen Detektor ergänzt: YOLOv8n mit einer "
    "Klasse Schildmast. Die Trainingsdaten habe ich nicht von Hand gezeichnet, sondern aus vorhandenem Material gebaut: "
    "meine eigenen Ausschnitte plus die Schilderkennungen von Mapillary, zu Masten zusammengefasst. Das sind 3.128 Fotos "
    "mit rund 10.000 Masten, 50 Epochen auf einer T4 in Colab. Auf den 650 von Hand geprüften Testmasten findet er "
    "98 Prozent. Danach erkennt Modell A wie gewohnt. Die Zielgruppe stimmt dann in 87 statt 93 Prozent der Fälle, "
    "weil die Rahmen weniger genau sitzen als von Hand. Für die Demo reicht das, das Hauptergebnis bleibt mit Hand-Rahmen.")
b = f.bild(s, f"{BILDER}/yolo_szene.png", L, 1350000, h=4100000)
bw = int(4100000 * 1400 / 905)
tab = f.tabelle(s, [("", "Hand", "Detektor"),
                    ("Mast gefunden", "100 %", "97,7 %"),
                    ("Zusatz exakt", "85,5 %", "79,4 %"),
                    ("Zielgruppe", "93,4 %", "87,3 %")],
                L + bw + 250000, 1350000, B - bw - 250000, 1900000,
                [1600000, 850000, B - bw - 250000 - 2450000], 16)
f.anim.append((s, [[b], [tab]]))
f.quelle(s, "YOLOv8n [10], [11], trainiert auf 3.128 Fotos mit Masten aus eigenen Ausschnitten und Mapillary. "
            "Test: 650 Masten in 567 Fotos. Foto: [2] Mapillary, CC BY-SA 4.0")
yolo = s

# ---------------------------------------------------------------- Texterkennung
s = f.neue_folie("Texterkennung liest die Schrift mit",
    "Text- und Zeitschilder erkennt das Netz kaum, weil es davon nur eine Handvoll echter Bilder gibt. Deshalb gibt es "
    "eine zweite Stufe: Sieht Modell A ein Zusatzschild, ist aber bei der Art unsicher, liest EasyOCR den Ausschnitt. "
    "Der ganze Text wird dann nach den Mustern der amtlichen Zusatzzeichen zerlegt: „Lieferverkehr frei“ wird zur "
    "Ausnahme, „Mo bis Fr 7 bis 19 Uhr“ zur Bedingung, „800 m“ unter einem Gefahrzeichen zur Entfernung, alles andere "
    "erscheint wörtlich als Hinweis. Hier ein Testbild: gelesen wird „Anlleger“, eine Wortkorrektur mit dem Vokabular "
    "der Zusatzzeichen macht daraus „Anlieger“, und weil die Gruppe praktisch nur als „Anlieger frei“ vorkommt, sind "
    "Anlieger ausgenommen. Dazu kommt eine Regel: „Länge einer Strecke“ und „Entfernung“ stehen nie zusammen, das "
    "Netz sagte aber manchmal beide voraus. Auf dem Test wird kein richtiges Ergebnis schlechter; Zusatz exakt steigt "
    "von 85,8 auf 87,2 Prozent, bei den 38 Schildern mit Schrift sind 21 statt 12 richtig. Der Engpass ist das Lesen selbst: Kleine, ferne Schilder "
    "bleiben unlesbar.")
bh = 3900000
b = f.bild(s, f"{BILDER}/ocr_beispiel.png", L, 1400000, h=bh)
bw = int(bh * 606 / 518)
tab = f.tabelle(s, [("", "Modell A", "+ OCR, Regel"),
                    ("Zusatz exakt", "85,8 %", "87,2 %"),
                    ("Schilder mit Schrift", "12 / 38", "21 / 38"),
                    ("verschlechtert", "", "0")],
                L + bw + 300000, 1400000, B - bw - 300000, 1700000,
                [2300000, 1350000, B - bw - 300000 - 3650000], 16)
f.anim.append((s, [[b], [tab]]))
f.quelle(s, "EasyOCR [12], dann Regeln nach den amtlichen Zusatzzeichen; 650 Testausschnitte. "
            "Foto: [2] Mapillary, CC BY-SA 4.0")
ocr = s

# ---------------------------------------------------------------- Demonstrator
s = f.neue_folie("Live-Demo",
    "Jetzt live. Der Demonstrator ist eine eigene Web-App: ein FastAPI-Backend mit dem Modell und eine Oberfläche im "
    "Browser, alles lokal auf der CPU und ohne Internet. Ich lade ein Foto, umrahme den Schildmast mit der Maus, und das Modell gibt Hauptschild und Zusatzzeichen mit Wahrscheinlichkeit aus. Daraus leitet eine "
    "Tabelle nach StVO ab, für wen die Regel gilt und wer nicht betroffen ist. Grad-CAM zeigt, wohin das Netz "
    "schaut. Hier das Beispiel: Überholverbot mit LKW, Bus, Anhänger, also gilt es nicht für normale PKW. "
    "Statt selbst zu rahmen, kann ein YOLO-Detektor die Schildmasten im ganzen Foto finden; er findet 98 Prozent "
    "der Testmasten. Zum Schluss ein Grenzfall: Bei einer seltenen Zusatzschild-Form rät das Modell nicht, sondern "
    "meldet „unsicher“.")
bh = 4650000
bw = int(bh * 1500 / 950)
b = f.bild(s, f"{BILDER}/webapp.png", L + (B - bw) // 2, 1300000, h=bh)
f.anim.append((s, [[b]]))
f.quelle(s, "python scripts/demo/webapp.py · lokal auf der CPU · Grad-CAM [8] · Fotos: [2] Mapillary, CC BY-SA 4.0")
demo = s

# ---------------------------------------------------------------- Fazit
s = f.neue_folie("Fazit",
    "Zur Forschungsfrage: Ab etwa 100 echten Bildern je Zusatzzeichen leitet das Modell die Zielgruppe in rund 94 "
    "Prozent der Fälle richtig ab, mit 50 Bildern kommt man schon auf 92 Prozent. Das Hauptschild lernt es aus "
    "synthetischen Bildern. Die Grenzen: Seltene Klassen haben nur ein bis neun Testbilder, Modell A ist ein "
    "einzelner Lauf, und das Training nutzt Mapillary-Labels, die ich nur zum Teil geprüft habe. Hängen mehrere "
    "Zusatzschilder untereinander, findet das Modell meist nur eins: eins der 19 Testbilder ist exakt. Getestet ist nur "
    "in Nordrhein-Westfalen. Synthetische Zusatzbilder ergänzen echte Fotos, ersetzen sie aber nicht. Ein erster YOLO-Detektor findet 98 Prozent der "
    "Testmasten im ganzen Foto; mit ihm stimmt die Zielgruppe in 87 statt 93 Prozent der Fälle, weil die Rahmen "
    "weniger genau sitzen. Als Nächstes würde ich mehr echte Bilder seltener Klassen sammeln und den Detektor "
    "genauer machen.")
w = (B - 600000) // 2
k1 = [f.kopf(s, L, 1450000, w, 450000, "Ergebnis"),
      f.text(s, L, 2000000, w, 3600000,
             ["Ab etwa 100 echten Bildern je Zusatzzeichen: Zielgruppe 94 %",
              "Hauptschild aus synthetischen Bildern: 98 %",
              "Synthetische Zusatzbilder: Makro-F1 0,64 auf 0,70",
              "Detektor findet 98 % der Masten",
              "Texterkennung: 21 statt 12 von 38 Schrift-Schildern"], 20)]
k2 = [f.kopf(s, L + w + 600000, 1450000, w, 450000, "Grenzen"),
      f.text(s, L + w + 600000, 2000000, w, 3600000,
             ["Seltene Klassen: 1 bis 9 Testbilder",
              "Doppelschilder: 1 von 19 exakt",
              "Schrift nur auf großen Schildern lesbar",
              "Nur in NRW getestet"], 20)]
f.anim.append((s, [k1, k2]))
fazit = s

f.ordnen([titel, ansatz, labels, ergebnis, analyse, geholfen, synth, yolo, ocr, demo, fazit, quellen, dank],
         weglassen=[daten_alt, problem, frage, verwandt, daten, training, beispiele, e1, e4])
print("ok", f.speichern(OUT), "Folien ->", OUT)
