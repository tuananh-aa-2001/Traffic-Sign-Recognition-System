# Mögliche Fragen zur Zwischenpräsentation (15.12.2026)

Gesammelt aus der Vorbereitung. Zahlen aus `multitask_ergebnisse/multitask_selten/ergebnis.json` und `docs/bericht.md`.

## Frage und Ansatz (Folie 3)

**Was passiert, wenn einem Bild ein Label fehlt?**
Der Fehler dieses Ausgangs wird für das Bild auf null gesetzt („maskiert“). Ein Synset-Bild trainiert so nur das Hauptschild, ein echtes Foto ohne Hauptschild-Label nur die Zusatzzeichen. So lernt ein Netz aus beiden Datenquellen.

**Warum ist die Frage auf der Folie kürzer als im Bericht?**
Im Bericht steht die genaue Fassung: Ab wie vielen echten Bildern je Zusatzzeichen erkennt ein mit synthetischen Daten trainiertes Multi-Task-Modell Zusatzzeichen auf echten Fotos so gut, dass sich die betroffene Zielgruppe ableiten lässt? Auf der Folie zeigt das Diagramm den Rest.

**Kennt das Modell alle Regeln der StVO?**
Nein. Die Regel-Tabelle (`src/utils/zielgruppen.py`) hat genau einen Eintrag je Zusatzzeichen, das das Modell erkennt, also 27. Jeder Eintrag sagt nur, wie das Zusatzzeichen wirkt: „nur für“ (z. B. LKW, Bus, Anhänger), „ausgenommen“ (z. B. Rad frei), „Bedingung“ (z. B. bei Nässe) oder „nur Hinweis“ (z. B. Pfeile). Andere Regeln der StVO wie Vorfahrt oder Geschwindigkeiten kommen nicht vor. Die Zeichennummern stammen aus der Bildtafel der Verkehrszeichen (Wikipedia), nicht direkt aus dem Gesetzestext.

## Daten (Folie 4)

**Woher kommen Test- und Trainingsdaten?**
Echte Straßenfotos von Mapillary. Test: 651 Ausschnitte aus Aachen, Eifel und Köln. Diese Orte kommen im Training nie vor. Training und Validierung: 3.921 + 717 = 4.638 Ausschnitte aus dem übrigen Deutschland.

**Warum fehlten Hauptschild-Labels, und wer hat sie ergänzt?**
Das Hauptschild ist auf jedem Bild zu sehen, es fehlte nur sein Name (das Label). Am Bild selbst wurde nichts verändert. Bei 592 Ausschnitten kannte Mapillary das Hauptschild nicht, meist weil es dafür keine Mapillary-Klasse gibt. Der Ablauf war:
1. Ein KI-Assistent hat sich 558 Ausschnitte auf Kontaktbögen angesehen und das Hauptschild eingetragen (420 Training, 138 Test).
2. Danach wurde das Modell trainiert.
3. Für die letzten 34 Trainingsbilder hat das fertige Modell das Hauptschild vorgeschlagen, nur ab 80 % Sicherheit.

**Warum hat das Modell nicht alle gelabelt?**
- Am Anfang gab es das Modell noch nicht.
- Im Test darf es nicht labeln, sonst wird es an seinen eigenen Antworten gemessen. Das ist wie ein Schüler, der seine Musterlösung selbst schreibt.
- Bei der 80-%-Schwelle übernimmt es nur etwa 91 % der Bilder, davon stimmen 96,8 % mit den Labels des Assistenten überein.

**Wurden die Labels von Hand geprüft?**
Die Zusatzzeichen im Test: ja, alle 651 im Prüfwerkzeug, 14 korrigiert. Die 138 ergänzten Hauptschild-Labels im Test: nein. Eine Stichprobe von Hand steht noch aus.

**Reichen synthetische Bilder für das Hauptschild?**
Weitgehend: Ein Netz, das nur mit Synset trainiert wurde, erkennt 92,4 % der echten GTSRB-Fotos. Mit echten GTSRB-Bildern trainiert sind es 99,4 %. Für Zusatzzeichen reicht Synset nicht, es hat dafür keine Labels.

## Ergebnis (Folie 5)

**Was bedeuten die vier Zahlen?**
- **Hauptschild richtig: 98,2 %** (620 Testbilder mit Label).
- **Zusatzschild erkannt: 99,7 %**, also ob überhaupt eins da ist.
- **Alle Zusatzzeichen richtig: 86,2 %.** Das ist das strengste Maß: keins fehlt, keins zu viel.
- **Zielgruppe richtig: 94,5 %.** Gezählt nur bei Schildern, deren Zusatzzeichen die Zielgruppe ändert. Das ist die Zahl für die Forschungsfrage.

**Welches Modell ist das?**
Ein ResNet-18 mit drei Köpfen: Hauptschild, „Zusatzschild vorhanden?“ und welche Zusatzzeichen. Trainiert 15 Epochen mit Synset und echten Fotos. Pfeil-Zusatzzeichen werden im Training 5× so oft gezeigt. Im Projekt heißt es „Modell A“, der Name ist historisch.

**Was zeigen die zwei Bilder?**
Je ein echtes Testbeispiel. Links ist alles richtig erkannt. Rechts ist das Label „Pfeile beidseitig“, das Modell gibt aber keinen Pfeil aus.

**Warum gibt das Modell rechts keinen Pfeil aus?**
Es hat das Zusatzschild gesehen („Zusatzschild vorhanden?“ 98 %), war sich beim Zeichen aber unsicher: Pfeil rechts 32 %, Pfeile beidseitig 28 %. Beides liegt unter der Schwelle von 50 %, also wird kein Zusatzzeichen ausgegeben. Der Ausschnitt ist nur 96 × 91 Pixel groß, die beiden Pfeilarten sind darin kaum zu unterscheiden. Die Zielgruppe stimmt trotzdem, weil ein Pfeil nur ein Hinweis ist. Der Fehler zählt nur bei „alle Zusatzzeichen richtig“.

## Lernkurve (Folie 6)

**Wie wurde die Lernkurve gemessen?**
Dasselbe Modell, aber mit höchstens 25, 50, 100, 150 oder allen echten Bildern je Zusatzzeichen. Ab etwa 100 Bildern kommt nichts mehr dazu: 87 → 92 → 95 % Zielgruppe.

**Ist der Anstieg Zufall?**
Nein. Jede Stufe bis 150 wurde dreimal mit anderem Zufall (Seed) trainiert. Die Werte schwanken um höchstens etwa einen Punkt, die Sprünge sind größer.

**Warum liegt „alle“ tiefer (92 %) als das Modell auf Folie 5 (94,5 %)?**
Die Läufe für die Kurve hatten nur 8 Epochen, das Modell auf Folie 5 hatte 15. Bei „alle“ hat über die Hälfte der Bilder kein Zusatzzeichen, deshalb sieht das Netz in 8 Epochen weniger Zusatzzeichen. Mit 15 Epochen kommt dasselbe Modell auf 94,5 %.

**Was ist eine Epoche?**
Ein Trainingsdurchgang. Bei uns sind das 30.000 zufällig gezogene Bilder aus Synset und echten Fotos.

**Warum nur 8 Epochen für die Kurve?**
Wegen der Rechenzeit: Die Kurve braucht 13 Trainingsläufe (Stufen 25, 50, 100 und 150 je dreimal, dazu einmal „alle“; der Punkt „nur Synset“ stammt aus einem früheren Lauf). Mit 15 Epochen hätte das auf Colab fast doppelt so lange gedauert. Für den Vergleich der Stufen untereinander reicht es, weil alle Stufen gleich lange trainiert werden.

**Warum mit Pfeil-Oversampling?**
Damit die Kurve genau das Modell misst, das auf Folie 5 gezeigt wird. Eine frühere Kurve ohne Oversampling kommt zur gleichen Aussage: Knick bei etwa 50 Bildern, 93,7 % bei 50 und 95,1 % bei 150.

## Analyse je Klasse (Folie 7)

**Wie wird F1 berechnet?**
Für jedes Zusatzzeichen:
- **Precision P:** Von allen Vorhersagen „X“, wie viele stimmen?
- **Recall R:** Von allen echten X, wie viele werden gefunden?
- **F1** = 2·P·R / (P + R). Das ist 1, wenn immer richtig, und 0, wenn nie gefunden.

**Makro- und Micro-F1?**
- **Makro-F1 = 0,64:** Durchschnitt der 22 Klassen-F1, jede Klasse zählt gleich.
- **Micro-F1 = 0,91:** alle Treffer und Fehler über alle Bilder zusammengezählt. Häufige Klassen dominieren.
- **Ohne die fünf Nullklassen:** Makro-F1 = 0,83.
- **Früheres Modell, vor dem Nachladen seltener Klassen:** Makro-F1 = 0,54.

**Warum haben fünf Klassen F1 = 0?**
Die Gründe sind verschieden:
- **Zeitangabe und Text:** nur 3–5 Trainingsbilder.
- **Abschleppen:** Das Modell verwechselt es mit „PKW frei“, weil ein Auto auf dem Schild ist.
- **„andere“:** eine Sammelklasse aus ganz unterschiedlichen Schildern.
- **Umweltzone frei:** nur 1 Testbild, ein Fehler reicht für 0.

**Warum hat Umweltzone 31 Trainingsbilder, aber nur 1 Testbild?**
Der Test ist nach Region festgelegt, nicht nach Klassen. In Aachen, Eifel und Köln fand sich nur ein markiertes Schild. Für das Training wurde in ganz Deutschland gezielt nachgeladen, für den Test noch nicht. Das ist für die Zeit nach dem 15.12. geplant.

**Warum lädt man nicht einfach mehr Fotos für Abschleppen, Text und Zeitangabe?**
Die Fotos sind da, aber das Ausschneideskript findet meist kein Hauptschild über dem Zusatzschild und überspringt sie. Mehr Beispiele gibt es nur, wenn man sie von Hand ausschneidet.

## Was geholfen hat (Folie 8)

**Warum hat Oversampling bei Pfeilen geholfen, bei seltenen Klassen aber geschadet?**
- **Pfeile 5× so oft gezeigt:** 16 statt 9 der 25 Test-Pfeile erkannt.
- **Seltene Klassen 5× so oft gezeigt:** Zielgruppe 94,5 → 91,4 %, verglichen mit dem Modell von Folie 5 (je ein Lauf).
- **Grund:** Von seltenen Klassen gibt es nur wenige verschiedene Fotos. Sieht das Netz dieselben immer wieder, lernt es sie auswendig. Bei Pfeilen gab es genug verschiedene Fotos.

**Was ist eine Schwelle?**
Das Modell gibt zu jedem Schild eine Wahrscheinlichkeit von 0 bis 100 % aus. Die Schwelle ist die Grenze: Liegt der Wert darüber, gilt die Antwort, sonst nicht. Sie kommt in drei Bedeutungen vor:
- **80 % beim Hauptschild-Nachlabeln:** Gedankenexperiment, ob das Modell fehlende Hauptschilder selbst labeln könnte. Nur Antworten über 80 % Sicherheit gelten. Dann übernimmt es etwa 91 % der Bilder, davon stimmen 96,8 % mit den Labels des KI-Assistenten überein.
- **50 % bei den Zusatzzeichen:** Das Modell prüft jedes der 22 Zusatzzeichen einzeln. Ab 50 % gilt es als „vorhanden“. Liegt der Wert knapp darunter (40–50 %), meldet die Web-App „unsicher“.
- **Eigene Schwelle je Zusatzzeichen:** Statt überall 50 % bekommt jede Klasse ihre eigene Grenze, z. B. 30 % für „Krafträder“ und 70 % für „Text“.

**Warum keine eigene Schwelle je Zusatzzeichen?**
Sie hat „alle Zusatzzeichen richtig“ von 86 auf 72 % verschlechtert. Vermutlich wurden die Grenzen bei seltenen Klassen an zu wenigen Bildern bestimmt und passten nicht auf die Testfotos. Deshalb bleibt es bei 50 % für alle.

## Demonstrator (Folie 9)

**Was ist Grad-CAM?**
Ein Wärmebild, das zeigt, auf welche Bildbereiche das Modell für seine Entscheidung geachtet hat (Selvaraju et al., 2017). So sieht man, ob es auf das Zusatzschild schaut oder auf den Hintergrund.

**Warum meldet die Web-App oft „unsicher“?**
Auf den 477 Testbeispielen nur bei 42 (9 %): 11-mal ist das Hauptschild unter 50 % sicher, 31-mal liegt ein Zusatzzeichen knapp unter der Schwelle (40–50 %). Bei eigenen Fotos oder lockerem Rahmen kommt es öfter vor. Die App nennt jetzt den Grund. Senken lässt sich die Zahl nur durch ein besseres Modell, nicht durch andere Schwellen.

**Kann man auch in anderen Regionen testen?**
Ja, mit einer Region, die nicht im Training liegt, zum Beispiel Koblenz, Passau oder Schwerin. Das wäre ein zweiter Testsatz neben dem bisherigen. Der Aufwand liegt im Prüfen der neuen Labels.
