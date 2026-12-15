from pptx.oxml.ns import qn
import copy
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.util import Emu, Pt

SRC = "praesentationen/01_einstiegspraesentation.pptx"
OUT = "praesentationen/02_zwischenpraesentation.pptx"
p = Presentation(SRC)
S = list(p.slides)
vorlage = S[3]                       # Datenfolie: Karte, Kopf, Text, Fußzeile, Quellenzeile
el = {sh.name: sh._element for sh in vorlage.shapes}
LAYOUT = vorlage.slide_layout


def ersetze(shape, alt, neu):
    for para in shape.text_frame.paragraphs:
        for r in para.runs:
            if alt in r.text:
                r.text = r.text.replace(alt, neu)


# Titel- und Schlussfolie
for sh in S[0].shapes:
    if sh.has_text_frame:
        ersetze(sh, "Einstiegspräsentation", "Zwischenpräsentation")
        ersetze(sh, "24.11.2026", "15.12.2026")
for sh in S[6].shapes:
    if sh.has_text_frame:
        ersetze(sh, "Einstiegspräsentation", "Zwischenpräsentation")
S[0].notes_slide.notes_text_frame.text = (
    "Zwischenstand meines Projekts: Erkennung von Hauptschild und Zusatzzeichen mit einem Multi-Task-Netz. "
    "Kurz zur Erinnerung Frage und Ansatz, dann die Ergebnisse: das Modell, die Lernkurve als Antwort auf die "
    "Forschungsfrage, eine Analyse je Klasse und was ich gegen die Risiken getan habe.")


def neue_folie(titel, notiz):
    s = p.slides.add_slide(LAYOUT)
    s.shapes.title.text = titel
    for name in ("Fußzeilenplatzhalter 1", "Foliennummernplatzhalter 2"):
        e = copy.deepcopy(el[name])
        e.xpath("./*[1]/p:cNvPr")[0].set("id", str(s.shapes._next_shape_id))
        s.shapes._spTree.append(e)
    s.notes_slide.notes_text_frame.text = notiz
    return s


def kopie(s, name, x, y, w, h, text=None, groesse=None, fett=None):
    e = copy.deepcopy(el[name])
    e.xpath("./*[1]/p:cNvPr")[0].set("id", str(s.shapes._next_shape_id))   # eigene ID je Kopie (Animationen)
    s.shapes._spTree.append(e)
    sh = s.shapes[-1]
    sh.left, sh.top, sh.width, sh.height = Emu(x), Emu(y), Emu(w), Emu(h)
    if text is not None:
        tf = sh.text_frame
        zeilen = text if isinstance(text, list) else [text]
        p0 = tf.paragraphs[0]
        for extra in tf.paragraphs[1:]:
            extra._p.getparent().remove(extra._p)
        r0 = p0.runs[0]
        for extra in p0.runs[1:]:
            extra._r.getparent().remove(extra._r)
        r0.text = zeilen[0]
        for z in zeilen[1:]:
            np_ = copy.deepcopy(p0._p)
            tf._txBody.append(np_)
            tf.paragraphs[-1].runs[0].text = z
        for para in tf.paragraphs:
            for r in para.runs:
                if groesse:
                    r.font.size = Pt(groesse)
                if fett is not None:
                    r.font.bold = fett
    return sh


def karte(s, x, y, w, h, kopf, text, groesse=14):
    return [kopie(s, "Karte Synset", x, y, w, h),
            kopie(s, "Kopf Synset", x + 228600, y + 152400, w - 457200, 369332, kopf),
            kopie(s, "Text Synset", x + 228600, y + 560000, w - 457200, h - 700000, text, groesse)]


def zahl(s, x, y, w, wert, label):
    kopie(s, "Karte Synset", x, y, w, 1500000)
    kopie(s, "Kopf Synset", x + 150000, y + 150000, w - 300000, 700000, wert, 36)
    kopie(s, "Text Synset", x + 150000, y + 880000, w - 300000, 550000, label, 13)


def quelle(s, text):
    kopie(s, "Quellen Folie", 825500, 6070600, 10350500, 369332, text)


def text(s, x, y, w, h, zeilen, groesse=18):
    return kopie(s, "Text Synset", x, y, w, h, zeilen, groesse)


def bild(s, pfad, x, y, w):
    return s.shapes.add_picture(pfad, Emu(x), Emu(y), width=Emu(w))


def marke(s, inhalt, x, y, w, farbe):
    """Fette farbige Zeile über einem Beispielbild (richtig/falsch)."""
    from pptx.dml.color import RGBColor
    tb = s.shapes.add_textbox(Emu(x), Emu(y), Emu(w), Emu(400000))
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = inhalt
    r.font.size, r.font.bold, r.font.color.rgb = Pt(20), True, RGBColor.from_string(farbe)
    return tb


def tabelle(s, zeilen, x, y, w, h, breiten, groesse=16):
    rahmen = s.shapes.add_table(len(zeilen), len(zeilen[0]), Emu(x), Emu(y), Emu(w), Emu(h))
    tb = rahmen.table
    for c, b in enumerate(breiten):
        tb.columns[c].width = Emu(b)
    for r, z in enumerate(zeilen):
        for c, t in enumerate(z):
            cell = tb.cell(r, c)
            cell.text = t
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(groesse)
                    run.font.bold = r == 0
    return rahmen


ANIM = []   # (Folie, Klickgruppen); Ziel = Form oder (Form, erster Absatz, letzter Absatz)


def animiere(folie, gruppen):
    """Effekt "Erscheinen" (presetID 1) auf Klick, wie in den Folien aus der Einstiegspräsentation.
    Jede Gruppe ist ein Klick; alle Ziele einer Gruppe erscheinen gemeinsam."""
    from lxml import etree
    P = "http://schemas.openxmlformats.org/presentationml/2006/main"
    n = [2]

    def nid():
        n[0] += 1
        return n[0]

    def ziel(z):
        if isinstance(z, tuple):
            form, st, end = z
            return f'<p:spTgt spid="{form.shape_id}"><p:txEl><p:pRg st="{st}" end="{end}"/></p:txEl></p:spTgt>'
        return f'<p:spTgt spid="{z.shape_id}"/>'

    klicks, bld = [], []
    for gruppe in gruppen:
        effekte = []
        for k, z in enumerate(gruppe):
            art = "clickEffect" if k == 0 else "withEffect"
            effekte.append(
                f'<p:par><p:cTn id="{nid()}" presetID="1" presetClass="entr" presetSubtype="0" fill="hold" '
                f'grpId="0" nodeType="{art}"><p:stCondLst><p:cond delay="0"/></p:stCondLst><p:childTnLst>'
                f'<p:set><p:cBhvr><p:cTn id="{nid()}" dur="1" fill="hold"><p:stCondLst><p:cond delay="0"/>'
                f'</p:stCondLst></p:cTn><p:tgtEl>{ziel(z)}</p:tgtEl><p:attrNameLst><p:attrName>style.visibility'
                f'</p:attrName></p:attrNameLst></p:cBhvr><p:to><p:strVal val="visible"/></p:to></p:set>'
                f'</p:childTnLst></p:cTn></p:par>')
            form = z[0] if isinstance(z, tuple) else z
            if form.shape_type == 6 or form.has_chart or form.has_table:          # Grafikrahmen
                bld.append(f'<p:bldGraphic spid="{form.shape_id}" grpId="0"><p:bldAsOne/></p:bldGraphic>')
            elif not isinstance(z, tuple) and form.shape_type != 13:              # Textfeld/Form, kein Bild
                bld.append(f'<p:bldP spid="{form.shape_id}" grpId="0"/>')
        a, b = nid(), nid()
        klicks.append(f'<p:par><p:cTn id="{a}" fill="hold"><p:stCondLst><p:cond delay="indefinite"/></p:stCondLst>'
                      f'<p:childTnLst><p:par><p:cTn id="{b}" fill="hold"><p:stCondLst><p:cond delay="0"/>'
                      f'</p:stCondLst><p:childTnLst>{"".join(effekte)}</p:childTnLst></p:cTn></p:par>'
                      f'</p:childTnLst></p:cTn></p:par>')
    xml = (f'<p:timing xmlns:p="{P}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" nodeType="tmRoot">'
           f'<p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" nodeType="mainSeq">'
           f'<p:childTnLst>{"".join(klicks)}</p:childTnLst></p:cTn><p:prevCondLst><p:cond evt="onPrev" delay="0">'
           f'<p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst><p:cond evt="onNext" delay="0">'
           f'<p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq></p:childTnLst></p:cTn></p:par>'
           f'</p:tnLst>{"<p:bldLst>" + "".join(dict.fromkeys(bld)) + "</p:bldLst>" if bld else ""}</p:timing>')
    sld = folie._element
    alt = sld.find(f"{{{P}}}timing")
    if alt is not None:
        sld.remove(alt)
    nach = sld.find(f"{{{P}}}clrMapOvr")
    nach.addnext(etree.fromstring(xml))


def stil(chart):
    chart.font.size = Pt(12)
    chart.has_legend = True
    chart.legend.position = XL_LEGEND_POSITION.BOTTOM
    chart.legend.include_in_layout = False



# Standardabweichung über 3 Seeds (25, 50, 100, 150; „alle“ ein Lauf -> 0)
STD = [(0.013, 0.007, 0.004, 0.004, 0), (0.011, 0.009, 0.017, 0.005, 0)]   # multitask_ergebnisse/e4_pfeile*, drei Seeds


def fehlerbalken(ser, werte):
    """Fehlerbalken ± werte als natives c:errBars (python-pptx kann das nicht direkt)."""
    from lxml import etree
    C = "http://schemas.openxmlformats.org/drawingml/2006/chart"
    A = "http://schemas.openxmlformats.org/drawingml/2006/main"
    lit = "".join(f'<c:pt idx="{k}"><c:v>{v}</c:v></c:pt>' for k, v in enumerate(werte))
    num = f'<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(werte)}"/>{lit}</c:numLit>'
    xml = (f'<c:errBars xmlns:c="{C}" xmlns:a="{A}"><c:errDir val="y"/><c:errBarType val="both"/>'
           f'<c:errValType val="cust"/><c:noEndCap val="0"/><c:plus>{num}</c:plus><c:minus>{num}</c:minus>'
           f'<c:spPr><a:ln w="19050"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill></a:ln></c:spPr></c:errBars>')
    e = etree.fromstring(xml)
    sx = ser._element
    nach = sx.find(f"{{{C}}}cat")          # Schema: errBars steht vor c:cat
    nach.addprevious(e)


L, B = 825500, 10541000   # linker Rand, Inhaltsbreite

# 0) Inhalt (wird beim Ordnen hinter die Titelfolie gesetzt)
s = neue_folie("Inhalt",
    "Kurz zum Ablauf: Zuerst meine Frage und der Ansatz, dann die Daten und das Ergebnis auf echten Testfotos. "
    "Danach die Antwort auf die Forschungsfrage, die Schwachstellen und was dagegen geholfen hat. "
    "Zum Schluss, was bis zum Abschluss noch kommt.")
for k, punkt in enumerate(["Frage und Ansatz", "Daten: echte Testfotos aus fremden Regionen",
                           "Ergebnis auf echten Testfotos", "Antwort auf die Forschungsfrage: die Lernkurve",
                           "Schwachstellen und was geholfen hat", "Bis zum Abschluss"]):
    y = 1500000 + k * 720000
    kopie(s, "Kopf Synset", L, y + 40000, 560000, 500000, str(k + 1), 22)
    text(s, L + 760000, y + 40000, 8000000, 500000, punkt, 22)
INHALT = s

# 1) Daten aufbereitet
BILDER = "praesentationen/bilder"     # scripts/auswertung/folienbilder.py
s = neue_folie("Echte Testfotos aus fremden Regionen",
    "Die echten Daten sind jetzt fertig. Getestet wird nur mit 651 Fotos aus Aachen, der Eifel und Köln. Diese Orte kommen im Training nie vor. Trainiert wird mit gut 4600 Ausschnitten aus dem übrigen Deutschland. Die Zusatzzeichen im Test habe ich alle selbst geprüft, mit dem Werkzeug rechts: oben der Ausschnitt, darunter das ganze Foto, daneben der Vorschlag von Mapillary, den ich mit einer Taste bestätige oder korrigiere. Bei einem Teil der Bilder hatte Mapillary das Hauptschild nicht benannt. Den Namen hat ein KI-Assistent nachgetragen. Für das Hauptschild reichen synthetische Bilder: Ein Netz, das nur Synset gesehen hat, erkennt 92 Prozent der echten GTSRB-Fotos.")
t = text(s, L, 1400000, 4400000, 2300000,
     ["651 Testbilder: Aachen, Eifel, Köln",
      "4.638 Trainings- und Validierungsausschnitte aus den anderen Regionen",
      "Zusatzzeichen im Test von Hand geprüft",
      "Fehlende Hauptschild-Namen per KI nachgetragen",
      "Hauptschild mit Synset trainiert: 92,4 % auf echten GTSRB-Fotos"], 18)
w_tool = B - 4700000
tool = bild(s, f"{BILDER}/pruefwerkzeug.png", L + 4700000, 1400000, w_tool)
b = bild(s, f"{BILDER}/ausschnitte.png", L + 12700, 4794478, 4400000)
ANIM.append((s, [[(t, 0, 2)], [tool], [(t, 3, 4)], [b]]))
quelle(s, "Rechts: mein Prüfwerkzeug. "
          "Quellen: [2] Mapillary, Fotos CC BY-SA 4.0 · [1] J. Stallkamp et al., 2012 (GTSRB) · "
          "[6] A. Sielemann et al., IEEE ITSC 2024")

# 2) Ergebnis des Modells
s = neue_folie("Ergebnis auf Testfotos",
    "Das ist unser Multi-Task-Modell, gemessen nur auf den echten Testfotos. Das Hauptschild erkennt es fast immer, ob ein Zusatzschild da ist ebenfalls. Bei 86 Prozent der Bilder stimmen alle Zusatzzeichen exakt, und bei 95 Prozent der Schilder, bei denen das Zusatzzeichen die Zielgruppe ändert, stimmt die Zielgruppe.\n\nUnten zwei echte Testfotos. Links ist alles richtig: Bahnübergang mit Pfeil rechts. Rechts erkennt das Modell das Hauptschild und auch, dass ein Zusatzschild da ist. Welcher Pfeil darauf ist, weiß es aber nicht sicher: Pfeil rechts nur 32 Prozent, das liegt unter der Grenze von 50 Prozent. Deshalb gibt es keinen Pfeil aus. Der Ausschnitt ist nur etwa 90 Pixel groß, die Pfeile sind darin kaum zu unterscheiden. Die Zielgruppe stimmt trotzdem, weil ein Pfeil nur ein Hinweis ist und nicht ändert, für wen das Schild gilt.")
tab = tabelle(s, [("Hauptschild richtig?", "Zusatzschild erkannt?", "alle Zusatzzeichen richtig?", "Zielgruppe richtig?"),
            ("98,2 %", "99,7 %", "86,2 %", "94,5 %")], L, 1400000, B, 800000, [B // 4] * 4, 18)
bw = (B - 300000) // 2
iw = 4370000                             # Bildbreite: Bilder enden über der Fußnote, Platz für Marken darüber
b1 = bild(s, f"{BILDER}/beispiel_richtig.png", L, 2950000, iw)
b2 = bild(s, f"{BILDER}/beispiel_falsch.png", L + bw + 300000, 2950000, iw)
m1 = marke(s, "✓ richtig erkannt", L, 2500000, bw, "1F8A4C")
m2 = marke(s, "✗ Pfeil unsicher", L + bw + 300000, 2500000, bw, "C0392B")
ANIM.append((s, [[tab], [m1, b1], [m2, b2]]))
quelle(s, "Hauptschild: 620 Testbilder mit Label. Zielgruppe gezählt bei Schildern, deren Zusatzzeichen sie ändert. "
          "Quellen: [2] Mapillary · [3] K. He et al., IEEE CVPR 2016")

# 3) Lernkurve
s = neue_folie("Antwort: ab etwa 100 echten Bildern",
    "Das ist die Antwort auf die Forschungsfrage. Ich trainiere dasselbe Modell wie auf der Folie davor, mit höchstens 25, 50, 100, 150 oder allen echten Bildern je Zusatzzeichen. Ohne echte Bilder geht gar nichts: Synset allein kennt die Zusatzzeichen nicht. Von 25 auf 50 Bilder steigt die Zielgruppe von 87 auf 92 Prozent, bis 100 auf fast 95 Prozent, danach kommt nichts mehr dazu. Jede Stufe bis 150 habe ich dreimal mit anderem Zufall trainiert. Die Ergebnisse schwanken nur um etwa einen Punkt, die Sprünge bis 100 Bilder sind also echt. Der letzte Punkt „alle“ liegt etwas tiefer. Das liegt am kürzeren Training: Für die Kurve habe ich jedes Modell nur 8 Runden trainiert, um Zeit zu sparen. Das Modell von Folie 5 hatte 15 Runden und kommt mit allen Bildern auf 94,5 Prozent.")
cd = CategoryChartData()
cd.categories = ["25", "50", "100", "150", "alle"]
cd.add_series("Zielgruppe richtig", (0.874, 0.918, 0.946, 0.942, 0.923))
cd.add_series("Zusatzzeichen exakt", (0.803, 0.847, 0.878, 0.867, 0.836))
t = text(s, L, 1350000, B, 500000, "Ohne echte Bilder erkennt das Netz kein Zusatzzeichen. "
     "Bis 50 Bildern je Zusatzzeichen kommt das meiste dazu, ab 100 nichts mehr.")
gf = s.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Emu(L), Emu(1900000), Emu(B), Emu(4100000), cd)
ANIM.append((s, [[gf], [t]]))
ch = gf.chart
stil(ch)
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 1.0, 0.75
ch.value_axis.major_unit = 0.05
ch.value_axis.tick_labels.number_format, ch.value_axis.tick_labels.number_format_is_linked = "0%", False
ch.value_axis.has_major_gridlines = True
ch.category_axis.has_title = True
ch.category_axis.axis_title.text_frame.text = "echte Trainingsbilder je Zusatzzeichen (höchstens)"
for i, ser in enumerate(ch.plots[0].series):
    ser.smooth = False
    ser.format.line.color.theme_color = MSO_THEME_COLOR.ACCENT_1 if i == 0 else MSO_THEME_COLOR.TEXT_1
    ser.format.line.width = Pt(2.5)
    ser.marker.format.fill.solid()
    ser.marker.format.fill.fore_color.theme_color = MSO_THEME_COLOR.ACCENT_1 if i == 0 else MSO_THEME_COLOR.TEXT_1
    ser.data_labels.position = XL_LABEL_POSITION.ABOVE if i == 0 else XL_LABEL_POSITION.BELOW
    ser.data_labels.number_format, ser.data_labels.number_format_is_linked = "0%", False
    ser.data_labels.font.size = Pt(10)
    ser.data_labels.show_value = True
    fehlerbalken(ser, STD[i])
pl = ch.plots[0]
quelle(s, "Gleiche Trainingseinstellungen wie das Modell auf Folie 5. Fehlerbalken: Std. über drei Seeds, „alle“ ein Lauf. "
          "Zielgruppe nur bei Schildern, deren Zusatzzeichen sie ändert. Achse ab 75 %.")

# 4) Klassenanalyse
s = neue_folie("Seltene Zusatzzeichen sind die Schwachstelle",
    "Jeder Balken zeigt, wie gut das Modell ein Zusatzzeichen erkennt: 1 heißt immer richtig, 0 heißt nie erkannt. In Klammern steht, wie viele echte Bilder es im Training und im Test gab. Makro-F1 ist der Durchschnitt aller 22 Balken. Er liegt bei 0,64, weil oben fünf Klassen bei 0 stehen. Ohne sie wären es 0,83. Die Gründe sind verschieden: Zeitangabe und Text hatten kaum Trainingsbilder. Abschleppen hält das Modell für „PKW frei“, weil ein Auto auf dem Schild ist. „Andere“ ist eine Sammelklasse aus ganz unterschiedlichen Schildern. Und Umweltzone frei hat nur ein Testbild, ein Fehler reicht für 0. Zählt man dagegen alle Bilder zusammen, kommt man auf 0,91, weil die häufigen Klassen fast immer richtig erkannt werden.")
# F1 aus multitask_ergebnisse/multitask_selten/ergebnis.json, Trainingsbilder = echte Ausschnitte außerhalb des Tests
werte = [("Abschleppen", 23, 0.0), ("Bei Nässe", 77, 1.0), ("Zeitangabe", 3, 0.0), ("Text (Anlieger frei)", 5, 0.0),
         ("Straßenbahn", 32, 0.5), ("Umweltzone frei", 31, 0.0), ("andere", 30, 0.0), ("Pfeil links", 38, 0.73),
         ("Entfernung", 38, 0.59), ("Pfeile beidseitig", 20, 0.62), ("Pfeil rechts", 73, 0.89), ("Bus", 132, 0.66),
         ("Bus frei", 109, 0.81), ("Schwerbehinderte", 128, 0.97), ("LKW", 151, 0.89), ("Rad frei", 191, 0.98),
         ("PKW", 138, 0.99), ("LKW, Bus, Anhänger", 317, 0.99),
         ("Krafträder", 129, 1.0), ("Landwirtschaft frei", 10, 0.91), ("Länge einer Strecke", 103, 0.72),
         ("Abknickende Vorfahrt", 20, 0.8)]          # alle 22 Klassen mit Testbildern; Mittel = Makro-F1 0,64
cd = CategoryChartData()
TEST = {"Rad frei": 158, "LKW, Bus, Anhänger": 174, "LKW": 52, "Bus": 41, "Bus frei": 22, "Krafträder": 1, "PKW": 75, "Schwerbehinderte": 49, "Straßenbahn": 2, "Landwirtschaft frei": 6, "Umweltzone frei": 1, "Text (Anlieger frei)": 7, "Länge einer Strecke": 23, "Entfernung": 12, "Pfeil rechts": 9, "Pfeil links": 7, "Pfeile beidseitig": 9, "Abknickende Vorfahrt": 3, "Bei Nässe": 4, "Zeitangabe": 1, "Abschleppen": 7, "andere": 7}   # Testbilder je Klasse (ergebnis.json, anzahl)
werte.sort(key=lambda w: (w[2], w[1]))
cd.categories = [f"{n} ({t}/{TEST[n]})" for n, t, _ in werte]
cd.add_series("F1 auf echten Testfotos", [f for *_, f in werte])
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Emu(L), Emu(1350000), Emu(6600000), Emu(4650000), cd)
ch = gf.chart
ch.font.size = Pt(10)
ch.has_legend = False
ch.value_axis.maximum_scale, ch.value_axis.minimum_scale = 1.0, 0.0
ch.value_axis.has_major_gridlines = True
ch.category_axis.reverse_order = True
ser = ch.plots[0].series[0]
ch.plots[0].gap_width = 40
for i, (_, t, _) in enumerate(werte):
    pt = ser.points[i]
    pt.format.fill.solid()
    pt.format.fill.fore_color.theme_color = MSO_THEME_COLOR.ACCENT_1
t = text(s, L + 6900000, 1450000, B - 6900000, 4400000,
     ["Makro-F1 = Mittelwert der 22 Balken, jedes Zusatzzeichen zählt gleich",
      "Fünf Klassen mit F1 = 0 ziehen ihn nach unten, ohne sie wäre er 0,83",
      "Gründe: zu wenige Bilder (Zeitangabe, Text), Verwechslung (Abschleppen → „PKW frei“), Sammelklasse (andere), nur 1 Testbild (Umweltzone)",
      "Über alle Bilder gezählt (Micro-F1): 0,91, weil häufige Klassen gut erkannt werden"], 16)
ANIM.append((s, [[gf, (t, 0, 1)], [(t, 2, 3)]]))
quelle(s, "Balken: F1 je Zusatzzeichen (1 = immer richtig, 0 = nie erkannt), in Klammern echte Bilder Training/Test. Makro-F1 = Mittel der 22 Werte.")

# 5) Risiken
s = neue_folie("Was geholfen hat und was nicht",
    "Links, was geholfen hat: Die fehlenden Hauptschild-Labels hat die KI nachgetragen, dadurch haben 620 statt 490 Testbilder ein Label. Pfeil-Zusatzzeichen habe ich im Training fünfmal so oft gezeigt, dadurch erkennt das Modell 16 statt 9 der 25 Pfeile im Test. Rechts, was nicht geholfen hat: Normalerweise gilt ein Zusatzzeichen als erkannt, wenn das Modell es mit mindestens 50 Prozent Wahrscheinlichkeit sieht. Eine eigene Schwelle für jedes Zusatzzeichen hat das Ergebnis verschlechtert: Alle Zusatzzeichen richtig fiel von 86 auf 72 Prozent. Weniger Bilder ohne Zusatzzeichen brachten nichts Messbares. Die seltenen Klassen fünfmal so oft zu zeigen hat dagegen geschadet: Verglichen mit dem Modell von Folie 5 fiel die Zielgruppe von 94,5 auf 91,4 Prozent. Von ihnen gibt es nur wenige verschiedene Fotos. Sieht das Netz dieselben Fotos immer wieder, lernt es sie auswendig, statt das Zeichen zu erkennen. Bei den Pfeilen gab es genug verschiedene Fotos, deshalb hat es dort geholfen.")
kw = (B - 300000) // 2
k1 = karte(s, L, 1400000, kw, 3650000, "hat geholfen",
           ["Fehlende Hauptschild-Labels mit KI ergänzt: 620 statt 490 Testbilder mit Label",
            "Pfeile im Training 5× so oft gezeigt: 16 statt 9 der 25 Test-Pfeile erkannt"], 22)
k2 = karte(s, L + kw + 300000, 1400000, kw, 3650000, "hat nicht geholfen",
           ["Eigene Schwelle je Zusatzzeichen: alle Zusatzzeichen richtig 86 → 72 %",
            "Höchstens 300 Bilder ohne Zusatzzeichen: kein messbarer Gewinn",
            "Seltene Klassen 5× so oft gezeigt: Zielgruppe 94,5 → 91,4 %"], 22)
ANIM.append((s, [k1, k2]))

# 6) Nächste Schritte
s = neue_folie("Bis zum Abschluss",
    "Bis Weihnachten lade ich die seltenen Klassen gezielt nach, diesmal auch in den Testregionen, damit zum Beispiel Umweltzone frei mehr als ein Testbild hat. Für Abschleppen, Text und Zeitangabe schneide ich die Bilder von Hand aus, weil das Skript dort meist kein Hauptschild findet. Dann trainiere ich das Modell neu, mit der neuen Klasse Radverkehr beide Richtungen. Im Januar stelle ich den Bericht fertig und probe die Vorführung. Rechts sieht man den Demonstrator: Die Web-App gibt für ein Foto Hauptschild, Zusatzzeichen, Regel und Zielgruppe aus. Grad-CAM zeigt dazu als Wärmebild, auf welche Bildbereiche das Modell geachtet hat.")
zeilen = []
for k, (wann, was) in enumerate([
        ("bis Weihnachten", "Seltene Klassen in Training und Test nachladen, Modell mit neuer Klasse Radverkehr beide Richtungen neu trainieren"),
        ("Januar", "Bericht fertigstellen, Vorführung der Web-App proben"),
        ("19./26.01.2027", "Abschluss")]):
    y = 1550000 + k * 1500000
    zeilen.append([kopie(s, "Kopf Synset", L, y, 2100000, 500000, wann, 18),
                   text(s, L + 2200000, y, 3300000, 1100000, was, 18)])
app = bild(s, f"{BILDER}/webapp.png", L + 5700000, 1500000, B - 5700000)
ANIM.append((s, [[app]] + zeilen))
quelle(s, "Rechts: der Demonstrator als Web-App mit Grad-CAM [5]. Foto: [2] Mapillary, CC BY-SA 4.0 · "
          "[5] R. R. Selvaraju et al., IEEE ICCV 2017")

# Frage und Ansatz auf einer Folie: Forschungsfrage über das Netzschema, die Zielfolie (S[2]) entfällt
ansatz = S[4]
ansatz.shapes.title.text = "Frage und Ansatz"
e = copy.deepcopy(next(sh for sh in S[2].shapes if sh.name == "Forschungsfrage")._element)
e.xpath("./*[1]/p:cNvPr")[0].set("id", str(ansatz.shapes._next_shape_id))
ansatz.shapes._spTree.append(e)
for para in ansatz.shapes[-1].text_frame.paragraphs[1:]:      # nur die Frage, ohne Zielsatz
    para._p.getparent().remove(para._p)
_runs = ansatz.shapes[-1].text_frame.paragraphs[0].runs      # vereinfachte Frage
_runs[0].text = "Wie viele echte Fotos je Zusatzzeichen braucht ein Modell, um die betroffene Zielgruppe zu erkennen?"
for r in _runs[1:]:
    r._r.getparent().remove(r._r)
for sh in ansatz.shapes:                                     # Schema unter die Frage schieben
    if sh.name != "Forschungsfrage" and not sh.is_placeholder and not sh.name.startswith("Quellen"):
        sh.top = sh.top + 420000
erkl = next(sh for sh in ansatz.shapes if sh.name == "Erklaerung")    # Erklärtext entfällt (mündlich)
_erkl_id = str(erkl.shape_id)
erkl._element.getparent().remove(erkl._element)
for tgt in ansatz._element.xpath(f'.//p:spTgt[@spid="{_erkl_id}"]'):   # Klickschritt des Erklärtexts entfernen
    klick = tgt
    while klick.getparent() is not None and klick.getparent().getparent().get("nodeType") != "mainSeq":
        klick = klick.getparent()
    if klick.getparent() is not None:
        klick.getparent().remove(klick)
for bld in ansatz._element.xpath(f'.//p:bldP[@spid="{_erkl_id}"]'):
    bld.getparent().remove(bld)
# Beschriftungen der Köpfe und Regel-Kasten mit Bildunterschrift (wie in der vorgetragenen Fassung)
for _sh in ansatz.shapes:
    _neu = {"Quelle Kopf 0": ["lernt aus: synthetischen Bildern"],
            "Quelle Kopf 1": ["lernt aus: synthetischen + echten Fotos"],
            "Quelle Kopf 2": ["lernt aus: echten Fotos"], "Ausgang": ["Regel + Zielgruppe"]}.get(_sh.name)
    if _neu:
        _ps = _sh.text_frame.paragraphs
        for _q in _ps[len(_neu):]:
            _q._p.getparent().remove(_q._p)
        for _q, _txt in zip(_sh.text_frame.paragraphs, _neu):
            _rs = _q.runs
            _rs[0].text = _txt
            for _r in _rs[1:]:
                _r._r.getparent().remove(_r._r)
_aus = next(sh for sh in ansatz.shapes if sh.name == "Ausgang")
_e = copy.deepcopy(next(sh for sh in ansatz.shapes if sh.name == "Quelle Kopf 2")._element)
_e.xpath("./*[1]/p:cNvPr")[0].set("id", str(ansatz.shapes._next_shape_id))
_e.xpath("./*[1]/p:cNvPr")[0].set("name", "Quelle Ausgang")
ansatz.shapes._spTree.append(_e)
_q = ansatz.shapes[-1]
_q.left, _q.top, _q.width, _q.height = _aus.left, Emu(_aus.top + _aus.height + 30000), _aus.width, Emu(600000)
_p0 = _q.text_frame.paragraphs[0]
_p0.runs[0].text = "kein Netz: Tabelle, wie jedes"
_p0._p.addnext(copy.deepcopy(_p0._p))
_q.text_frame.paragraphs[1].runs[0].text = "der 27 Zusatzzeichen nach StVO wirkt"
def _mit_animieren(folie, vorbild, neu):
    """Effekt von vorbild kopieren, damit neu im selben Klick mit erscheint."""
    import copy as _c
    _t = folie._element.xpath(f".//p:spTgt[@spid=\"{vorbild.shape_id}\"]")[0]
    _par = _t
    while not (_par.tag.endswith("}par") and _par[0].get("presetClass")):
        _par = _par.getparent()
    _k = _c.deepcopy(_par)
    _max = max(int(c.get("id")) for c in folie._element.xpath(".//p:cTn"))
    for _i, _c2 in enumerate(_k.iter(qn("p:cTn")), 1):
        _c2.set("id", str(_max + _i))
        if _c2.get("nodeType") in ("clickEffect", "afterEffect"):
            _c2.set("nodeType", "withEffect")
    for _s in _k.iter(qn("p:spTgt")):
        _s.set("spid", str(neu.shape_id))
    _par.addnext(_k)
    for _b in folie._element.xpath(f".//p:bldP[@spid=\"{vorbild.shape_id}\"]"):
        _b2 = _c.deepcopy(_b)
        _b2.set("spid", str(neu.shape_id))
        _b.addnext(_b2)


_mit_animieren(ansatz, _aus, _q)

# Regel-Tabelle mit drei Beispielzeilen unter dem Regel-Kasten, Schema dafür etwas höher
SCHEMA = ("Bild", "Backbone", "Pfeil", "Kopf", "Quelle Kopf", "Ausgang", "Quelle Ausgang")

def regel_tabelle(s, hoch=500000):
    for sh in s.shapes:
        if sh.name.startswith(SCHEMA):
            sh.top = sh.top - hoch
    aus = next(x for x in s.shapes if x.name == "Ausgang")
    q = next(x for x in s.shapes if x.name == "Quelle Ausgang")
    ps = q.text_frame.paragraphs
    for extra in ps[1:]:
        extra._p.getparent().remove(extra._p)
    rs = ps[0].runs; rs[0].text = "kein Netz: eine Tabelle nach StVO, z. B.:"
    for r in rs[1:]: r._r.getparent().remove(r._r)
    q.top, q.height = Emu(aus.top + aus.height + 30000), Emu(300000)
    x, w = aus.left - 500000, aus.width + 800000
    tab = tabelle(s, [["Zusatzzeichen", "Wirkung"], ["Rad frei", "gilt nicht für Fahrräder"],
                      ["LKW, Bus, Anhänger", "gilt nur für diese"], ["Bei Nässe", "gilt nur bei Nässe"]],
                  x, q.top + q.height + 20000, w, 4 * 260000, [1750000, w - 1750000], 12)
    tab.name = "Regeltabelle"
    for row in tab.table.rows:
        row.height = Emu(260000)
        for c in row.cells:
            c.margin_top = c.margin_bottom = Emu(20000)
    return q, tab

_q, _tab = regel_tabelle(ansatz)
_mit_animieren(ansatz, _aus, _tab)

# Lage auf Folie "Frage und Ansatz" wie in der vorgetragenen Fassung (von Hand verschoben, Quellenzeile entfernt)
_LAGE = {
    'Ausgang': (8467868, 3011025, 2667000, 1143000),
    'Backbone': (2409968, 3176125, 1905000, 812800),
    'Bild': (835168, 3226925, 1143000, 711200),
    'Forschungsfrage': (920750, 1660104, 10350500, 880000),
    'Kopf 0': (4899168, 2287125, 2667000, 660400),
    'Kopf 1': (4899168, 3226925, 2667000, 660400),
    'Kopf 2': (4899168, 4166725, 2667000, 660400),
    'Pfeil Backbone': (2003568, 3582525, 381000, 0),
    'Pfeil Kopf 0': (4340368, 2617325, 533400, 965200),
    'Pfeil Kopf 1': (4340368, 3557125, 533400, 25400),
    'Pfeil Kopf 2': (4340368, 3582525, 533400, 914400),
    'Pfeil Regel 0': (7591568, 2617325, 901700, 965200),
    'Pfeil Regel 1': (7591568, 3557125, 901700, 25400),
    'Pfeil Regel 2': (7591568, 3582525, 901700, 914400),
    'Quelle Ausgang': (8467868, 4184025, 2667000, 300000),
    'Quelle Kopf 0': (4899168, 2972925, 2667000, 369332),
    'Quelle Kopf 1': (4899168, 3912725, 2667000, 369332),
    'Quelle Kopf 2': (4899168, 4852525, 2667000, 369332),
    'Regeltabelle': (7967868, 4504025, 3467000, 1040000),
}
for _sh in list(ansatz.shapes):
    if _sh.name == "Quellen Folie":
        for _tgt in ansatz._element.xpath(f'.//p:spTgt[@spid="{_sh.shape_id}"]'):   # Effekt mit entfernen
            _par = _tgt
            while not (_par.tag.endswith("}par") and _par[0].get("presetClass")):
                _par = _par.getparent()
            _eltern = _par.getparent()
            _eltern.remove(_par)
            while len(_eltern) == 0:                 # leere Klickgruppen aufräumen
                _par = _eltern.getparent().getparent()
                _eltern = _par.getparent()
                _eltern.remove(_par)
        for _bld in ansatz._element.xpath(f'.//p:bldP[@spid="{_sh.shape_id}"]'):
            _bld.getparent().remove(_bld)
        _sh._element.getparent().remove(_sh._element)
    elif _sh.name in _LAGE:
        _sh.left, _sh.top, _sh.width, _sh.height = (Emu(v) for v in _LAGE[_sh.name])
ansatz.notes_slide.notes_text_frame.text = (
    "Meine Frage: Wie viele echte Fotos je Zusatzzeichen braucht ein Modell, um die betroffene Zielgruppe zu erkennen?\n\n"
    "Das Netz sieht Haupt- und Zusatzschild zusammen und hat drei Ausgänge: das Hauptschild, ob ein Zusatzschild da ist, "
    "und welches. Das Hauptschild lernt es aus synthetischen Bildern, die Zusatzzeichen aus echten Fotos.\n\n"
    "Die Zielgruppe rechts lernt kein Netz. Eine Tabelle sagt für jedes der 27 Zusatzzeichen, wie es nach StVO wirkt. Unten sieht man drei Zeilen daraus. Beispiel: Ein Überholverbot mit dem "
    "Zusatzzeichen LKW gilt nur für LKW.")

# Reihenfolge: Titel, Inhalt, Frage und Ansatz, 6 neue Folien, Quellen, Dank; Problem-, Ziel- und Datenfolie raus
lst = p.slides._sldIdLst
ids = list(lst)
alt, neu = ids[:7], ids[7:]
for e in ids:
    lst.remove(e)
for e in [alt[0], neu[0], alt[4]] + neu[1:] + [alt[5], alt[6]]:   # neu[0] = Inhalt
    lst.append(e)
for e in (alt[1], alt[2], alt[3]):
    p.part.drop_rel(e.rId)
# Quellen nach IEEE in Reihenfolge der ersten Nennung: zuerst He, Lin, Selvaraju (Ansatzfolie),
# dann Mapillary und GTSRB (Datenfolie), dann Sielemann: alt 1->5, 2->4, 3->1, 4->2, 5->3, 6->6
quellen = [sh for f_ in p.slides for sh in f_.shapes
           if sh.has_text_frame and sh.text_frame.text.startswith("[1]")][0]
absaetze = quellen.text_frame.paragraphs
gtsrb, mapillary = absaetze[0]._p, absaetze[1]._p
sechs = next(a._p for a in absaetze if a.text.startswith("[6]"))
sechs.addprevious(mapillary)
sechs.addprevious(gtsrb)
NEU = {1: 5, 2: 4, 3: 1, 4: 2, 5: 3, 6: 6}
for folie in p.slides:
    for sh in folie.shapes:
        if not sh.has_text_frame:
            continue
        for para in sh.text_frame.paragraphs:
            for r in para.runs:
                for alt in NEU:
                    r.text = r.text.replace(f"[{alt}]", f"[#{NEU[alt]}]")   # Zwischenmarke gegen Doppelersetzung
                r.text = r.text.replace("[#", "[")
# Foliennummern: kopierte Platzhalter tragen feste Zahlen -> fortlaufend setzen
for nr, folie in enumerate(p.slides, 1):
    for sh in folie.shapes:
        if sh.name.startswith("Foliennummernplatzhalter") and sh.has_text_frame:
            # Text steckt in Runs oder Feldern (a:fld) -> alle a:t direkt setzen
            texte = sh._element.findall(".//" + qn("a:t"))
            for i, t in enumerate(texte):
                t.text = str(nr) if i == 0 else ""
# Lin (Focal Loss) wird nicht mehr zitiert: streichen, Reihenfolge der ersten Nennung He, Mapillary, GTSRB, Sielemann, Selvaraju
def quellen_umnummerieren(praes, M, streichen):
    """[alt] -> [M[alt]] auf allen Folien; Quelle 'streichen' aus dem Verzeichnis, Liste nach neuer Nummer sortieren."""
    import re as _re
    for _f in praes.slides:
        for _sh in _f.shapes:
            if not _sh.has_text_frame:
                continue
            for _para in _sh.text_frame.paragraphs:
                if _para.text.startswith(f"[{streichen}]"):
                    _para._p.getparent().remove(_para._p)
                    continue
                for _r in _para.runs:
                    _r.text = _re.sub(r"\[(\d)\]", lambda m: f"[#{M.get(int(m.group(1)), m.group(1))}]", _r.text)
                    _r.text = _r.text.replace("[#", "[")
            _ps = [q for q in _sh.text_frame.paragraphs if _re.match(r"\[\d\]", q.text)]
            if len(_ps) > 1:                                  # Quellenverzeichnis neu ordnen
                _anker = _ps[-1]._p.getnext()
                _eltern = _ps[0]._p.getparent()
                _sortiert = sorted(_ps, key=lambda q: int(q.text[1]))
                for q in _ps:
                    _eltern.remove(q._p)
                for q in _sortiert:
                    if _anker is not None:
                        _anker.addprevious(q._p)
                    else:
                        _eltern.append(q._p)


quellen_umnummerieren(p, {1: 1, 3: 5, 4: 2, 5: 3, 6: 4}, 2)
for folie, gruppen in ANIM:
    animiere(folie, gruppen)
p.save(OUT)
print("ok", len(p.slides))
