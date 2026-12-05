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
    kopie(s, "Karte Synset", x, y, w, h)
    kopie(s, "Kopf Synset", x + 228600, y + 152400, w - 457200, 369332, kopf)
    kopie(s, "Text Synset", x + 228600, y + 560000, w - 457200, h - 700000, text, groesse)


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



# Standardabweichung über 3 Seeds (nur 25, 50, 150; übrige Stufen ein Lauf -> 0)
STD = [(0.013, 0.007, 0, 0.004, 0), (0.011, 0.009, 0, 0.005, 0)]   # multitask_ergebnisse/e4_pfeile*, drei Seeds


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

# 1) Daten aufbereitet
BILDER = "praesentationen/bilder"     # scripts/auswertung/folienbilder.py
s = neue_folie("Echte Testfotos aus fremden Regionen",
    "Seit der Einstiegspräsentation sind die echten Daten fertig. 651 Testbilder aus Aachen, der Eifel und Köln, "
    "die nie im Training vorkommen. Gut 4600 Trainingsausschnitte aus dem übrigen Deutschland, davon rund 600 gezielt "
    "für seltene Zusatzzeichen nachgeladen und mehr als die Hälfte ohne Zusatzzeichen. Bei 592 Ausschnitten kannte "
    "Mapillary das Hauptschild nicht; die habe ich "
    "nachgelabelt, jetzt haben 620 der 651 Testbilder ein Hauptschild-Label statt 490. Für das Hauptschild reichen "
    "synthetische Bilder weitgehend: In E1 erkennt ein Netz, das nur Synset gesehen hat, 92,4 Prozent der echten "
    "GTSRB-Testbilder, mit echten GTSRB-Bildern trainiert sind es 99,4 Prozent. Unten ein paar echte Ausschnitte "
    "aus dem Testsatz.")
t = text(s, L, 1400000, B, 1500000,
     ["651 Testbilder aus Aachen, der Eifel und Köln, 4.638 Trainingsausschnitte aus dem übrigen Deutschland.",
      "Mehr als die Hälfte der Trainingsausschnitte hat kein Zusatzzeichen.",
      "592 Hauptschilder, die Mapillary nicht kannte, habe ich nachgelabelt.",
      "E1: Nur mit Synset trainiert, erkennt das Netz 92,4 % der echten GTSRB-Testbilder, mit GTSRB 99,4 %."])
b = bild(s, f"{BILDER}/ausschnitte.png", L, 3250000, B)
ANIM.append((s, [[(t, 0, 2)], [(t, 3, 3)], [b]]))
quelle(s, "Unten: echte Test-Ausschnitte mit ihrem Zusatzzeichen. "
          "Quellen: [2] Mapillary, Fotos CC BY-SA 4.0 · [1] J. Stallkamp et al., 2012 (GTSRB) · "
          "[6] A. Sielemann et al., IEEE ITSC 2024")

# 2) Ergebnis Modell A
s = neue_folie("Ergebnis Modell A auf echten Testfotos",
    "Das ist Modell A, bestes Modell aus Epoche 12 von 15, gemessen nur auf den echten Testfotos. Das Hauptschild "
    "erkennt es fast immer, ob ein Zusatzschild da ist ebenfalls. Bei 86 Prozent der Bilder stimmen alle "
    "Zusatzzeichen exakt, und bei 95 Prozent der Schilder, bei denen das Zusatzzeichen die Zielgruppe ändert, "
    "leitet es die richtige Zielgruppe ab. Unten zwei echte Testfotos: links erkennt es den Pfeil, rechts "
    "übersieht es ihn, obwohl Hauptschild und Zusatzschild klar zu sehen sind.")
tab = tabelle(s, [("Hauptschild (620 Bilder)", "Zusatzschild vorhanden", "Alle Zusatzzeichen exakt", "Zielgruppe richtig"),
            ("98,2 %", "99,7 %", "86,2 %", "94,5 %")], L, 1400000, B, 800000, [B // 4] * 4, 18)
bw = (B - 300000) // 2
b1 = bild(s, f"{BILDER}/beispiel_richtig.png", L, 2450000, bw)
b2 = bild(s, f"{BILDER}/beispiel_falsch.png", L + bw + 300000, 2450000, bw)
ANIM.append((s, [[tab], [b1], [b2]]))
quelle(s, "Zielgruppe gezählt bei Schildern, deren Zusatzzeichen sie ändert. "
          "Quellen: [2] Mapillary · [3] K. He et al., IEEE CVPR 2016")

# 3) Lernkurve
s = neue_folie("Antwort: ab etwa 100 echten Bildern",
    "Das ist die Antwort auf die Forschungsfrage. Ich trainiere dasselbe Modell wie Modell A, also mit fünfmal so "
    "oft gezogenen Pfeilbildern, mit höchstens 25, 50, 100, 150 oder allen echten Bildern je Zusatzzeichen. Ohne "
    "echte Bilder geht gar nichts: Synset allein kennt die Zusatzzeichen nicht. Von 25 auf 50 steigt die Zielgruppe "
    "von 87 auf 92 Prozent, bis 100 auf 94 Prozent, danach kommt nichts mehr dazu. 25, 50 und 150 habe ich mit drei "
    "Seeds wiederholt: Die Werte schwanken um höchstens gut einen Punkt, die Sprünge bis 100 sind also größer als "
    "der Zufall. Die Stufe 100 ist allerdings nur ein Lauf. "
    "„Alle“ liegt etwas tiefer: Diese Stufen laufen nur 8 Epochen, und bei „alle“ ist über die Hälfte der echten "
    "Bilder ohne Zusatzzeichen. Jede Epoche zeigt dann weniger Zusatzzeichen-Beispiele. Mit 15 Epochen verschwindet "
    "der Effekt: Modell A mit allen Bildern und A mit höchstens 300 Bildern ohne Zusatz liegen gleichauf.")
cd = CategoryChartData()
cd.categories = ["25", "50", "100", "150", "alle"]
cd.add_series("Zielgruppe richtig", (0.874, 0.918, 0.941, 0.942, 0.923))
cd.add_series("Zusatzzeichen exakt", (0.803, 0.847, 0.859, 0.867, 0.836))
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
quelle(s, "Mit Pfeil-Oversampling wie Modell A. Fehlerbalken: Std. über drei Seeds (25, 50, 150), sonst ein Lauf. "
          "Zielgruppe nur bei Schildern, deren Zusatzzeichen sie ändert. Achse ab 75 %.")

# 4) Klassenanalyse
s = neue_folie("Warum Makro-F1 nur 0,64 ist",
    "Micro-F1 ist mit 0,91 gut, Makro-F1 mit 0,64 schwächer. Die Aufschlüsselung je Klasse zeigt den Grund: "
    "Seltene Zusatzzeichen hatten kaum oder gar keine echten Trainingsbilder, und Synset liefert keine "
    "Zusatzzeichen-Labels. Für sechs solche Klassen habe ich gezielt echte Fotos bei Mapillary nachgeladen und "
    "geprüft. Damit stieg Makro-F1 von 0,54 auf 0,64: Bei Nässe wird jetzt erkannt, Straßenbahn teilweise. "
    "Abschleppen liest das Netz noch als PKW frei, weil das Piktogramm ein Auto zeigt; für Text und Zeitangabe gab "
    "es nur drei bis fünf Fotos. Die Pfeile wurden kaum verwechselt, sondern übersehen. Eine eigene Schwelle je "
    "Klasse half nicht. Seit Pfeilbilder fünfmal so oft gezogen werden, erkennt das Modell 16 statt 9 der 25 Pfeile. "
    "Bei einem bis neun Testbildern je seltener Klasse ist das alles eine Tendenz.")
# F1 aus multitask_ergebnisse/multitask_selten/ergebnis.json, Trainingsbilder = echte Ausschnitte außerhalb des Tests
werte = [("Abschleppen", 23, 0.0), ("Bei Nässe", 77, 1.0), ("Zeitangabe", 3, 0.0), ("Text (Anlieger frei)", 5, 0.0),
         ("Straßenbahn", 32, 0.5), ("Umweltzone frei", 31, 0.0), ("andere", 30, 0.0), ("Pfeil links", 38, 0.73),
         ("Entfernung", 38, 0.59), ("Pfeile beidseitig", 20, 0.62), ("Pfeil rechts", 73, 0.89), ("Bus", 132, 0.66),
         ("Bus frei", 109, 0.81), ("Schwerbehinderte", 128, 0.97), ("LKW", 151, 0.89), ("Rad frei", 191, 0.98),
         ("PKW", 138, 0.99), ("LKW, Bus, Anhänger", 317, 0.99)]
cd = CategoryChartData()
werte.sort(key=lambda w: (w[2], w[1]))
cd.categories = [f"{n} ({t})" for n, t, _ in werte]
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
    pt.format.fill.fore_color.theme_color = MSO_THEME_COLOR.TEXT_1 if "Pfeil" in werte[i][0] else MSO_THEME_COLOR.ACCENT_1
t = text(s, L + 6900000, 1450000, B - 6900000, 4400000,
     ["Für sechs seltene Klassen habe ich gezielt echte Fotos nachgeladen. Makro-F1 stieg von 0,54 auf 0,64.",
      "Abschleppen hält das Netz noch für PKW frei, für Text und Zeitangabe gibt es nur drei bis fünf Fotos.",
      "Die Pfeile wurden oft übersehen, aber kaum verwechselt. Seit Pfeilbilder fünfmal so oft im Training "
      "vorkommen, erkennt das Modell 16 statt 9 der 25 Pfeile im Test."], 17)
ANIM.append((s, [[gf], [(t, 0, 1)], [(t, 2, 2)]]))
quelle(s, "F1 je Zusatzzeichen auf den echten Testfotos. In Klammern: echte Trainingsbilder der Klasse. Pfeile dunkel hervorgehoben.")

# 5) Risiken
s = neue_folie("Risiken und was daraus geworden ist",
    "Fünf Risiken und was ich dagegen getan habe. Das fehlende Hauptschild-Label habe ich durch Nachlabeln behoben. "
    "Die Begrenzung der Bilder ohne Zusatzzeichen brachte nichts Messbares. Die Lernkurve beruht jetzt auf drei "
    "Seeds. Bei den Pfeilen half eine eigene Schwelle nicht, häufiger gezogene Pfeilbilder dagegen schon. Für "
    "seltene Klassen ohne echte Bilder habe ich gezielt Fotos nachgeladen, das hob Makro-F1 auf 0,64. Die "
    "Metriken selbst sind mit 16 Unit-Tests abgesichert.")
tab = tabelle(s, [("Risiko", "Was ich getan habe", "Ergebnis"),
            ("Hauptschild fehlt bei Mapillary", "592 Ausschnitte nachgelabelt", "620 statt 490 Testbilder mit Label"),
            ("Zu viele Bilder ohne Zusatzzeichen", "Höchstens 300 davon im Training", "Kein messbarer Gewinn"),
            ("Lernkurve aus nur einem Lauf", "25, 50 und 150 Bilder mit drei Seeds", "Streuung höchstens gut ein Punkt"),
            ("Pfeile werden übersehen", "Eigene Schwelle je Klasse, dann Pfeilbilder häufiger gezogen",
             "Schwelle half nicht, so werden 16 statt 9 von 25 erkannt"),
            ("Seltene Klassen ohne echte Bilder", "Gezielt Mapillary-Fotos nachgeladen und geprüft",
             "Makro-F1 0,54 auf 0,64, Abschleppen noch nicht")],
        L, 1450000, B, 4000000, [3300000, 3800000, B - 7100000], 16)
ANIM.append((s, [[tab]]))

# 6) Nächste Schritte
s = neue_folie("Bis zum Abschluss",
    "Bis Weihnachten sichere ich die Stufe 100 der Lernkurve und Modell A mit "
    "weiteren Seeds ab. Anfang Januar ordne ich Architektur B als Vergleich ein, sie liegt beim exakten Zusatz bei "
    "46 statt 86 Prozent. Mitte Januar folgen Bericht und Vorführung des Demonstrators, der für ein "
    "Foto Regel, Zielgruppe und Grad-CAM ausgibt.")
zeilen = []
for k, (wann, was) in enumerate([
        ("bis Weihnachten", "Stufe 100 der Lernkurve und Modell A mit weiteren Seeds absichern"),
        ("Anfang Januar", "Architektur B (U-Net, zweistufig) als Vergleich zu A einordnen"),
        ("Mitte Januar", "Bericht schreiben, Demonstrator für die Vorführung vorbereiten"),
        ("19./26.01.2027", "Abschluss")]):
    y = 1550000 + k * 1000000
    zeilen.append([kopie(s, "Kopf Synset", L, y, 2600000, 500000, wann, 20),
                   text(s, L + 2800000, y, B - 2800000, 800000, was, 20)])
ANIM.append((s, zeilen))

# Reihenfolge: Titel, Frage, Ansatz, 6 neue Folien, Quellen, Dank; Folien 2 (Problem) und 4 (Daten) raus
lst = p.slides._sldIdLst
ids = list(lst)
alt, neu = ids[:7], ids[7:]
for e in ids:
    lst.remove(e)
for e in [alt[0], alt[2], alt[4]] + neu + [alt[5], alt[6]]:
    lst.append(e)
for e in (alt[1], alt[3]):
    p.part.drop_rel(e.rId)
# Quellen nach IEEE in Reihenfolge der ersten Nennung: GTSRB (alt [1]) wird erst auf der Datenfolie (E1) zitiert,
# also hinter Selvaraju (alt [5]) einsortieren: alt 1->5, 2->1, 3->2, 4->3, 5->4, 6->6
quellen = [sh for sh in p.slides[9].shapes if sh.has_text_frame and sh.text_frame.text.startswith("[1]")][0]
absaetze = quellen.text_frame.paragraphs
gtsrb = absaetze[0]._p
sechs = next(a._p for a in absaetze if a.text.startswith("[6]"))
sechs.addprevious(gtsrb)
NEU = {1: 5, 2: 1, 3: 2, 4: 3, 5: 4, 6: 6}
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
for folie, gruppen in ANIM:
    animiere(folie, gruppen)
p.save(OUT)
print("ok", len(p.slides))
