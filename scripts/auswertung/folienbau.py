"""
Bausteine für Präsentationen im Stil der Einstiegspräsentation (FH-Aachen-Vorlage).

Neue Folien werden aus Formen der Datenfolie der Einstiegspräsentation zusammengesetzt (Karte, Kopf, Text,
Quellenzeile), damit Schriften und Farben der Vorlage erhalten bleiben. Diagramme sind native PowerPoint-Diagramme,
Animationen der Effekt "Erscheinen" auf Klick wie in den Folien der Einstiegspräsentation.

Genutzt von scripts/auswertung/abschlusspraesentation_bauen.py.
"""

import copy

from lxml import etree
from pptx import Presentation
from pptx.enum.chart import XL_LEGEND_POSITION
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

P_NS = "http://schemas.openxmlformats.org/presentationml/2006/main"
C_NS = "http://schemas.openxmlformats.org/drawingml/2006/chart"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"

L, B = 825500, 10541000      # linker Rand und Inhaltsbreite der Vorlage


class Folienbau:
    def __init__(self, quelle_pptx, vorlage_index=3):
        self.p = Presentation(quelle_pptx)
        self.alt = list(self.p.slides)
        vorlage = self.alt[vorlage_index]
        self.el = {sh.name: sh._element for sh in vorlage.shapes}
        self.layout = vorlage.slide_layout
        self.anim = []           # (Folie, Klickgruppen)

    # ------------------------------------------------------------ Folien und Formen
    def neue_folie(self, titel, notiz):
        s = self.p.slides.add_slide(self.layout)
        s.shapes.title.text = titel
        for name in ("Fußzeilenplatzhalter 1", "Foliennummernplatzhalter 2"):
            self._anhaengen(s, self.el[name])
        s.notes_slide.notes_text_frame.text = notiz
        return s

    @staticmethod
    def _anhaengen(s, element):
        e = copy.deepcopy(element)
        e.xpath("./*[1]/p:cNvPr")[0].set("id", str(s.shapes._next_shape_id))   # eigene ID je Kopie (Animationen)
        s.shapes._spTree.append(e)
        return s.shapes[-1]

    def kopie(self, s, name, x, y, w, h, text=None, groesse=None, fett=None):
        sh = self._anhaengen(s, self.el[name])
        sh.left, sh.top, sh.width, sh.height = Emu(x), Emu(y), Emu(w), Emu(h)
        if text is not None:
            setze_text(sh, text, groesse, fett)
        return sh

    def text(self, s, x, y, w, h, zeilen, groesse=18):
        return self.kopie(s, "Text Synset", x, y, w, h, zeilen, groesse)

    def kopf(self, s, x, y, w, h, text, groesse=20):
        return self.kopie(s, "Kopf Synset", x, y, w, h, text, groesse)

    def karte(self, s, x, y, w, h, kopf, zeilen, groesse=16):
        """Karte mit Überschrift und Text; gibt die drei Formen zurück (für Animationen)."""
        return [self.kopie(s, "Karte Synset", x, y, w, h),
                self.kopie(s, "Kopf Synset", x + 228600, y + 152400, w - 457200, 369332, kopf),
                self.kopie(s, "Text Synset", x + 228600, y + 600000, w - 457200, h - 750000, zeilen, groesse)]

    def zahl(self, s, x, y, w, wert, label, h=1500000):
        return [self.kopie(s, "Karte Synset", x, y, w, h),
                self.kopie(s, "Kopf Synset", x + 150000, y + 150000, w - 300000, 700000, wert, 36),
                self.kopie(s, "Text Synset", x + 150000, y + 880000, w - 300000, h - 950000, label, 14)]

    def quelle(self, s, text):
        return self.kopie(s, "Quellen Folie", L, 6070600, 10350500, 369332, text)

    @staticmethod
    def bild(s, pfad, x, y, w=None, h=None):
        return s.shapes.add_picture(pfad, Emu(x), Emu(y), width=Emu(w) if w else None, height=Emu(h) if h else None)

    @staticmethod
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

    # ------------------------------------------------------------ Abschluss
    def ordnen(self, reihenfolge, weglassen=()):
        """reihenfolge: Folien-Objekte in der gewünschten Reihenfolge; weglassen: Folien, die entfernt werden."""
        lst = self.p.slides._sldIdLst
        nach_id = {e.get(qn("r:id")): e for e in lst}
        rid = {id(f): next(r for r, e in nach_id.items() if self.p.part.related_part(r) is f.part)
               for f in list(reihenfolge) + list(weglassen)}
        for e in list(lst):
            lst.remove(e)
        for f in reihenfolge:
            lst.append(nach_id[rid[id(f)]])
        for f in weglassen:
            self.p.part.drop_rel(rid[id(f)])

    def nummerieren(self):
        for nr, folie in enumerate(self.p.slides, 1):
            for sh in folie.shapes:
                if sh.name.startswith("Foliennummernplatzhalter") and sh.has_text_frame:
                    # Text steckt in Runs oder Feldern (a:fld) -> alle a:t direkt setzen
                    for i, t in enumerate(sh._element.findall(".//" + qn("a:t"))):
                        t.text = str(nr) if i == 0 else ""

    def speichern(self, ziel):
        self.nummerieren()
        for folie, gruppen in self.anim:
            animiere(folie, gruppen)
        self.p.save(ziel)
        return len(self.p.slides)


# ---------------------------------------------------------------- Text
def setze_text(sh, text, groesse=None, fett=None):
    """Ersetzt den Text einer kopierten Form; Absatz- und Zeichenformat des ersten Absatzes bleiben erhalten."""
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
        tf._txBody.append(copy.deepcopy(p0._p))
        tf.paragraphs[-1].runs[0].text = z
    for para in tf.paragraphs:
        for r in para.runs:
            if groesse:
                r.font.size = Pt(groesse)
            if fett is not None:
                r.font.bold = fett


def ersetze(shape, alt, neu):
    for para in shape.text_frame.paragraphs:
        for r in para.runs:
            if alt in r.text:
                r.text = r.text.replace(alt, neu)


def nummern_umschreiben(folien, abbildung):
    """Zitatnummern [alt] -> [neu] in allen Textformen der Folien (Zwischenmarke gegen Doppelersetzung)."""
    for folie in folien:
        for sh in folie.shapes:
            if not sh.has_text_frame:
                continue
            for para in sh.text_frame.paragraphs:
                for r in para.runs:
                    for alt, neu in abbildung.items():
                        r.text = r.text.replace(f"[{alt}]", f"[#{neu}]")
                    r.text = r.text.replace("[#", "[")


# ---------------------------------------------------------------- Diagramme
def stil(chart, legende=True):
    chart.font.size = Pt(12)
    chart.has_legend = legende
    if legende:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False


def fehlerbalken(ser, werte):
    """Fehlerbalken ± werte als natives c:errBars (python-pptx kann das nicht direkt)."""
    lit = "".join(f'<c:pt idx="{k}"><c:v>{v}</c:v></c:pt>' for k, v in enumerate(werte))
    num = f'<c:numLit><c:formatCode>General</c:formatCode><c:ptCount val="{len(werte)}"/>{lit}</c:numLit>'
    xml = (f'<c:errBars xmlns:c="{C_NS}" xmlns:a="{A_NS}"><c:errDir val="y"/><c:errBarType val="both"/>'
           f'<c:errValType val="cust"/><c:noEndCap val="0"/><c:plus>{num}</c:plus><c:minus>{num}</c:minus>'
           f'<c:spPr><a:ln w="19050"><a:solidFill><a:schemeClr val="tx1"/></a:solidFill></a:ln></c:spPr></c:errBars>')
    ser._element.find(f"{{{C_NS}}}cat").addprevious(etree.fromstring(xml))   # Schema: errBars steht vor c:cat


# ---------------------------------------------------------------- Animationen
def animiere(folie, gruppen):
    """Effekt "Erscheinen" (presetID 1) auf Klick. Jede Gruppe ist ein Klick; alle Ziele einer Gruppe erscheinen
    gemeinsam. Ziel = Form oder (Form, erster Absatz, letzter Absatz)."""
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
    xml = (f'<p:timing xmlns:p="{P_NS}"><p:tnLst><p:par><p:cTn id="1" dur="indefinite" restart="never" '
           f'nodeType="tmRoot"><p:childTnLst><p:seq concurrent="1" nextAc="seek"><p:cTn id="2" dur="indefinite" '
           f'nodeType="mainSeq"><p:childTnLst>{"".join(klicks)}</p:childTnLst></p:cTn><p:prevCondLst>'
           f'<p:cond evt="onPrev" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:prevCondLst><p:nextCondLst>'
           f'<p:cond evt="onNext" delay="0"><p:tgtEl><p:sldTgt/></p:tgtEl></p:cond></p:nextCondLst></p:seq>'
           f'</p:childTnLst></p:cTn></p:par></p:tnLst>'
           f'{"<p:bldLst>" + "".join(dict.fromkeys(bld)) + "</p:bldLst>" if bld else ""}</p:timing>')
    sld = folie._element
    alt = sld.find(f"{{{P_NS}}}timing")
    if alt is not None:
        sld.remove(alt)
    sld.find(f"{{{P_NS}}}clrMapOvr").addnext(etree.fromstring(xml))
