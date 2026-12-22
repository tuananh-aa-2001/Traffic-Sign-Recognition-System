"""
Zweite Stufe für Zusatzschilder mit Schrift: Texterkennung (EasyOCR) und Deutung des ganzen Texts.

Modell A erkennt Text- und Zeitschilder kaum (zu wenige echte Bilder). Sieht es ein Zusatzschild, ist aber bei der
Art unsicher oder tippt auf eine Schrift-Klasse, liest EasyOCR den Ausschnitt. deute() zerlegt den gelesenen Text in
die Bestandteile einer Regel, nach den Mustern der amtlichen Zusatzzeichen (VzKat):

  „… frei“ (Anlieger, Lieferverkehr, Taxi, Bewohner mit Parkausweis …)  -> ausgenommen
  „nur …“, Gewicht („7,5 t“), Parkausweis unter einem Parkschild         -> gilt nur für
  Uhrzeit, Wochentag, „werktags“, „Sonn- und Feiertage“                   -> Bedingung im gelesenen Wortlaut
  Nässe, Schnee, Glätte, Nebel                                            -> Bedingung
  „auf 2 km“ / „80 m“                                                     -> Hinweis (Strecke / Entfernung)
  Zahl ab 50 ohne Einheit unter einem Gefahrzeichen („800“)              -> Hinweis „in 800 m“ (Entfernung)
  alles Übrige mit Wörtern                                                -> Hinweis mit dem vollständigen Text

Unbekannter Text geht also nicht verloren. deute() und ergaenze() sind ohne EasyOCR testbar; TextLeser lädt EasyOCR
erst beim Erzeugen. Ausschnitte unter etwa 90 px Höhe bringen meist nichts Lesbares.
"""

import difflib
import re

import numpy as np

from src.utils.zielgruppen import ist_gefahrzeichen

TEXT, ZEIT, ENTFERNUNG, STRECKE, NAESSE = ("Text (Anlieger frei u. a.)", "Zeitangabe", "Entfernung",
                                          "Länge einer Strecke", "Bei Nässe")
SCHRIFT_KLASSEN = {TEXT, ZEIT, ENTFERNUNG, STRECKE, "andere"}   # hier entscheidet die Texterkennung mit
MIN_SICHER = 0.4                                                 # gelesene Stücke darunter werden ignoriert
HAUPTSCHILD_WOERTER = {"stop", "zone", "halt", "ende"}           # Schrift auf dem Hauptschild

_TAG = r"\b(?:mo|di|mi|do|fr|sa|so)\b\.?"
_HH, _MM = r"(?:[01]?\d|2[0-4])", r"[0-5]\d"
_UHR = rf"(?<![\d.,]){_HH}(?:\s*[.:]\s*{_MM}|{_MM})?(?!\d)"     # 7, 07.30, 0700; keine Dezimalzahl wie 3,80
_KEIN_MASS = r"(?!\s*k?m\b)(?![.,]\d)"                             # 1.000 m oder 3,80 m ist keine Uhrzeit
_ZEIT = re.compile(
    rf"(?:{_TAG}\s*(?:-|–|bis)\s*{_TAG}|{_TAG})"                              # Mo-Fr, Sa
    rf"|{_UHR}\s*(?:-|–|bis)\s*{_UHR}(?:\s*(?:uhr|h)\b)?{_KEIN_MASS}"         # 7-19 h, 10.00-19.00 Uhr, 0700-1700
    rf"|(?<![\d.,]){_HH}\s*[.:]\s*{_MM}(?!\d){_KEIN_MASS}(?:\s*uhr\b)?"       # 9.00, 18:30 Uhr
    rf"|\b{_HH}\s*(?:uhr|h)\b"                                                 # 18 Uhr, 7 h
    r"|\b(?:werktags|täglich|montags?|dienstags?|mittwochs?|donnerstags?|freitags?|samstags?|sonntags?"
    r"|sonn-?\s*und\s*feiertags?e?|feiertags?|schulzeit|nachts)\b|\bjede[nrs]?\b(?:\s+\d+\.)?", re.I)
_WETTER = {"nässe": "bei Nässe", "schnee": "bei Schnee", "glätte": "bei Glätte", "nebel": "bei Nebel"}
# Park-Zusatzzeichen (1053-31 mit Parkschein, 1040-32 mit Parkscheibe); „mit“ wird oft als „mil“ gelesen
_PARKEN = [(re.compile(r"\b(?:m[il1]t\s+)?parksch[eo]in\w*", re.I), "nur mit Parkschein"),
           (re.compile(r"\b(?:m[il1]t\s+)?parksch[eo]ibe\w*", re.I), "nur mit Parkscheibe")]
_GEWICHT = re.compile(r"(\d+(?:[.,]\d+)?)\s*t\b", re.I)
_STRECKE = re.compile(r"\bauf\s+(\d+(?:[.,]\d+)?\s*k?m)\b", re.I)
_LAENGE = re.compile(r"(\d+(?:[.,]\d+)?\s*k?m)\b", re.I)
_FREI = re.compile(r"((?:[A-Za-zÄÖÜäöüß.-]+\s+){0,3}?[A-Za-zÄÖÜäöüß.-]{3,}"
                   r"(?:\s+(?:Nr\.?\s*)?\d+)?)\s+frei\b", re.I)
_NUR = re.compile(r"\bnur\s+(.+)", re.I)
_PARKAUSWEIS = re.compile(r"((?:bewohner|anwohner)\w*\s+)?mit\s+parkausweis(?:\s+nr\.?)?\s*\w*", re.I)
_WORT = re.compile(r"[A-Za-zÄÖÜäöüß]{5,}")
_O_ALS_NULL = re.compile(r"(?<=\d)[Oo]+")      # OCR liest 800 oft als „8OO“
_STOERZEICHEN = re.compile(r"[\[\]{}()|<>_*~„“\"']")   # Lesefehler am Schildrand
MAX_KANTE = 1200    # größere Ausschnitte werden vor der Texterkennung verkleinert (Rechenzeit)
# Wörter, die auf amtlichen Zusatzzeichen vorkommen (VzKat). Gelesene Wörter werden fehlertolerant darauf
# abgebildet, weil kleine Schilder oft mit einzelnen falschen Buchstaben gelesen werden („Anlleger“).
GRUPPEN = ["Anlieger", "Anliegerverkehr", "Lieferverkehr", "Anwohner", "Bewohner", "Taxi", "Linienverkehr",
           "Linienbusse", "Busse", "Radfahrer", "Radverkehr", "Krankenfahrzeuge", "Baustellenfahrzeuge",
           "Baustellenverkehr", "Landwirtschaft", "Forstwirtschaft", "Elektrofahrzeuge", "Carsharing", "Mofa",
           "Schulbus", "Anlieferung", "Feuerwehr"]
VOKABULAR = GRUPPEN + ["Parkschein", "Parkscheibe", "Parkausweis", "werktags", "täglich", "frei", "Nässe",
                       "Schnee", "Glätte", "Nebel", "Schulkinder", "Kinder", "Schule", "Vorsicht", "Ausfahrt",
                       "freihalten", "Fahrzeuge", "Kraftfahrzeuge", "Krafträder", "Fußgänger", "Gehweg", "Radweg",
                       "Feiertags", "Sonntags", "Samstags", "Halteverbot", "Parken", "Gewicht", "Ende", "Zone"]
_KURZ = {"mil": "mit", "mlt": "mit", "m1t": "mit", "irei": "frei", "fref": "frei", "fret": "frei", "trei": "frei"}
_VOKABULAR_KLEIN = {w.lower(): w for w in VOKABULAR}
_WORT_ALLE = re.compile(r"[A-Za-zÄÖÜäöüß]+")
_GRUPPE_ALLEIN = re.compile(rf"\b({'|'.join(GRUPPEN)})\b(?!\s+frei\b)", re.I)


def korrigiere(text: str) -> str:
    """Gelesene Wörter auf das Vokabular der Zusatzzeichen abbilden: „Anlleger“ -> „Anlieger“, „mil“ -> „mit“.
    Nur Wörter ab 4 Buchstaben und nur bei großer Ähnlichkeit (≥ 0,8); Ortsnamen bleiben so unverändert."""
    def ersetze(m):
        w = m.group(0)
        if w.lower() in _KURZ:
            return _KURZ[w.lower()]
        if len(w) < 4 or w.lower() in _VOKABULAR_KLEIN:
            return _VOKABULAR_KLEIN.get(w.lower(), w)
        treffer = difflib.get_close_matches(w.lower(), list(_VOKABULAR_KLEIN), n=1, cutoff=0.8)
        return _VOKABULAR_KLEIN[treffer[0]] if treffer else w
    return _WORT_ALLE.sub(ersetze, text)


_EINZELBUCHSTABE = re.compile(r"(?<!\S)(?<!\d )[A-Za-zÄÖÜäöüß](?!\S)")   # „P“, aber nicht „800 m“, „7,5 t“
_ZAHL = re.compile(r"(?<![\d.,])(\d{1,3}\.\d{3}|\d{2,4})(?![\d.,])")      # 800, 1.000
MIN_ENTFERNUNG_M = 10              # kleinere Metermaße sind Höhen/Breiten (oft vom Hauptschild), keine Entfernung


class TextLeser:
    """EasyOCR auf der CPU; der Ausschnitt wird auf etwa 300 px Höhe vergrößert."""

    def __init__(self, sprachen=("de", "en")):
        import easyocr   # erst hier: ohne EasyOCR läuft der Demonstrator ohne Texterkennung
        self.reader = easyocr.Reader(list(sprachen), gpu=False, verbose=False)

    def lies(self, rgb: np.ndarray) -> list:
        import cv2
        h, w = rgb.shape[:2]
        f = min(max(1.0, round(300 / max(h, 1))), MAX_KANTE / max(h, w))   # kleine vergrößern, große verkleinern
        groesse = (max(1, round(w * f)), max(1, round(h * f)))
        gross = cv2.resize(rgb, groesse, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
        return [(s.strip(), float(c)) for _, s, c in self.reader.readtext(gross, detail=1) if s.strip()]


def lade_leser():
    """TextLeser, wenn EasyOCR installiert ist, sonst None."""
    try:
        return TextLeser()
    except ImportError:
        return None


def _meter(wert: str) -> float:
    """„2,2 m“ -> 2.2, „1.000 m“ -> 1000, „2 km“ -> 2000."""
    zahl = re.match(r"[\d.,]+", wert).group(0)
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", zahl):    # Tausenderpunkt
        zahl = zahl.replace(".", "")
    try:
        v = float(zahl.replace(",", "."))
    except ValueError:
        return 0.0
    return v * 1000 if wert.lower().rstrip().endswith("km") else v


TYPISCHE_ENTFERNUNGEN = set(range(50, 1001, 50)) | {1500, 2000, 2500, 3000}


def _typische_entfernung(zahl: str) -> bool:
    """50, 100, 150 … 1.000 m oder glatte 1.500 bis 3.000 m; vierstellige Jahreszahlen ohne Tausenderpunkt nicht."""
    v = _meter(zahl)
    if "." not in zahl and 1900 <= v <= 2099:
        return False
    return v in TYPISCHE_ENTFERNUNGEN


def _gross(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" .,-")
    return s[:1].upper() + s[1:]


def deute(stuecke: list, hauptschild: str = "") -> dict:
    """stuecke: [(Text, Sicherheit)] von TextLeser.lies -> Bestandteile der Regel und Zusatz-Klassen.

    Rückgabe: text, klassen, nur_fuer, ausgenommen, bedingungen, hinweise (Listen von Strings)."""
    text = " ".join(_STOERZEICHEN.sub(" ", s).strip() for s, c in stuecke if c >= MIN_SICHER)
    text = re.sub(r"\s+", " ", text).strip()
    d = {"text": text, "korrigiert": "", "klassen": [], "nur_fuer": [], "ausgenommen": [], "bedingungen": [],
         "hinweise": []}
    if not text:
        return d
    rest = _O_ALS_NULL.sub(lambda m: "0" * len(m.group(0)), korrigiere(text))
    d["korrigiert"] = rest if rest != text else ""

    def nimm(muster, wo):
        """Treffer an ihrer Fundstelle entfernen, nicht per Textersetzung („Mo“ steckt auch in „Mofa“)."""
        nonlocal rest
        spannen = [m.span() for m in muster.finditer(rest)]
        treffer = [rest[a:b] for a, b in spannen]
        for a, b in reversed(spannen):
            rest = rest[:a] + " " + rest[b:]
        return [_gross(t) for t in treffer] if wo else treffer

    zeiten = nimm(_ZEIT, False)
    if zeiten:
        d["bedingungen"].append("Zeit: " + " ".join(re.sub(r"\s+", " ", z).strip() for z in zeiten))
        d["klassen"].append(ZEIT)
    # einzelne Buchstaben wie das „P“ des Parkschilds sind Schrift des Hauptschilds; vor den Wort-Regeln
    # entfernen, sonst landen sie in „P Anlieger frei“ (nach den Zeiten, wegen „7 h“)
    rest = _EINZELBUCHSTABE.sub(" ", rest)
    for wort, bedingung in _WETTER.items():
        muster = re.compile(rf"\b(?:bei\s+)?{wort}\b", re.I)     # ganzes Wort: „Schneeketten“ ist kein Schnee
        if muster.search(rest):
            d["bedingungen"].append(bedingung)
            d["klassen"].append(NAESSE if wort == "nässe" else TEXT)
            rest = muster.sub(" ", rest)
    for muster, bedingung in _PARKEN:
        if muster.search(rest):
            d["bedingungen"].append(bedingung)
            d["klassen"].append(TEXT)
            rest = muster.sub(" ", rest)
    # Eine Gruppe wie „Anlieger“ steht auf Zusatzschildern praktisch nur als „Anlieger frei“; das kleine „frei“
    # darunter wird oft nicht gelesen. Ohne „frei“, „nur“ oder Parkausweis gilt sie deshalb als ausgenommen.
    if not re.search(r"\bfrei\b|\bnur\b|parkausweis", rest, re.I):
        rest = _GRUPPE_ALLEIN.sub(lambda m: m.group(1) + " frei", rest)
    for m in list(_FREI.finditer(rest)):
        gruppen = re.findall(rf"\b(?:{'|'.join(GRUPPEN)})\b", m.group(1), re.I)
        if len(gruppen) > 1:                                # „Anlieger Lieferverkehr frei“ -> zwei Ausnahmen
            d["ausgenommen"] += [_VOKABULAR_KLEIN[g.lower()] for g in gruppen]
        else:
            d["ausgenommen"].append(_gross(m.group(1)))
    rest = _FREI.sub(" ", rest)
    for m in list(_PARKAUSWEIS.finditer(rest)):
        gruppe = _gross(m.group(0))
        (d["nur_fuer"] if hauptschild.lower().startswith("park") else d["ausgenommen"]).append(gruppe)
    rest = _PARKAUSWEIS.sub(" ", rest)
    gewicht = [f"Fahrzeuge über {m.group(1)} t" for m in _GEWICHT.finditer(rest)]
    rest = _GEWICHT.sub(" ", rest)
    m = _NUR.search(rest)
    if m and _WORT.search(m.group(1)):
        d["nur_fuer"].append(_gross(m.group(1)))
        rest = rest[:m.start()]
    if d["ausgenommen"] or d["nur_fuer"]:
        d["klassen"].append(TEXT)
    # Gewichte stehen oft schon auf dem Hauptschild (3,5 t): zählen nur zusammen mit „frei“/„nur“-Text,
    # nicht schon neben einer Zeitangabe
    if gewicht and (d["ausgenommen"] or d["nur_fuer"]):
        d["nur_fuer"] += gewicht
    for m in list(_STRECKE.finditer(rest)):
        d["hinweise"].append(f"auf {m.group(1)}")
        d["klassen"].append(STRECKE)
    rest = _STRECKE.sub(" ", rest)
    for m in list(_LAENGE.finditer(rest)):
        if _meter(m.group(1)) < MIN_ENTFERNUNG_M:      # z. B. „2,2 m“ Breite, „3,80 m“ Höhe
            continue
        halt = "halt" if re.search(r"\bstop\b|\bhalt\b", text, re.I) else ""
        d["hinweise"].append(f"{'Halt ' if halt else ''}in {m.group(1)}")
        d["klassen"].append(ENTFERNUNG)
    rest = _LAENGE.sub(" ", rest)
    # Unter einem Gefahrzeichen ist eine Zahl auf dem Zusatzschild praktisch immer eine Entfernung (1004-30),
    # auch wenn die Einheit nicht gelesen wurde: „800“ -> „in 800 m“
    if hauptschild and ist_gefahrzeichen(hauptschild) and not {ENTFERNUNG, STRECKE} & set(d["klassen"]):
        # nur typische Entfernungen, keine Jahreszahlen (2020) oder Hausnummern
        m = next((m for m in _ZAHL.finditer(rest) if _typische_entfernung(m.group(1))), None)
        if m:
            d["hinweise"].append(f"in {int(_meter(m.group(1)))} m (Einheit nicht gelesen)")
            d["klassen"].append(ENTFERNUNG)
            rest = rest[:m.start()] + " " + rest[m.end():]
    rest = _EINZELBUCHSTABE.sub(" ", rest)
    worte = [w for w in _WORT.findall(rest) if w.lower() not in HAUPTSCHILD_WOERTER]
    if worte:
        d["hinweise"].append(f"Text: „{_gross(rest)}“")
        if not d["klassen"]:          # Ortsnamen neben einer Entfernung o. Ä. machen kein eigenes Textschild
            d["klassen"].append(TEXT)
    d["klassen"] = list(dict.fromkeys(d["klassen"]))
    return d


def _anzeige(klasse: str, d: dict) -> str:
    """Kurze Beschriftung für eine aus dem Text gewonnene Klasse, z. B. „nur mit Parkschein“ statt „Text (…)“."""
    if klasse == ZEIT:
        return next((b[len("Zeit: "):] for b in d["bedingungen"] if b.startswith("Zeit: ")), klasse)
    if klasse == NAESSE:
        return "bei Nässe"
    if klasse == STRECKE:
        return next((h for h in d["hinweise"] if h.startswith("auf ")), klasse)
    if klasse == ENTFERNUNG:
        return next((h for h in d["hinweise"] if h.startswith(("in ", "Halt in "))), klasse)
    eigene = {"bei Nässe"} if NAESSE in d["klassen"] else set()   # hat einen eigenen Chip
    teile = ([f"{a} frei" for a in d["ausgenommen"]] + [f"nur {n}" for n in d["nur_fuer"]]
             + [b for b in d["bedingungen"] if not b.startswith("Zeit: ") and b not in eigene])
    if teile:
        return ", ".join(teile)
    return next((h[len("Text: "):] for h in d["hinweise"] if h.startswith("Text: ")), klasse)


def braucht_ocr(e: dict, ganzes_bild: bool = False) -> bool:
    """Zusatzschild erkannt, aber keine Klasse über der Schwelle oder eine Schrift-Klasse vorne.
    ganzes_bild: kein Rahmen gezogen, also ein ganzes Straßenfoto; dort würde OCR Ladenschilder lesen."""
    if ganzes_bild:
        return False
    if e["zusatz_vorhanden"] < 0.5:
        return False
    return not e["zusatz"] or any(n in SCHRIFT_KLASSEN for n, _ in e["zusatz"])


def ergaenze(e: dict, stuecke: list, regel_fn) -> dict:
    """Ergänzt die Vorhersage e (Demonstrator.vorhersage) um den gedeuteten Text.

    regel_fn(zusatz_klassen, gelesen) -> Regel, z. B. zielgruppen.regel mit festem Hauptschild."""
    d = deute(stuecke, e.get("haupt_klasse", ""))
    e = dict(e)
    if not d["klassen"]:
        e["ocr"] = {"text": d["text"], "klasse": None, "korrigiert": d["korrigiert"]} if d["text"] else None
        return e
    p = max(c for _, c in stuecke)
    bisher = dict(e["zusatz"])
    if ENTFERNUNG in d["klassen"] and STRECKE in bisher:   # Modell sah eine Strecke: „2 km“ heißt „auf 2 km“
        d["klassen"] = [STRECKE if k == ENTFERNUNG else k for k in d["klassen"]]
        d["hinweise"] = [h.replace("in ", "auf ", 1) if h.startswith(("in ", "Halt in ")) else h
                         for h in d["hinweise"]]
    e["ocr"] = {"text": d["text"], "klasse": ", ".join(d["klassen"]), "korrigiert": d["korrigiert"]}
    e["ocr_anzeige"] = {k: _anzeige(k, d) for k in d["klassen"]}   # was auf dem Chip steht statt des Klassennamens
    e["zusatz"] = [(n, q) for n, q in e["zusatz"] if n not in SCHRIFT_KLASSEN and n not in d["klassen"]]
    e["zusatz"] += [(k, max(bisher.get(k, 0.0), p)) for k in d["klassen"]]
    e["zusatz_knapp"] = [(n, q) for n, q in e["zusatz_knapp"] if n not in SCHRIFT_KLASSEN]
    # Die Schrift-Klassen tragen nur allgemeine Platzhalter („nur zu den angegebenen Zeiten“); an ihre Stelle
    # tritt der gedeutete Text.
    ohne_schrift = [n for n, _ in e["zusatz"] if n not in SCHRIFT_KLASSEN
                    and not (n == NAESSE and "bei Nässe" in d["bedingungen"])]
    e["regel"] = regel_fn(ohne_schrift, d)
    return e
