"""
Zweite Stufe für Zusatzschilder mit Schrift: Texterkennung (EasyOCR) und Deutung des ganzen Texts.

Modell A erkennt Text- und Zeitschilder kaum (zu wenige echte Bilder). Sieht es ein Zusatzschild, ist aber bei der
Art unsicher oder tippt auf eine Schrift-Klasse, liest EasyOCR den Ausschnitt. deute() zerlegt den gelesenen Text in
die Bestandteile einer Regel, nach den Mustern der amtlichen Zusatzzeichen (VzKat):

  „… frei“ (Anlieger, Lieferverkehr, Taxi, Bewohner mit Parkausweis …)  -> ausgenommen
  „nur …“, Gewicht („7,5 t“), Parkausweis unter einem Parkschild         -> gilt nur für
  Uhrzeit, Wochentag, „werktags“, „Sonn- und Feiertage“                   -> Bedingung mit dem gelesenen Wortlaut
  Nässe, Schnee, Glätte, Nebel                                            -> Bedingung
  „auf 2 km“ / „80 m“                                                     -> Hinweis (Strecke / Entfernung)
  Zahl ab 50 ohne Einheit unter einem Gefahrzeichen („800“)              -> Hinweis „in 800 m“ (Entfernung)
  alles Übrige mit Wörtern                                                -> Hinweis mit dem vollständigen Text

Unbekannter Text geht also nicht verloren. deute() und ergaenze() sind ohne EasyOCR testbar; TextLeser lädt EasyOCR
erst beim Erzeugen. Ausschnitte unter etwa 90 px Höhe bringen meist nichts Lesbares.
"""

import re

import numpy as np

from src.utils.zielgruppen import ist_gefahrzeichen

TEXT, ZEIT, ENTFERNUNG, STRECKE, NAESSE = ("Text (Anlieger frei u. a.)", "Zeitangabe", "Entfernung",
                                          "Länge einer Strecke", "Bei Nässe")
SCHRIFT_KLASSEN = {TEXT, ZEIT, ENTFERNUNG, STRECKE, "andere"}   # hier entscheidet die Texterkennung mit
MIN_SICHER = 0.4                                                 # gelesene Stücke darunter werden ignoriert
HAUPTSCHILD_WOERTER = {"stop", "zone", "halt", "ende"}           # Schrift auf dem Hauptschild

_TAG = r"(?:mo|di|mi|do|fr|sa|so)\b\.?"
_UHR = r"\d{1,2}(?:\s*[.:,]\s*\d{2})?"
_ZEIT = re.compile(
    rf"(?:{_TAG}\s*(?:-|–|bis)\s*{_TAG}|{_TAG})"                              # Mo-Fr, Sa
    rf"|{_UHR}\s*(?:-|–|bis)\s*{_UHR}\s*(?:uhr|h)?"                            # 7-19 h, 10.00-19.00 Uhr
    rf"|\d{{1,2}}\s*[.:,]\s*\d{{2}}\s*(?:uhr)?|\b\d{{1,2}}\s*(?:uhr|h)\b"      # 9.00, 18 Uhr
    r"|werktags|täglich|montags?|dienstags?|mittwochs?|donnerstags?|freitags?|samstags?|sonntags?"
    r"|sonn-?\s*und\s*feiertags?e?|feiertags?|schulzeit|nachts|\bjede[nrs]?\b(?:\s+\d+\.)?", re.I)
_WETTER = {"nässe": "bei Nässe", "schnee": "bei Schnee", "glätte": "bei Glätte", "nebel": "bei Nebel"}
_GEWICHT = re.compile(r"(\d+(?:[.,]\d+)?)\s*t\b", re.I)
_STRECKE = re.compile(r"\bauf\s+(\d+(?:[.,]\d+)?\s*k?m)\b", re.I)
_LAENGE = re.compile(r"(\d+(?:[.,]\d+)?\s*k?m)\b", re.I)
_FREI = re.compile(r"((?:[A-Za-zÄÖÜäöüß.-]+\s+){0,3}?[A-Za-zÄÖÜäöüß.-]{3,}(?:\s+(?:Nr\.?\s*)?\d+)?)\s+frei\b", re.I)
_NUR = re.compile(r"\bnur\s+(.+)", re.I)
_PARKAUSWEIS = re.compile(r"((?:bewohner|anwohner)\w*\s+)?mit\s+parkausweis(?:\s+nr\.?)?\s*\w*", re.I)
_WORT = re.compile(r"[A-Za-zÄÖÜäöüß]{5,}")
_O_ALS_NULL = re.compile(r"(?<=\d)[Oo]")       # OCR liest 80 oft als „8O“
_STOERZEICHEN = re.compile(r"[\[\]{}()|<>_*~„“\"']")   # Lesefehler am Schildrand
_ZAHL = re.compile(r"\b(\d{2,4})\b")


class TextLeser:
    """EasyOCR auf der CPU; der Ausschnitt wird auf etwa 300 px Höhe vergrößert."""

    def __init__(self, sprachen=("de", "en")):
        import easyocr   # erst hier: ohne EasyOCR läuft der Demonstrator ohne Texterkennung
        self.reader = easyocr.Reader(list(sprachen), gpu=False, verbose=False)

    def lies(self, rgb: np.ndarray) -> list:
        import cv2
        f = max(1, round(300 / max(rgb.shape[0], 1)))
        gross = cv2.resize(rgb, (rgb.shape[1] * f, rgb.shape[0] * f), interpolation=cv2.INTER_CUBIC)
        return [(s.strip(), float(c)) for _, s, c in self.reader.readtext(gross, detail=1) if s.strip()]


def lade_leser():
    """TextLeser, wenn EasyOCR installiert ist, sonst None."""
    try:
        return TextLeser()
    except ImportError:
        return None


def _gross(s: str) -> str:
    s = re.sub(r"\s+", " ", s).strip(" .,-")
    return s[:1].upper() + s[1:]


def deute(stuecke: list, hauptschild: str = "") -> dict:
    """stuecke: [(Text, Sicherheit)] von TextLeser.lies -> Bestandteile der Regel und Zusatz-Klassen.

    Rückgabe: text, klassen, nur_fuer, ausgenommen, bedingungen, hinweise (Listen von Strings)."""
    text = " ".join(_STOERZEICHEN.sub(" ", s).strip() for s, c in stuecke if c >= MIN_SICHER)
    text = re.sub(r"\s+", " ", text).strip()
    d = {"text": text, "klassen": [], "nur_fuer": [], "ausgenommen": [], "bedingungen": [], "hinweise": []}
    if not text:
        return d
    rest = _O_ALS_NULL.sub("0", text)

    def nimm(muster, wo):
        nonlocal rest
        treffer = [m.group(0) for m in muster.finditer(rest)]
        for t in treffer:
            rest = rest.replace(t, " ", 1)
        return [_gross(t) for t in treffer] if wo else treffer

    zeiten = nimm(_ZEIT, False)
    if zeiten:
        d["bedingungen"].append("Zeit: " + " ".join(re.sub(r"\s+", " ", z).strip() for z in zeiten))
        d["klassen"].append(ZEIT)
    for wort, bedingung in _WETTER.items():
        if wort in rest.lower():
            d["bedingungen"].append(bedingung)
            d["klassen"].append(NAESSE if wort == "nässe" else TEXT)
            rest = re.sub(wort, " ", rest, flags=re.I)
    for m in list(_FREI.finditer(rest)):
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
    # Gewichte stehen oft schon auf dem Hauptschild (3,5 t): zählen nur zusammen mit anderem Zusatz-Text
    if gewicht and d["klassen"]:
        d["nur_fuer"] += gewicht
    for m in list(_STRECKE.finditer(rest)):
        d["hinweise"].append(f"auf {m.group(1)}")
        d["klassen"].append(STRECKE)
    rest = _STRECKE.sub(" ", rest)
    for m in list(_LAENGE.finditer(rest)):
        halt = "halt" if re.search(r"\bstop\b|\bhalt\b", text, re.I) else ""
        d["hinweise"].append(f"{'Halt ' if halt else ''}in {m.group(1)}")
        d["klassen"].append(ENTFERNUNG)
    rest = _LAENGE.sub(" ", rest)
    # Unter einem Gefahrzeichen ist eine Zahl auf dem Zusatzschild praktisch immer eine Entfernung (1004-30),
    # auch wenn die Einheit nicht gelesen wurde: „800“ -> „in 800 m“
    if hauptschild and ist_gefahrzeichen(hauptschild) and not {ENTFERNUNG, STRECKE} & set(d["klassen"]):
        zahlen = [z for z in _ZAHL.findall(rest) if int(z) >= 50]
        if zahlen:
            d["hinweise"].append(f"in {zahlen[0]} m (Einheit nicht gelesen)")
            d["klassen"].append(ENTFERNUNG)
            rest = _ZAHL.sub(" ", rest)
    worte = [w for w in _WORT.findall(rest) if w.lower() not in HAUPTSCHILD_WOERTER]
    if worte:
        d["hinweise"].append(f"Text: „{_gross(rest)}“")
        if not d["klassen"]:          # Ortsnamen neben einer Entfernung o. Ä. machen kein eigenes Textschild
            d["klassen"].append(TEXT)
    d["klassen"] = list(dict.fromkeys(d["klassen"]))
    return d


def braucht_ocr(e: dict) -> bool:
    """Zusatzschild erkannt, aber keine Klasse über der Schwelle oder eine Schrift-Klasse vorne."""
    if e["zusatz_vorhanden"] < 0.5:
        return False
    return not e["zusatz"] or any(n in SCHRIFT_KLASSEN for n, _ in e["zusatz"])


def ergaenze(e: dict, stuecke: list, regel_fn) -> dict:
    """Ergänzt die Vorhersage e (Demonstrator.vorhersage) um den gedeuteten Text.

    regel_fn(zusatz_klassen, gelesen) -> Regel, z. B. zielgruppen.regel mit festem Hauptschild."""
    d = deute(stuecke, e.get("haupt_klasse", ""))
    e = dict(e)
    e["ocr"] = {"text": d["text"], "klasse": ", ".join(d["klassen"]) or None} if d["text"] else None
    if not d["klassen"]:
        return e
    p = max(c for _, c in stuecke)
    bisher = dict(e["zusatz"])
    if ENTFERNUNG in d["klassen"] and STRECKE in bisher:       # Modell sah eine Strecke: „2 km“ heißt „auf 2 km“
        d["klassen"] = [STRECKE if k == ENTFERNUNG else k for k in d["klassen"]]
        d["hinweise"] = [h.replace("in ", "auf ", 1) if h.startswith(("in ", "Halt in ")) else h
                         for h in d["hinweise"]]
    e["zusatz"] = [(n, q) for n, q in e["zusatz"] if n not in SCHRIFT_KLASSEN and n not in d["klassen"]]
    e["zusatz"] += [(k, max(bisher.get(k, 0.0), p)) for k in d["klassen"]]
    e["zusatz_knapp"] = [(n, q) for n, q in e["zusatz_knapp"] if n not in SCHRIFT_KLASSEN]
    # Die Schrift-Klassen tragen nur allgemeine Platzhalter („nur zu den angegebenen Zeiten“); an ihre Stelle
    # tritt der gedeutete Text.
    ohne_schrift = [n for n, _ in e["zusatz"] if n not in SCHRIFT_KLASSEN
                    and not (n == NAESSE and "bei Nässe" in d["bedingungen"])]
    e["regel"] = regel_fn(ohne_schrift, d)
    return e
