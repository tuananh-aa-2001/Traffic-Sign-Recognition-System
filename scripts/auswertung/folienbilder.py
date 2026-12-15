"""Bilder für Zwischen- und Abschlusspräsentation aus echten Testfotos (Mapillary, CC BY-SA 4.0).

  praesentationen/bilder/ausschnitte.png    6 echte Test-Ausschnitte mit Zusatzzeichen (Folie Daten)
  praesentationen/bilder/beispiel_*.png     Ausschnitt mit Vorhersage und Label (Folie Ergebnis)
  praesentationen/bilder/demo.png           Ausschnitt mit Ausgabe des Demonstrators (Abschluss, Folie Demonstrator)

  python scripts/auswertung/folienbilder.py --modell models/multitask/modell.pth
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data.crop_records import build_records
from src.data.multitask_data import letterbox
from src.demo.vorhersage import Demonstrator, lesbar

ZIEL = os.path.join("praesentationen", "bilder")
STREIFEN = ["Rad frei", "LKW", "Schwerbehinderte", "Pfeil rechts", "Länge einer Strecke", "Bus frei"]
PFEILE = {"Pfeil links", "Pfeil rechts", "Pfeile beidseitig"}


def lade(pfad):
    return cv2.cvtColor(cv2.imdecode(np.fromfile(pfad, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def groesse(r):
    x0, y0, x1, y1 = r["box"]
    return (x1 - x0) * (y1 - y0)


def schild_text(haupt, zusatz):
    return f"{haupt} + {', '.join(zusatz)}" if zusatz else f"{haupt}, kein Zusatzzeichen"


def beispiel(demo, r, datei):
    rgb = lade(r["crop"])
    e = demo.vorhersage(rgb)
    fig = plt.figure(figsize=(6, 3), dpi=200)
    ax = fig.add_axes((0, 0, 0.5, 1))
    ax.imshow(letterbox(rgb, 256))
    ax.axis("off")
    zusatz_modell = [k for k, _ in e["zusatz"]]
    if not zusatz_modell and e["zusatz_vorhanden"] >= 0.5 and e["zusatz_knapp"]:
        k, p = e["zusatz_knapp"][0]          # Zusatzschild gesehen, aber kein Zeichen über der Schwelle
        zusatz_modell = ["Zusatzschild erkannt,", f"{k} unsicher ({p * 100:.0f} %)"]
    zusatz_modell = zusatz_modell or ["kein Zusatzzeichen"]
    zusatz_label = [k for k in r["klassen"] if k != "keins"] or ["kein Zusatzzeichen"]
    haupt_label = lesbar(r["haupt_synset"]) if r["haupt_synset"] else "?"
    for y, kopf, zeilen in ((0.9, "Modell", [e["haupt"][0][0]] + zusatz_modell),
                            (0.45, "Label", [haupt_label] + zusatz_label)):
        fig.text(0.54, y, kopf, fontsize=12, fontweight="bold", va="top")
        fig.text(0.54, y - 0.09, "\n".join(zeilen), fontsize=12, va="top", linespacing=1.4)
    fig.savefig(os.path.join(ZIEL, datei), bbox_inches="tight")
    plt.close(fig)
    return e


def demo_bild(demo, test, datei="demo.png"):
    """Größter Testausschnitt Überholverbot + LKW, Bus, Anhänger, den das Modell vollständig richtig erkennt,
    mit der Ausgabe des Demonstrators: Erkennung, Regel und Zielgruppe."""
    for r in sorted((r for r in test if r["haupt_synset"] == "Ueberholverbot" and r["klassen"] == ["LKW, Bus, Anhänger"]),
                    key=groesse, reverse=True):
        rgb = lade(r["crop"])
        e = demo.vorhersage(rgb)
        if e["haupt"][0][0] == lesbar(r["haupt_synset"]) and [k for k, _ in e["zusatz"]] == r["klassen"]:
            break
    else:
        raise SystemExit("kein passender Testausschnitt für demo.png")
    g = e["regel"]
    fig = plt.figure(figsize=(7, 3), dpi=200)
    ax = fig.add_axes((0, 0, 0.36, 1))
    ax.imshow(letterbox(rgb, 256))
    ax.axis("off")
    zeilen = [("Hauptschild", f"{e['haupt'][0][0]} ({e['haupt'][0][1]:.0%})"),
              ("Zusatzzeichen", ", ".join(f"{k} ({p:.0%})" for k, p in e["zusatz"])),
              ("gilt nur für", ", ".join(g["gilt_fuer"])),
              ("nicht betroffen", ", ".join(g["nicht_betroffen"]))]
    for i, (kopf, wert) in enumerate(zeilen):
        y = 0.88 - i * 0.22
        fig.text(0.4, y, kopf, fontsize=11, fontweight="bold", va="top")
        fig.text(0.4, y - 0.08, wert, fontsize=11, va="top")
    fig.savefig(os.path.join(ZIEL, datei), bbox_inches="tight")
    plt.close(fig)
    print("Demo:", r["crop"], g["text"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    a = ap.parse_args()
    os.makedirs(ZIEL, exist_ok=True)
    test = [r for r in build_records(allow_unreviewed=True) if r["split"] == "test" and r["geprueft"]]

    # Streifen: je Klasse der größte Ausschnitt mit genau diesem einen Zusatzzeichen
    fig, ax = plt.subplots(1, len(STREIFEN), figsize=(12, 2.4), dpi=200)
    for a_, k in zip(ax, STREIFEN):
        r = max((r for r in test if r["klassen"] == [k] and r["haupt_synset"]), key=groesse)
        a_.imshow(letterbox(lade(r["crop"]), 256))
        a_.set_title(k, fontsize=11)
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(ZIEL, "ausschnitte.png"), bbox_inches="tight")
    plt.close(fig)

    # Beispiele: ein Pfeil richtig erkannt, ein Pfeil übersehen (jeweils der größte passende Ausschnitt)
    demo = Demonstrator(a.modell)
    kandidaten = sorted((r for r in test if PFEILE & set(r["klassen"]) and r["haupt_synset"]), key=groesse, reverse=True)
    richtig = falsch = None
    for r in kandidaten:
        e = demo.vorhersage(lade(r["crop"]))
        erkannt = {k for k, _ in e["zusatz"]}
        if richtig is None and erkannt == set(r["klassen"]):
            richtig = r
        # übersehen: Hauptschild und übrige Zusatzzeichen richtig, nur der Pfeil fehlt
        if (falsch is None and not (PFEILE & erkannt) and e["haupt"][0][0] == lesbar(r["haupt_synset"])
                and erkannt == set(r["klassen"]) - PFEILE):
            falsch = r
        if richtig and falsch:
            break
    beispiel(demo, richtig, "beispiel_richtig.png")
    beispiel(demo, falsch, "beispiel_falsch.png")
    demo_bild(demo, test)
    print("richtig:", richtig["crop"], richtig["klassen"], "| übersehen:", falsch["crop"], falsch["klassen"])


if __name__ == "__main__":
    main()
