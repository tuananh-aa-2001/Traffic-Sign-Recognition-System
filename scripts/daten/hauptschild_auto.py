"""
Hauptschild für gerettete Ausschnitte (mapillary_haupt = 'unbekannt') automatisch mit Modell A labeln.

Nur Vorhersagen ab --schwelle werden übernommen und wie beim Nachlabeln von Hand an
crops/hauptschild_nachgelabelt.csv angehängt (Spalte zeit mit Vermerk "Modell A, p=..."). Der Rest bleibt
offen für scripts/daten/hauptschild_nachlabeln.py. Zur Kontrolle entsteht ein Kontaktbogen der übernommenen
Ausschnitte mit dem vorhergesagten Label.

Die Schwelle wird auf den nachgelabelten Testausschnitten geeicht (KI-Assistent per Kontaktbogen, nie im Training):
  python scripts/daten/hauptschild_auto.py --eichen
  python scripts/daten/hauptschild_auto.py --split train --schwelle 0.9
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # Projektordner (src/)
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
import argparse
import csv
import os
import time

import cv2
import numpy as np

from hauptschild_nachlabeln import KEINE, items
from src.data.crop_records import NACHGELABELT, load_nachgelabelt
from src.demo.vorhersage import Demonstrator


def lade_rgb(pfad):
    bgr = cv2.imdecode(np.fromfile(pfad, np.uint8), cv2.IMREAD_COLOR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def vorhersagen(demo, liste):
    import torch
    erg = []
    for r in liste:
        x, _ = demo._eingabe(lade_rgb(r["crop"]))
        with torch.no_grad():
            p = torch.softmax(demo.model(x)["haupt"][0], 0)
        k = int(p.argmax())
        erg.append((demo.haupt_klassen[k], float(p[k])))
    return erg


def eichen(demo):
    done = load_nachgelabelt()
    liste = [r for r in items("test") if done.get(r["crop"], KEINE) != KEINE]
    erg = vorhersagen(demo, liste)
    print(f"{len(liste)} nachgelabelte Testausschnitte (nie im Training)")
    print(f"{'Schwelle':>8} {'übernommen':>11} {'davon richtig':>14}")
    for s in (0.0, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
        sel = [(r, h) for r, (h, p) in zip(liste, erg) if p >= s]
        ok = sum(done[r["crop"]] == h for r, h in sel)
        print(f"{s:8.2f} {len(sel):5d} ({len(sel) / len(liste):4.0%}) {ok:6d} ({ok / max(len(sel), 1):6.1%})")


def kontaktbogen(eintraege, pfad, kachel=200, spalten=8):
    eintraege = eintraege[:24]
    zeilen = (len(eintraege) + spalten - 1) // spalten
    bogen = np.full((zeilen * (kachel + 36), spalten * kachel, 3), 255, np.uint8)
    for i, (r, h, p) in enumerate(eintraege):
        img = cv2.imdecode(np.fromfile(r["crop"], np.uint8), cv2.IMREAD_COLOR)
        f = kachel / max(img.shape[:2])
        img = cv2.resize(img, (max(1, int(img.shape[1] * f)), max(1, int(img.shape[0] * f))))
        y, x = (i // spalten) * (kachel + 36), (i % spalten) * kachel
        bogen[y:y + img.shape[0], x:x + img.shape[1]] = img
        cv2.putText(bogen, f"{i + 1} {h[:18]}", (x + 2, y + kachel + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        cv2.putText(bogen, f"p={p:.2f}", (x + 2, y + kachel + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 160), 1)
    cv2.imencode(".png", bogen)[1].tofile(pfad)


def main(args):
    demo = Demonstrator(args.modell)
    if args.eichen:
        return eichen(demo)
    done = load_nachgelabelt()
    liste = [r for r in items(args.split) if r["crop"] not in done]
    if not liste:
        return print("Keine offenen Ausschnitte.")
    erg = vorhersagen(demo, liste)
    sicher = [(r, h, p) for r, (h, p) in zip(liste, erg) if p >= args.schwelle]
    print(f"{len(liste)} offene Ausschnitte, {len(sicher)} mit p >= {args.schwelle} übernommen, "
          f"{len(liste) - len(sicher)} bleiben für hauptschild_nachlabeln.py.")
    if args.trocken:
        for r, h, p in sicher:
            print(f"  {p:.2f} {h:30s} {r['crop']}")
    else:
        neu = not os.path.exists(NACHGELABELT)
        with open(NACHGELABELT, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if neu:
                w.writerow(["crop", "haupt_synset", "zeit"])
            for r, h, p in sicher:
                w.writerow([r["crop"], h, f"{time.strftime('%Y-%m-%d %H:%M:%S')} (Modell A, p={p:.2f})"])
    if sicher and args.bogen:
        kontaktbogen(sicher, args.bogen)
        print(f"Kontaktbogen (höchstens 24): {args.bogen}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Hauptschild geretteter Ausschnitte mit Modell A labeln")
    p.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    p.add_argument("--split", choices=["test", "train", "alle"], default="train")
    p.add_argument("--schwelle", type=float, default=0.9)
    p.add_argument("--eichen", action="store_true", help="Genauigkeit je Schwelle auf nachgelabelten Testausschnitten")
    p.add_argument("--trocken", action="store_true", help="nur anzeigen, nichts schreiben")
    p.add_argument("--bogen", default=None, help="PNG-Pfad für einen Kontaktbogen der übernommenen Ausschnitte")
    main(p.parse_args())
