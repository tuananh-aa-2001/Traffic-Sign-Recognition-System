"""
Einzelne Synset-Klassen mit Masken laden (Hauptschilder für synthetische_zusatzbilder.py).

Liest zuerst nur die Textspalten und dann nur Bild und Maske der Zeilengruppen mit den gewünschten Klassen.
Ergebnis: data/synset/auswahl_bilder.npy, auswahl_klassen.npy (1 = Hauptschild), auswahl_labels.csv

  python scripts/daten/synset_auswahl.py BeginnUmweltzone Arbeitsstelle --je-klasse 40
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # Projektordner (src/)
import argparse
import csv
import io
import os

import numpy as np
from PIL import Image

from scripts.daten.prepare_synset import HF_URL, OUT_DIR, letterbox, letterbox_karte, open_parquet
from src.data.segmentation import seg_zu_klassen


def main(a):
    bilder, karten, reihen = [], [], []
    ziel = os.path.join(OUT_DIR, "auswahl_")
    if a.anhaengen:
        bilder, karten = list(np.load(ziel + "bilder.npy")), list(np.load(ziel + "klassen.npy"))
        with open(ziel + "labels.csv", encoding="utf-8") as f:
            reihen = [list(r.values()) for r in csv.DictReader(f)]
        a.klassen = [k for k in a.klassen if k not in {r[1] for r in reihen}]
    pf = open_parquet(a.quelle or HF_URL.format(split=a.split))
    wahl, zahl = {}, dict.fromkeys(a.klassen, 0)
    for g in range(pf.metadata.num_row_groups):
        namen = pf.read_row_group(g, columns=["class_name"]).column(0).to_pylist()
        for i, n in enumerate(namen):
            if n in zahl and zahl[n] < a.je_klasse:
                wahl.setdefault(g, []).append(i)
                zahl[n] += 1
    print(f"{pf.metadata.num_row_groups} Zeilengruppen, {len(wahl)} davon nötig; {zahl}", flush=True)
    for g, zeilen in wahl.items():
        t = pf.read_row_group(g, columns=["image", "mask", "segmentation", "class_name", "lower_sign"])
        for r in t.take(zeilen).to_pylist():
            auf = lambda k, m: Image.open(io.BytesIO(r[k]["bytes"])).convert(m)
            karte = seg_zu_klassen(np.asarray(auf("segmentation", "RGB")), np.asarray(auf("mask", "L")))
            bilder.append(np.asarray(letterbox(auf("image", "RGB"), a.groesse)))
            karten.append(np.asarray(letterbox_karte(Image.fromarray(karte), a.groesse)))
            reihen.append([len(reihen), r["class_name"], r["lower_sign"]])
        print(f"  Zeilengruppe {g}: {len(reihen)} Bilder", flush=True)
    os.makedirs(OUT_DIR, exist_ok=True)
    np.save(os.path.join(OUT_DIR, "auswahl_bilder.npy"), np.stack(bilder))
    np.save(os.path.join(OUT_DIR, "auswahl_klassen.npy"), np.stack(karten))
    with open(os.path.join(OUT_DIR, "auswahl_labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index", "hauptschild", "unten"])
        w.writerows(reihen)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("klassen", nargs="+")
    p.add_argument("--je-klasse", type=int, default=40)
    p.add_argument("--split", choices=["train", "validation"], default="validation")
    p.add_argument("--anhaengen", action="store_true", help="vorhandene Auswahl ergänzen statt ersetzen")
    p.add_argument("--quelle", default=None)
    p.add_argument("--groesse", type=int, default=128)
    main(p.parse_args())
