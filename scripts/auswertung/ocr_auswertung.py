"""
Texterkennung (src/demo/ocr.py) auf den echten Testausschnitten: Zusatzzeichen exakt mit und ohne OCR-Stufe.

  python scripts/auswertung/ocr_auswertung.py [--ausgabe results/ocr/ergebnis.json]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import cv2  # noqa: E402

from src.data.crop_records import build_records  # noqa: E402
from src.demo.ocr import SCHRIFT_KLASSEN, TextLeser, braucht_ocr, ergaenze  # noqa: E402
from src.demo.vorhersage import Demonstrator  # noqa: E402
from src.utils.zielgruppen import ist_gefahrzeichen, regel  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
p.add_argument("--ausgabe", default=os.path.join("results", "ocr", "ergebnis.json"))
a = p.parse_args()

demo, leser = Demonstrator(a.modell), TextLeser()
test = [r for r in build_records() if r["split"] == "test" and os.path.exists(r["crop"])]
n = ohne = mit = ausgeloest = 0
schrift = {"n": 0, "ohne": 0, "mit": 0}
geaendert = []
for r in test:
    soll = set() if r["klassen"] == ["keins"] else set(r["klassen"])
    rgb = cv2.cvtColor(cv2.imread(r["crop"]), cv2.COLOR_BGR2RGB)
    e = demo.vorhersage(rgb)
    vorher = {k for k, _ in e["zusatz"]}
    nachher = vorher
    if braucht_ocr(e):
        ausgeloest += 1
        e2 = ergaenze(e, leser.lies(rgb), lambda z, g: regel(e["haupt_klasse"], z, ist_gefahrzeichen(e["haupt_klasse"]), g))
        nachher = {k for k, _ in e2["zusatz"]}
        if nachher != vorher:
            geaendert.append({"crop": r["crop"], "soll": sorted(soll), "vorher": sorted(vorher),
                              "nachher": sorted(nachher), "gelesen": (e2["ocr"] or {}).get("text")})
    n += 1
    ohne += vorher == soll
    mit += nachher == soll
    if soll & SCHRIFT_KLASSEN:
        schrift["n"] += 1
        schrift["ohne"] += vorher == soll
        schrift["mit"] += nachher == soll
erg = {"n": n, "exakt_ohne_ocr": round(ohne / n, 4), "exakt_mit_ocr": round(mit / n, 4), "ocr_ausgeloest": ausgeloest,
       "schrift_klassen_im_test": schrift, "geaendert": geaendert}
os.makedirs(os.path.dirname(a.ausgabe), exist_ok=True)
json.dump(erg, open(a.ausgabe, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(f"{n} Testausschnitte, OCR ausgelöst bei {ausgeloest}")
print(f"Zusatz exakt: ohne OCR {ohne / n:.3f}, mit OCR {mit / n:.3f}")
print(f"Schilder mit Text/Zeit/Entfernung/andere im Test: {schrift}")
for g in geaendert:
    print(" ", g["soll"], "|", g["vorher"], "->", g["nachher"], "|", g["gelesen"])
