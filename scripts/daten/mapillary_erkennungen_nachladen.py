"""
Lädt die Mapillary-Erkennungen (Objektwert + Rahmen) für alle Fotos, aus denen Ausschnitte stammen.

Für den YOLO-Detektor (scripts/daten/yolo_daten.py) müssen alle Schildmasten eines Fotos markiert sein, nicht nur
der ausgeschnittene. Ergebnis: real_world_mapillary/boxen_alle.json (Bild-ID -> Liste von {wert, box}),
Fortsetzung nach Abbruch möglich. real_world_mapillary/boxen.json bleibt unverändert.

  python scripts/daten/mapillary_erkennungen_nachladen.py [--max 20]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from scripts.daten.scrape_mapillary import mapillary_detection_boxes, mapillary_token  # noqa: E402
from src.data.crop_records import build_records  # noqa: E402

ZIEL = os.path.join("real_world_mapillary", "boxen_alle.json")
ALT = os.path.join("real_world_mapillary", "boxen.json")


def speichern(daten):
    tmp = ZIEL + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(daten, f, ensure_ascii=False)
    os.replace(tmp, ZIEL)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--max", type=int, default=None, help="höchstens so viele neue Abfragen (Probelauf)")
    args = p.parse_args()

    ids = sorted({os.path.splitext(os.path.basename(r["original"]))[0] for r in build_records(allow_unreviewed=True)})
    daten = {}
    if os.path.exists(ZIEL):
        with open(ZIEL, encoding="utf-8") as f:
            daten = json.load(f)
    elif os.path.exists(ALT):
        with open(ALT, encoding="utf-8") as f:
            daten = {k: v for k, v in json.load(f).items() if v and all("box" in d for d in v)}
    offen = [i for i in ids if i not in daten]
    print(f"{len(ids)} Fotos, {len(ids) - len(offen)} schon vorhanden, {len(offen)} fehlen")
    if args.max:
        offen = offen[:args.max]

    token, start, fehler = mapillary_token(), time.time(), 0
    for n, bild_id in enumerate(offen, 1):
        erk = mapillary_detection_boxes(token, bild_id)
        if erk:
            daten[bild_id] = erk
        else:
            fehler += 1
        if n % 50 == 0 or n == len(offen):
            speichern(daten)
            print(f"  {n}/{len(offen)}, ohne Antwort {fehler}, {time.time() - start:.0f} s", flush=True)
    speichern(daten)
    print(f"Fertig: {len(daten)} Fotos mit Erkennungen -> {ZIEL}")


if __name__ == "__main__":
    main()
