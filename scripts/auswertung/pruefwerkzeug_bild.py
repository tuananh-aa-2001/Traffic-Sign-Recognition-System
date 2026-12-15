"""
Screenshot des Prüfwerkzeugs (scripts/daten/review_crops.py) für die Präsentation, ohne Fenster und ohne zu speichern:
zeichnet die Ansicht eines bereits geprüften Trainingsausschnitts nach praesentationen/bilder/pruefwerkzeug.png.

  python scripts/auswertung/pruefwerkzeug_bild.py [--crop crops/mapillary/<id>.jpg]
"""
import os as _os, sys as _sys
_WURZEL = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path[:0] = [_WURZEL, _os.path.join(_WURZEL, "scripts", "daten")]
import argparse
import os

import cv2

import review_crops as rc

ZIEL = os.path.join("praesentationen", "bilder", "pruefwerkzeug.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--crop", default=None, help="Ausschnitt; Standard: erster geprüfter mit zwei Zusatzzeichen")
    args = parser.parse_args()
    mapping = rc.load_mapping()
    done = rc.load_reviews()
    items = rc.load_items(argparse.Namespace(split="train", mit_none=False), mapping)
    if args.crop:
        idx = next(i for i, it in enumerate(items) if os.path.normpath(it["crop"]) == os.path.normpath(args.crop))
    else:
        idx = next(i for i, it in enumerate(items) if it["crop"] in done
                   and len(done[it["crop"]]["zusatz_klassen"].split("|")) == 2 and os.path.exists(it["original"]))
    item = items[idx]
    synset_of_class = {name: next((mapping[v]["synset_wert"] for v in vals if v in mapping and mapping[v]["synset_wert"]), "")
                       for name, vals in rc.KLASSEN}
    state = {"klassen": done[item["crop"]]["zusatz_klassen"].split("|"), "haupt_falsch": False, "plus": False}
    bild = rc.render(item, state, idx, len(items), synset_of_class)
    cv2.imwrite(ZIEL, bild)
    print(f"{ZIEL}: {item['crop']} ({' + '.join(state['klassen'])})")


if __name__ == "__main__":
    main()
