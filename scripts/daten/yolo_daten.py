"""
Trainingsdaten für einen YOLO-Detektor "Schildmast" aus den echten Mapillary-Fotos.

Jeder Ausschnitt in crops/labels.csv hat seinen Rahmen im Originalfoto (x0, y0, x1, y1). Ausgeschnitten wurde aber
meist nur ein Mast je Foto; die übrigen Masten kommen aus den Mapillary-Erkennungen
(real_world_mapillary/boxen_alle.json, scripts/daten/mapillary_erkennungen_nachladen.py): Einzelschilder, die
untereinander hängen, werden zu einem Mast zusammengefasst und so breit gerandet wie die eigenen Ausschnitte.
Alle Masten eines Fotos werden zu einem YOLO-Label (eine Klasse). Aufteilung nach Ort wie beim Multi-Task-Modell: Test = Aachen/Eifel/Köln,
Validierung = real_val_regionen aus configs/multitask.yaml, Rest Training. Ein Foto liegt nie in zwei Teilen.

  python scripts/daten/yolo_daten.py                 # -> data/yolo/{images,labels}/{train,val,test}, data.yaml
  python scripts/daten/yolo_daten.py --bogen         # zusätzlich Kontaktbogen mit eingezeichneten Rahmen
"""

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.data.crop_records import build_records  # noqa: E402


ERKENNUNGEN = [os.path.join("real_world_mapillary", "boxen_alle.json"), os.path.join("real_world_mapillary", "boxen.json")]
SCHILD_GRUPPEN = ("regulatory", "warning", "complementary", "information")
SCHILD_WERTE = ("object--traffic-sign--front", "object--traffic-sign--information-parking",
                "object--traffic-sign--temporary-front")
RAND_X, RAND_Y = 0.12, 0.10      # Median-Rand der eigenen Ausschnitte um die Mapillary-Schilder (gemessen an 822)


def ist_schild(wert):
    """Verkehrszeichen von vorn; keine Rückseiten und keine Wegweiser."""
    return wert.split("--")[0] in SCHILD_GRUPPEN or wert in SCHILD_WERTE


def zu_masten(schilder):
    """Einzelschilder (Pixelrahmen) zu Masten zusammenfassen: gleiche Spalte, kleiner senkrechter Abstand."""
    eltern = list(range(len(schilder)))

    def wurzel(i):
        while eltern[i] != i:
            eltern[i] = eltern[eltern[i]]
            i = eltern[i]
        return i

    for i, a in enumerate(schilder):
        for j in range(i + 1, len(schilder)):
            b = schilder[j]
            ueberlapp_x = min(a[2], b[2]) - max(a[0], b[0])
            luecke_y = max(a[1], b[1]) - min(a[3], b[3])
            if ueberlapp_x >= 0.5 * min(a[2] - a[0], b[2] - b[0]) and \
                    luecke_y <= 1.0 * min(a[3] - a[1], b[3] - b[1]):
                eltern[wurzel(i)] = wurzel(j)
    gruppen = defaultdict(list)
    for i, s in enumerate(schilder):
        gruppen[wurzel(i)].append(s)
    masten = []
    for g in gruppen.values():
        x0, y0 = min(s[0] for s in g), min(s[1] for s in g)
        x1, y1 = max(s[2] for s in g), max(s[3] for s in g)
        w, h = x1 - x0, y1 - y0
        masten.append((round(x0 - RAND_X * w), round(y0 - RAND_Y * h), round(x1 + RAND_X * w), round(y1 + RAND_Y * h)))
    return masten


def lade_erkennungen():
    for pfad in ERKENNUNGEN:
        if os.path.exists(pfad):
            with open(pfad, encoding="utf-8") as f:
                return json.load(f)
    return {}


def fotos_mit_rahmen(val_regionen):
    """Originalfoto -> Split, eigene Rahmen und Rahmen aus Mapillary (in Pixeln des Originals)."""
    fotos = defaultdict(lambda: {"split": None, "eigen": set(), "mapillary": None})
    for r in build_records(allow_unreviewed=True):
        split = r["split"] if r["split"] == "test" else ("val" if r["region"] in val_regionen else "train")
        f = fotos[r["original"]]
        f["split"] = f["split"] or split
        f["eigen"].add(r["box"])
    erkennungen = lade_erkennungen()
    for name, f in fotos.items():
        erk = erkennungen.get(os.path.splitext(os.path.basename(name))[0])
        if erk is not None:
            f["mapillary"] = [tuple(d["box"]) for d in erk if "box" in d and ist_schild(d["wert"])]
    return fotos


def alle_rahmen(f, w, h):
    """Eigene Rahmen plus Mapillary-Masten, die nicht schon in einem eigenen Rahmen liegen."""
    rahmen = list(f["eigen"])
    if f["mapillary"]:
        schilder = [(x0 * w, y0 * h, x1 * w, y1 * h) for x0, y0, x1, y1 in f["mapillary"]]
        for m in zu_masten(schilder):
            cx, cy = (m[0] + m[2]) / 2, (m[1] + m[3]) / 2
            if not any(e[0] <= cx <= e[2] and e[1] <= cy <= e[3] for e in f["eigen"]):
                rahmen.append(m)
    return rahmen


def yolo_zeile(box, w, h):
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    return f"0 {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ziel", default=os.path.join("data", "yolo"))
    p.add_argument("--breite", type=int, default=1280, help="Fotos auf diese Breite verkleinern")
    p.add_argument("--max", type=int, default=None, help="höchstens so viele Fotos (Probelauf)")
    p.add_argument("--min-hoehe", type=int, default=12,
                   help="Mapillary-Masten, die nach dem Verkleinern niedriger sind, grau übermalen statt labeln")
    p.add_argument("--qualitaet", type=int, default=80, help="JPEG-Qualität")
    p.add_argument("--bogen", action="store_true", help="Kontaktbogen mit 24 Fotos und Rahmen")
    args = p.parse_args()

    with open(os.path.join("configs", "multitask.yaml"), encoding="utf-8") as f:
        val_regionen = set(yaml.safe_load(f)["data"]["real_val_regionen"])
    fotos = fotos_mit_rahmen(val_regionen)
    namen = sorted(fotos)
    if args.max:
        namen = random.Random(0).sample(namen, min(args.max, len(namen)))

    if os.path.isdir(args.ziel):
        shutil.rmtree(args.ziel)
    zahl, rahmen_zahl, eigen_zahl, ohne_erk, hoehen, grau = Counter(), Counter(), Counter(), 0, [], 0
    for name in namen:
        f = fotos[name]
        if not os.path.exists(name):
            continue
        im = Image.open(name).convert("RGB")
        w, h = im.size
        rahmen = sorted(set(alle_rahmen(f, w, h)))
        ohne_erk += f["mapillary"] is None
        if w > args.breite:
            im = im.resize((args.breite, round(h * args.breite / w)), Image.LANCZOS)
        faktor = im.size[1] / h
        # Winzige Mapillary-Masten (weit weg) taugen nicht für Modell A: grau übermalen, damit sie weder als
        # Ziel noch als Hintergrund gelernt werden. Eigene Ausschnitte bleiben immer.
        klein = [b for b in rahmen if b not in f["eigen"] and (b[3] - b[1]) * faktor < args.min_hoehe]
        if klein:
            d = ImageDraw.Draw(im)
            for b in klein:
                d.rectangle([b[0] * faktor, b[1] * faktor, b[2] * faktor, b[3] * faktor], fill=(114, 114, 114))
            rahmen = [b for b in rahmen if b not in klein]
            grau += len(klein)
        stamm = os.path.splitext(os.path.basename(name))[0]
        for teil in ("images", "labels"):
            os.makedirs(os.path.join(args.ziel, teil, f["split"]), exist_ok=True)
        im.save(os.path.join(args.ziel, "images", f["split"], stamm + ".jpg"), quality=args.qualitaet)
        with open(os.path.join(args.ziel, "labels", f["split"], stamm + ".txt"), "w", encoding="utf-8") as out:
            out.write("\n".join(yolo_zeile(b, w, h) for b in rahmen) + "\n")
        zahl[f["split"]] += 1
        rahmen_zahl[f["split"]] += len(rahmen)
        eigen_zahl[f["split"]] += len(f["eigen"])
        hoehen += [(b[3] - b[1]) * im.size[1] / h for b in rahmen]

    with open(os.path.join(args.ziel, "data.yaml"), "w", encoding="utf-8") as out:
        yaml.safe_dump({"path": os.path.abspath(args.ziel).replace("\\", "/"), "train": "images/train", "val": "images/val", "test": "images/test",
                        "names": {0: "schildmast"}}, out, allow_unicode=True, sort_keys=False)
    groesse = sum(os.path.getsize(os.path.join(d, n)) for d, _, ns in os.walk(args.ziel) for n in ns)
    for s in ("train", "val", "test"):
        print(f"{s}: {zahl[s]} Fotos, {rahmen_zahl[s]} Rahmen, davon {eigen_zahl[s]} eigene Ausschnitte")
    print(f"Fotos ohne Mapillary-Erkennungen (nur eigene Rahmen): {ohne_erk}; grau übermalt: {grau} winzige Masten")
    hoehen.sort()
    if hoehen:
        print(f"Rahmenhöhe nach Verkleinern: Median {hoehen[len(hoehen) // 2]:.0f} px, "
              f"10 % unter {hoehen[len(hoehen) // 10]:.0f} px")
    print(f"Größe: {groesse / 1e6:.1f} MB -> {args.ziel}")

    if args.bogen:
        bogen(args.ziel)


def bogen(ziel, n=24, kachel=(400, 225)):
    bilder = sorted(os.listdir(os.path.join(ziel, "images", "train")))
    auswahl = random.Random(1).sample(bilder, min(n, len(bilder)))
    blatt = Image.new("RGB", (kachel[0] * 4, kachel[1] * ((len(auswahl) + 3) // 4)), "white")
    for i, name in enumerate(auswahl):
        im = Image.open(os.path.join(ziel, "images", "train", name))
        w, h = im.size
        d = ImageDraw.Draw(im)
        with open(os.path.join(ziel, "labels", "train", name[:-4] + ".txt"), encoding="utf-8") as f:
            for z in f.read().split("\n"):
                if z.strip():
                    _, cx, cy, bw, bh = map(float, z.split())
                    d.rectangle([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h],
                                outline=(255, 0, 255), width=4)
        blatt.paste(im.resize(kachel), ((i % 4) * kachel[0], (i // 4) * kachel[1]))
    pfad = os.path.join(ziel, "_bogen.png")
    blatt.save(pfad)
    print("Kontaktbogen:", pfad)


if __name__ == "__main__":
    main()
