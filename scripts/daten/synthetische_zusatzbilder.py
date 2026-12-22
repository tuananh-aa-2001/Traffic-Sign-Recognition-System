"""
Synthetische Bilder mit Haupt- und Zusatzzeichen erzeugen.

Das Hauptschild wird aus einem Synset-Bild freigestellt (Synset-Maske), das Zusatzzeichen aus einer
SVG-Vorlage (Wikimedia Commons, gemeinfrei) gerendert und darunter gesetzt. Hintergrund sind Ausschnitte
aus Mapillary-Fotos der Trainingsregionen, nie aus Test- oder Validierungsregionen. Dazu kommen Bilder ohne
Zusatzzeichen ("keins"), damit das Netz nicht lernt: künstliches Bild = Zusatzzeichen.

  data/zusatz_vorlagen/*.svg        Vorlagen; die PNG daneben rendert Microsoft Edge einmalig
  <ziel>/*.jpg, <ziel>/labels.csv   Bilder und Labels

  python scripts/daten/synthetische_zusatzbilder.py --je-klasse 8 --bogen
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # Projektordner (src/)
import argparse
import csv
import functools
import json
import os
import pathlib
import re
import subprocess
from collections import Counter

import cv2
import numpy as np
import yaml

from src.data.crop_records import build_records

VORLAGEN = os.path.join("data", "zusatz_vorlagen")
with open(os.path.join("configs", "zusatz_vorlagen.json"), encoding="utf-8") as _f:
    KLASSEN = json.load(_f)["klassen"]        # Klasse -> {Vorlage: Anteil}, Anteile geschätzt an echten Trainingsfotos
NUR_UNTER = {                                 # sinnvoll nur unter diesen Hauptschildern
    "Umweltzone frei": {"BeginnUmweltzone"},  # Mapillary nennt das Umweltzonen-Schild teils "Überholverbot"
    "Abknickende Vorfahrt": {"Vorfahrtsstrasse", "VorfahrtGewaehren", "Stop"},
}
ZAHL_VORLAGEN = {"1001-30": "pfeile", "1001-31": "pfeile",   # Vorlagen mit fester Zahl: Zahl wird neu gesetzt
                 **{f"1004-3{i}": "frei" for i in (0, 2, 3, 4, 5)}}
METER = [50, 70, 80, 100, 120, 150, 200, 250, 300, 400, 500, 600, 700, 800]
KILOMETER = ["1", "1,2", "1,5", "2", "2,5", "3", "3,5", "4", "5", "6", "7,5", "8", "10", "12", "14,5"]
SCHRIFT = r"C:\Windows\Fonts\bahnschrift.ttf"   # Bahnschrift folgt der DIN 1451 der Verkehrszeichen
EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
BREITE = 600                                  # Arbeitsauflösung der Vorlagen
H = 256                                       # Breite des Hauptschilds beim Zusammensetzen


def imread(pfad, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(pfad, np.uint8), flags)


def imwrite(pfad, bild, qualitaet=95):
    cv2.imencode(os.path.splitext(pfad)[1], bild, [cv2.IMWRITE_JPEG_QUALITY, qualitaet] if pfad.endswith(".jpg") else [])[1].tofile(pfad)


@functools.lru_cache(maxsize=None)
def vorlage(name):
    """Vorlage als BGRA; die SVG wird beim ersten Mal mit Edge gerendert."""
    svg, png = (os.path.join(VORLAGEN, name + e) for e in (".svg", ".png"))
    if not os.path.exists(png):
        text = open(svg, encoding="utf-8").read()
        kopf = re.search(r"<svg[^>]*>", text, re.S).group(0)
        box = re.search(r'viewBox="([^"]+)"', kopf)
        if box:
            b, h = map(float, re.split(r"[ ,]+", box.group(1).strip())[2:])
        else:
            b, h = (float(re.search(rf'\b{k}="([\d.]+)', kopf).group(1)) for k in ("width", "height"))
        hoehe = round(BREITE * h / b)
        html = os.path.abspath(os.path.join(VORLAGEN, "_render.html"))
        with open(html, "w", encoding="utf-8") as f:
            f.write(f'<body style="margin:0;overflow:hidden"><img src="{name}.svg" '
                    f'style="display:block;width:{BREITE}px;height:{hoehe}px">')
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1",
                        "--default-background-color=00000000", f"--window-size={BREITE},{hoehe}",
                        f"--screenshot={os.path.abspath(png)}", pathlib.Path(html).as_uri()],
                       check=True, capture_output=True, timeout=60)
        os.remove(html)
    return imread(png, cv2.IMREAD_UNCHANGED)


class Hauptschilder:
    """Freigestellte Hauptschilder aus Synset (RGB-Arrays, Maske: Klasse 1)."""

    def __init__(self, split):
        basis = os.path.join("data", "synset", split)
        self.bilder = np.load(basis + "_bilder.npy", mmap_mode="r")
        self.masken = np.load(basis + "_klassen.npy", mmap_mode="r")
        with open(basis + "_labels.csv", encoding="utf-8") as f:
            self.namen = [r["hauptschild"] for r in csv.DictReader(f)]
        self.index = {}
        for i, n in enumerate(self.namen):
            self.index.setdefault(n, []).append(i)

    def ziehen(self, rng, haeufigkeit):
        """Hauptschild so oft ziehen, wie es auf echten Trainingsfotos über diesem Zusatzzeichen hängt."""
        namen = [n for n in haeufigkeit if n in self.index]
        p = np.array([haeufigkeit[n] for n in namen], float)
        while True:
            i = int(rng.choice(self.index[namen[int(rng.choice(len(namen), p=p / p.sum()))]]))
            m = (np.asarray(self.masken[i]) == 1).astype(np.uint8)
            n, teile, stat, _ = cv2.connectedComponentsWithStats(m)
            if n < 2:
                continue
            k = 1 + int(np.argmax(stat[1:, cv2.CC_STAT_AREA]))
            x, y, b, h, flaeche = stat[k]
            if flaeche < 1500 or x == 0 or y == 0 or x + b >= m.shape[1] or y + h >= m.shape[0] or h > 1.6 * b:
                continue                                          # zu klein, angeschnitten oder extrem schräg
            bild = cv2.cvtColor(np.asarray(self.bilder[i]), cv2.COLOR_RGB2BGR)[y:y + h, x:x + b]
            hellig = bild[teile[y:y + h, x:x + b] == k].mean(1)
            if np.percentile(hellig, 95) - np.percentile(hellig, 5) < 70 or np.percentile(hellig, 50) > 235:
                continue                                          # kaum Kontrast oder überbelichtet
            maske = cv2.erode((teile == k).astype(np.uint8), np.ones((2, 2)))[y:y + h, x:x + b] * 255
            return self.namen[i], bild, maske, (flaeche / (b * h) < 0.65                # Dreieck füllt seine Box nur halb
                                                      and self.namen[i] != "Vorfahrtsstrasse")


class Hintergruende:
    """Zufällige Ausschnitte ohne Schild aus Fotos der Trainingsregionen."""

    def __init__(self, train):
        erlaubt = {r["crop"].replace("\\", "/") for r in train}
        self.boxen, originale = {}, set()
        with open(os.path.join("crops", "labels.csv"), encoding="utf-8") as f:
            for r in csv.DictReader(f):
                self.boxen.setdefault(r["original"], []).append([int(float(r[k])) for k in ("x0", "y0", "x1", "y1")])
                if r["crop"].replace("\\", "/") in erlaubt and os.path.exists(r["original"]):
                    originale.add(r["original"])
        self.originale = sorted(originale)
        self.speicher = {}

    def ziehen(self, rng, b, h):
        while True:
            o = self.originale[int(rng.integers(len(self.originale)))]
            if o not in self.speicher:
                if len(self.speicher) > 40:
                    self.speicher.clear()
                self.speicher[o] = imread(o)
            bild = self.speicher[o]
            if bild is None:
                continue
            s = rng.uniform(0.35, 1.0)
            bb, hh = int(b * s), int(h * s)
            if bb >= bild.shape[1] or hh >= int(bild.shape[0] * 0.7):   # int: sonst Spielraum 0 bei Rundung
                continue
            x, y = int(rng.integers(bild.shape[1] - bb)), int(rng.integers(int(bild.shape[0] * 0.7) - hh))
            if any(x < x1 and x + bb > x0 and y < y1 and y + hh > y0 for x0, y0, x1, y1 in self.boxen[o]):
                continue
            return cv2.resize(bild[y:y + hh, x:x + bb], (b, h), interpolation=cv2.INTER_LINEAR)


def auflegen(grund, bild, alpha, x, y):
    h, b = bild.shape[:2]
    a = alpha.astype(np.float32)[..., None] / 255
    teil = grund[y:y + h, x:x + b]
    teil[:] = teil * (1 - a) + bild * a


def rauschen(rng, b, h, zellen):
    """Weiches Rauschfeld, Mittel 0, ungefähr -1..1 (Schmutz, ungleiches Licht)."""
    klein = rng.normal(size=(zellen, zellen)).astype(np.float32)
    return cv2.resize(klein, (b, h), interpolation=cv2.INTER_CUBIC)


def zahlschild(rng, name):
    """Vorlage mit neuer Entfernungs- oder Längenangabe (echte Schilder zeigen viele verschiedene Zahlen)."""
    from PIL import Image, ImageDraw, ImageFont
    v = vorlage(name).copy()
    hv, bv = v.shape[:2]
    x0, x1 = (0.19, 0.81) if ZAHL_VORLAGEN[name] == "pfeile" else (0.06, 0.94)
    x0, x1, y0, y1 = round(bv * x0), round(bv * x1), round(hv * 0.14), round(hv * 0.86)
    v[y0:y1, x0:x1] = 255                                          # alte Zahl löschen, Rand und Pfeile bleiben
    text = (f"{rng.choice(METER)} m" if rng.random() < 0.55 else f"{rng.choice(KILOMETER)} km")
    gross = round((y1 - y0) * rng.uniform(0.72, 0.85))
    schrift = ImageFont.truetype(SCHRIFT, gross)
    links, oben, rechts, unten = schrift.getbbox(text)
    bild = Image.new("L", (rechts - links + 4, unten - oben + 4), 0)
    ImageDraw.Draw(bild).text((2 - links, 2 - oben), text, font=schrift, fill=255)
    t = np.array(bild)
    breit = min(t.shape[1], round((x1 - x0) * 0.92))               # zu breit: schmaler setzen wie DIN-Engschrift
    t = cv2.resize(t, (breit, t.shape[0]), interpolation=cv2.INTER_AREA)
    ty, tx = y0 + ((y1 - y0) - t.shape[0]) // 2, x0 + ((x1 - x0) - t.shape[1]) // 2
    flaeche = v[ty:ty + t.shape[0], tx:tx + t.shape[1], :3].astype(np.float32)
    v[ty:ty + t.shape[0], tx:tx + t.shape[1], :3] = (flaeche * (1 - t[..., None] / 255)).astype(np.uint8)
    return v


def kraeftiger(rng, haupt):
    """Synset rendert die Schilder blasser als echte Fotos: Sättigung und Kontrast anheben."""
    hsv = cv2.cvtColor(haupt.astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32)
    farbig = np.clip((hsv[..., 1] - 50) / 60, 0, 1)               # Weiß und Grau bleiben neutral
    hsv[..., 1] = np.clip(hsv[..., 1] * (1 + (rng.uniform(1.1, 1.5) - 1) * farbig), 0, 255)
    rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32)
    mitte = rgb.mean()
    return np.clip(mitte + (rgb - mitte) * rng.uniform(0.95, 1.1), 0, 255)


def waehle_vorlage(rng, klasse):
    """Vorlage der Klasse nach ihrem Anteil, Zahlenschilder meist mit neuer Zahl (BGRA)."""
    vname = "1000-20" if klasse == "keins" else str(rng.choice(list(KLASSEN[klasse]), p=np.array(list(KLASSEN[klasse].values())) / sum(KLASSEN[klasse].values())))
    return zahlschild(rng, vname) if vname in ZAHL_VORLAGEN and rng.random() < 0.85 else vorlage(vname)


def zusatzplatte(rng, v, zb, hell, schwarz):
    """Vorlage v in Breite zb, im Licht des Hauptschilds: (Farbe, Alpha)."""
    zh = round(zb * v.shape[0] / v.shape[1])
    v = cv2.resize(v, (zb, zh), interpolation=cv2.INTER_AREA)
    z = v[..., :3].astype(np.float32) / 255
    z = schwarz + z * (np.maximum(hell, schwarz + 30) - schwarz)
    z *= (1 + 0.05 * rauschen(rng, zb, zh, 3) - 0.05 * np.clip(rauschen(rng, zb, zh, 14), 0, 2))[..., None]
    return np.clip(z, 0, 255), v[..., 3]


BEGLEITER = ["Pfeil rechts", "Pfeil links", "Pfeile beidseitig", "Länge einer Strecke", "Entfernung", "Zeitangabe",
             "Text (Anlieger frei u. a.)"]                         # typische zweite Schilder an echten Masten
PAARE = {}                                                         # Klasse -> Counter der echten Partner (main)


def partner(rng, klasse):
    """Zweites Zusatzzeichen: halb wie an echten Masten, halb ein typischer Begleiter."""
    echt = {k: n for k, n in PAARE.get(klasse, {}).items() if k != klasse}
    if echt and rng.random() < 0.5:
        return str(rng.choice(list(echt), p=np.array(list(echt.values())) / sum(echt.values())))
    return str(rng.choice([k for k in BEGLEITER if k != klasse]))


def erzeugen(rng, klasse, schilder, hintergruende, groessen, haeufigkeit, stapel=0.0):
    name, haupt, maske, dreieck = schilder.ziehen(rng, haeufigkeit)
    hh = round(H * haupt.shape[0] / haupt.shape[1])
    haupt = cv2.resize(haupt, (H, hh), interpolation=cv2.INTER_CUBIC)
    maske = cv2.GaussianBlur(cv2.resize(maske, (H, hh), interpolation=cv2.INTER_LINEAR), (3, 3), 0)
    haupt = kraeftiger(rng, haupt)

    ohne = klasse == "keins"
    v = waehle_vorlage(rng, klasse)                                # Reihenfolge der Zufallszahlen wie synthetisch_v2
    zb = round(H * (rng.uniform(0.48, 0.68) if dreieck or haupt.shape[1] > 1.8 * haupt.shape[0] else rng.uniform(0.85, 1.05)))
    # Licht vom Hauptschild übernehmen: dessen helle Flächen geben Helligkeit und Farbstich vor
    pix = haupt[maske > 200].astype(np.float32)
    hell = pix[pix.mean(1) >= np.percentile(pix.mean(1), 85)].mean(0)
    hell = hell.mean() + 0.4 * (hell - hell.mean())               # Farbstich nur abgeschwächt übernehmen
    schwarz = float(np.percentile(pix.mean(1), 2)) * 0.7
    platten, klassen = [zusatzplatte(rng, v, zb, hell, schwarz)], [klasse]
    abstand = [0]
    if ohne:                                                       # nur Hauptschild am Mast
        platten, klassen, zb = [], [], H
    elif stapel and rng.random() < stapel:                         # zweites Zusatzschild am selben Mast
        k2 = partner(rng, klasse)
        p2 = zusatzplatte(rng, waehle_vorlage(rng, k2), zb, hell, schwarz)
        abstand.append(round(H * rng.uniform(0.01, 0.04)))
        if rng.random() < 0.5:                                     # neues Schild oben oder unten
            platten, klassen = [p2, *platten], [k2, *klassen]
        else:
            platten, klassen = [*platten, p2], [*klassen, k2]
    zh = sum(z.shape[0] for z, _ in platten) + sum(abstand)

    # Zusammensetzen mit breitem Rand, damit die Perspektive nichts abschneidet
    rand, luft = H // 2, round(H * rng.uniform(0.01, 0.07))
    b, h = max(H, zb) + 2 * rand, hh + luft + zh + 2 * rand
    schicht, alpha = np.zeros((h, b, 3), np.float32), np.zeros((h, b), np.float32)
    mast = round(H * rng.uniform(0.07, 0.11))
    quer = np.sin(np.linspace(0.35, 2.8, mast))[None, :, None]      # runder Mast: in der Mitte heller
    x = b // 2 - mast // 2
    oben = rand + hh // 2
    schicht[oben:, x:x + mast] = quer * hell * rng.uniform(0.45, 0.8)
    alpha[oben:, x:x + mast] = 255

    def teil(bild, a, x, y):
        auflegen(schicht, bild, a, x, y)
        t = alpha[y:y + a.shape[0], x:x + a.shape[1]]
        np.maximum(t, a, out=t)
    teil(haupt, maske, (b - H) // 2, rand)
    versatz = round(H * rng.uniform(-0.03, 0.03))
    y = rand + hh + luft
    for (z, a), d in zip(platten, abstand):
        teil(z, a, (b - zb) // 2 + versatz, y + d)
        y += d + z.shape[0]

    # gemeinsame Perspektive und leichte Drehung
    box = np.float32([[(b - max(H, zb)) / 2, rand], [(b + max(H, zb)) / 2, rand],
                      [(b + max(H, zb)) / 2, h - rand], [(b - max(H, zb)) / 2, h - rand]])
    stauch = rng.uniform(0.78, 1.0)
    ziel = (box - [b / 2, h / 2]) * [stauch, 1] + rng.uniform(-0.03, 0.03, (4, 2)) * H
    w = np.deg2rad(rng.normal(0, 2.5))
    ziel = ziel @ np.array([[np.cos(w), np.sin(w)], [-np.sin(w), np.cos(w)]]) + [b / 2, h / 2]
    M = cv2.getPerspectiveTransform(box, np.float32(ziel))
    vormult = cv2.warpPerspective(schicht, M, (b, h))
    alpha = cv2.warpPerspective(alpha, M, (b, h))[..., None] / 255

    # Ausschnitt wie bei crop_signs.py: Schilder mit ca. 10 % Rand, leicht verschoben
    x0, y0 = ziel.min(0)
    x1, y1 = ziel.max(0)
    r = rng.uniform(0.04, 0.16, 4) * [x1 - x0, y1 - y0, x1 - x0, y1 - y0]
    x0, y0 = (int(max(0, c)) for c in (x0 - r[0], y0 - r[1]))
    x1, y1 = int(min(b, x1 + r[2])), int(min(h, y1 + r[3]))
    grund = hintergruende.ziehen(rng, b, h).astype(np.float32)
    bild = (grund * (1 - alpha) + vormult)[y0:y1, x0:x1]

    # Aufnahme: Größe eines echten Trainingsausschnitts, Unschärfe, Belichtung, Rauschen, JPEG
    hoehe = int(np.clip(rng.choice(groessen), 60, 400))
    breite = max(24, round(hoehe * bild.shape[1] / bild.shape[0]))
    bild = cv2.resize(bild, (breite, hoehe), interpolation=cv2.INTER_AREA)
    bild = cv2.GaussianBlur(bild, (0, 0), rng.uniform(0.2, 0.5 if hoehe < 80 else 0.8))
    if hoehe >= 80 and rng.random() < 0.1:                                         # Bewegungsunschärfe
        k = int(rng.integers(2, 4 + hoehe // 100))
        bild = cv2.filter2D(bild, -1, np.full((1, k), 1 / k, np.float32))
    # Nachschärfen wie in Handykameras; die Synset-Vorlagen sind nur 128 px groß und sonst zu weich
    bild = bild + rng.uniform(0.3, 1.0) * (bild - cv2.GaussianBlur(bild, (0, 0), rng.uniform(1.0, 2.0)))
    bild = 255 * np.clip(bild / 255, 0, 1) ** rng.uniform(0.8, 1.25) * rng.uniform(0.8, min(1.15, 250 / hell.max()))
    bild += rng.normal(0, rng.uniform(1, 5), bild.shape)
    return name, "|".join(klassen) or "keins", np.clip(bild, 0, 255).astype(np.uint8)


def beschriften(bild, text, kante):
    s = min(kante / bild.shape[1], kante / bild.shape[0])
    b = cv2.resize(bild, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)[:kante, :kante]
    kachel = np.full((kante + 26, kante + 8, 3), 255, np.uint8)
    x = (kante - b.shape[1]) // 2
    kachel[26:26 + b.shape[0], x:x + b.shape[1]] = b
    cv2.putText(kachel, text, (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return kachel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--je-klasse", type=int, default=8)
    p.add_argument("--keins", type=int, default=8, help="Bilder ohne Zusatzzeichen (Gegenbeispiele)")
    p.add_argument("--klassen", nargs="+", default=None, choices=list(KLASSEN), help="Standard: alle")
    p.add_argument("--synset-split", default="auswahl",
                   help="data/synset/<name>_*.npy, siehe synset_auswahl.py")
    p.add_argument("--ziel", default=os.path.join("data", "synthetisch_alle"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stapel", type=float, default=0.0,
                   help="Anteil der Bilder mit einem zweiten Zusatzschild darunter (0 = aus, wie synthetisch_v2)")
    p.add_argument("--haupt", nargs="+", default=None,
                   help="nur diese Synset-Hauptschilder verwenden, z. B. Gefahrenstelle (gezielte Kombinationen, "
                        "die in echten Fotos fehlen)")
    p.add_argument("--bogen", action="store_true", help="Kontaktbogen mit den ersten 8 Bildern je Klasse")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    with open(os.path.join("configs", "multitask.yaml"), encoding="utf-8") as f:
        d = yaml.safe_load(f)["data"]
    gesperrt = set(d["real_val_regionen"]) | set(d["versuch_halte_regionen"])
    train = [r for r in build_records(allow_unreviewed=True) if r["split"] == "train" and r["region"] not in gesperrt]
    stichprobe = rng.choice(len(train), min(400, len(train)), replace=False)
    groessen = [g.shape[0] for g in (imread(train[i]["crop"].replace("\\", "/")) for i in stichprobe) if g is not None]
    groessen = [g for g in groessen if g >= 60]                    # darunter ist "frei" nicht mehr lesbar
    print(f"{len(train)} Trainingsausschnitte, Höhe im Median {np.median(groessen):.0f} px")
    for r in train:                                                # echte Paare für --stapel
        if len(r["klassen"]) == 2 and all(k in KLASSEN and k not in NUR_UNTER for k in r["klassen"]):
            for k, j in (r["klassen"], r["klassen"][::-1]):
                PAARE.setdefault(k, Counter())[j] += 1
    schilder, hintergruende = Hauptschilder(a.synset_split), Hintergruende(train)
    print(f"{len(hintergruende.originale)} Hintergrundfotos, {len(set(schilder.namen))} Hauptschild-Klassen")

    os.makedirs(a.ziel, exist_ok=True)
    reihen = []
    with open(os.path.join(a.ziel, "labels.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bild", "haupt_synset", "zusatz_klassen"])
        for klasse in [*(a.klassen or KLASSEN), "keins"]:
            reihe, datei = [], re.sub(r"\W+", "_", klasse.lower()).strip("_")
            haeufigkeit = Counter(r["haupt_synset"] for r in train if klasse in r["klassen"] and r["haupt_synset"]
                                  and r["haupt_synset"] in NUR_UNTER.get(klasse, {r["haupt_synset"]}))
            # Hälfte wie in echt, Hälfte gleichverteilt: sonst verrät das Hauptschild das Zusatzzeichen
            haeufigkeit = {n: c for n, c in haeufigkeit.items() if n in schilder.index}
            summe, moeglich = max(1, sum(haeufigkeit.values())), NUR_UNTER.get(klasse, set(schilder.index))
            haeufigkeit = {n: haeufigkeit.get(n, 0) / summe + 1 / len(moeglich) for n in sorted(moeglich)}
            if a.haupt:                                            # gezielt: nur die angegebenen Hauptschilder
                haeufigkeit = {n: 1.0 for n in a.haupt if n in schilder.index}
                if not haeufigkeit:
                    raise SystemExit(f"keins der Hauptschilder {a.haupt} in Synset ({a.synset_split})")
            for i in range(a.keins if klasse == "keins" else a.je_klasse):
                haupt, label, bild = erzeugen(rng, klasse, schilder, hintergruende, groessen, haeufigkeit, a.stapel)
                name = f"{datei}_{i:04d}.jpg"
                imwrite(os.path.join(a.ziel, name), bild, int(rng.integers(70, 96)))
                w.writerow([name, haupt, label])
                if i < 8:
                    reihe.append(beschriften(imread(os.path.join(a.ziel, name)), f"{bild.shape[1]}x{bild.shape[0]}", 192))
            if len(reihe) == 8:
                reihen.append(np.hstack(reihe))
            print(f"  {klasse}", flush=True)
    if a.bogen:
        for i in range(0, len(reihen), 3):                         # höchstens 24 Kacheln je Bogen
            imwrite(os.path.join(a.ziel, f"_bogen_{i // 3 + 1}.png"), np.vstack(reihen[i:i + 3]))
    print(f"Fertig: {a.ziel}")


if __name__ == "__main__":
    main()
