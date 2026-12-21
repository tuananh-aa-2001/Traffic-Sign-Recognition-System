"""Ende-zu-Ende-Auswertung: YOLO-Detektor (Klasse "schildmast") findet die Masten, Modell A erkennt sie.

Für jedes Testfoto (Aachen/Eifel/Köln, Originalfotos der geprüften Test-Ausschnitte) läuft der Detektor; jeder
Hand-Rahmen aus crops/labels.csv wird per IoU einem Detektor-Rahmen zugeordnet. Modell A bekommt dann den
Ausschnitt des Detektor-Rahmens aus dem Originalfoto (dieselbe Vorverarbeitung wie die crops/-Dateien:
Ausschnitt -> CLAHE -> Letterbox -> 128 px). Übersehene Masten zählen in der Ende-zu-Ende-Wertung als falsch.

Detektor-Präzision wird nur gegen die Hand-Rahmen gemessen und ist daher unterschätzt: nicht jeder Mast im
Testfoto hat einen Hand-Rahmen.

  python scripts/auswertung/detektor_ende_zu_ende.py --detektor models/yolo_mast.pt
  python scripts/auswertung/detektor_ende_zu_ende.py --hand-als-detektor --max 30     # Probelauf ohne Detektor
  python scripts/auswertung/detektor_ende_zu_ende.py --detektor models/yolo_mast.pt --bogen

Ergebnis: results/detektor/ergebnis.json (und mit --bogen results/detektor/bogen.jpg)
"""
import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, _ROOT)
import argparse
import json
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from scripts.training.train_multitask import evaluate
from src.data.crop_records import build_records
from src.data.multitask_data import _CLAHE, RealCropDataset, _targets, letterbox
from src.models.multitask import MultiTaskResNet
from src.utils.rahmen import zuordnen

KENNZAHLEN = (("haupt_acc", "n_haupt", "Hauptschild richtig"),
              ("zusatz_exakt", "n_zusatz", "Zusatz exakt"),
              ("zielgruppe_korrekt", "n_zusatz", "Zielgruppe richtig"),
              ("zielgruppe_korrekt_relevant", "n_zielgruppe_relevant", "Zielgruppe richtig (relevant)"))


class AusschnittDataset(RealCropDataset):
    """Wie RealCropDataset (gleiche Labels, gleiche Vorverarbeitung), Bilder aber aus dem Speicher."""

    def __init__(self, records, bilder, size, clahe):
        super().__init__(records, size, False, clahe)
        self.bilder = bilder

    def __getitem__(self, i):
        _, haupt, da, multi, gefahr = self.items[i]
        rgb = self.bilder[i]
        if self.clahe:
            rgb = _CLAHE(rgb)
        return self.transform(letterbox(rgb, self.size)), _targets(haupt=haupt, da=da, zusatz=multi, gefahr=gefahr)


def lade_bild(pfad):
    data = np.fromfile(pfad, dtype=np.uint8)              # Umlaute im Pfad unter Windows
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def ausschnitt(bgr, box):
    x0, y0, x1, y1 = box
    return cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


def klemmen(box, w, h):
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    return (x0, y0, x1, y1) if x1 - x0 >= 4 and y1 - y0 >= 4 else None


class HandDetektor:
    """Ersatz-Detektor für Probeläufe: Hand-Rahmen mit zufällig verschobenen Kanten (je ~4 % der Größe)."""

    def __init__(self, rahmen_je_foto, seed=0):
        self.rahmen, self.rng = rahmen_je_foto, random.Random(seed)

    def __call__(self, pfad, bgr):
        out = []
        for x0, y0, x1, y1 in self.rahmen[pfad]:
            w, h = x1 - x0, y1 - y0
            g = lambda s: self.rng.gauss(0, 0.04 * s)
            out.append((x0 + g(w), y0 + g(h), x1 + g(w), y1 + g(h)))
        return out


class YoloDetektor:
    def __init__(self, pfad, imgsz, conf, device=None):
        from ultralytics import YOLO                      # erst hier: ultralytics nur für echte Läufe nötig
        self.model, self.imgsz, self.conf, self.device = YOLO(pfad), imgsz, conf, device

    def __call__(self, pfad, bgr):
        res = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False)[0]
        return res.boxes.xyxy.cpu().numpy().tolist()


def lade_modell(pfad, device):
    state = torch.load(pfad, map_location=device, weights_only=False)
    cfg = state["config"]
    model = MultiTaskResNet(len(state["haupt_klassen"]), len(state["zusatz_klassen"]), pretrained=False)
    model.load_state_dict(state["model"])
    return model.eval().to(device), cfg


def auswerten(model, records, bilder, cfg, device):
    if not records:
        return {}
    ds = AusschnittDataset(records, bilder, cfg["data"]["image_size"], cfg["data"].get("clahe", True))
    return evaluate(model, DataLoader(ds, batch_size=64), device)


def ende_zu_ende(gefunden, alle):
    """Kennzahlen über alle Masten: übersehene zählen als falsch (richtige auf den gefundenen / alle)."""
    out = {}
    for key, n_key, _ in KENNZAHLEN:
        if alle.get(key) is None:
            continue
        richtig = (gefunden.get(key) or 0) * gefunden.get(n_key, 0)
        out[key] = richtig / alle[n_key] if alle[n_key] else None
        out[n_key] = alle[n_key]
    return out


def kontaktbogen(eintraege, pfad, kachel=260, spalten=6):
    """eintraege: (bgr, box, farbe, text); höchstens 24 Kacheln."""
    eintraege = eintraege[:24]
    if not eintraege:
        return False
    zeilen = (len(eintraege) + spalten - 1) // spalten
    bogen = np.full((zeilen * kachel, spalten * kachel, 3), 255, np.uint8)
    for k, (bgr, box, farbe, text) in enumerate(eintraege):
        h, w = bgr.shape[:2]
        x0, y0, x1, y1 = box
        r = max(x1 - x0, y1 - y0)                            # Umgebung: Rahmen plus eine halbe Rahmengröße
        cx0, cy0 = max(0, x0 - r // 2), max(0, y0 - r // 2)
        cx1, cy1 = min(w, x1 + r // 2), min(h, y1 + r // 2)
        teil = bgr[cy0:cy1, cx0:cx1].copy()
        cv2.rectangle(teil, (x0 - cx0, y0 - cy0), (x1 - cx0, y1 - cy0), farbe, 2)
        s = (kachel - 24) / max(teil.shape[:2])
        teil = cv2.resize(teil, (max(1, int(teil.shape[1] * s)), max(1, int(teil.shape[0] * s))))
        zy, zx = (k // spalten) * kachel, (k % spalten) * kachel
        bogen[zy:zy + teil.shape[0], zx:zx + teil.shape[1]] = teil
        cv2.putText(bogen, text[:34], (zx + 3, zy + kachel - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.42, farbe, 1, cv2.LINE_AA)
    os.makedirs(os.path.dirname(pfad) or ".", exist_ok=True)
    return cv2.imencode(".jpg", bogen, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(pfad) is None


def main(args):
    os.chdir(_ROOT)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    test = [r for r in build_records() if r["split"] == "test" and r["geprueft"]]
    je_foto = defaultdict(list)
    for r in test:
        je_foto[r["original"]].append(r)
    fotos = sorted(je_foto)
    if args.max:
        fotos = fotos[:args.max]
    test = [r for f in fotos for r in je_foto[f]]
    print(f"Testfotos: {len(fotos)}, Hand-Rahmen (Masten): {len(test)}")

    if args.hand_als_detektor:
        detektor, quelle = HandDetektor({f: [r["box"] for r in je_foto[f]] for f in fotos}), "hand_verrauscht"
    else:
        if not args.detektor or not os.path.exists(args.detektor):
            raise SystemExit(f"Detektor fehlt: {args.detektor} (oder --hand-als-detektor)")
        detektor, quelle = YoloDetektor(args.detektor, args.imgsz, args.conf, args.device), args.detektor

    model, cfg = lade_modell(args.modell, device)
    hand_bilder, det_records, det_bilder = [], [], []
    n_det = n_tp = 0
    uebersehen, fehlalarme = [], []
    for f in fotos:
        bgr = lade_bild(f)
        if bgr is None:
            raise SystemExit(f"Foto fehlt: {f}")
        h, w = bgr.shape[:2]
        recs = je_foto[f]
        det = [b for b in (klemmen(b, w, h) for b in detektor(f, bgr)) if b]
        treffer = zuordnen([r["box"] for r in recs], det, args.iou)
        n_det += len(det)
        n_tp += sum(t is not None for t in treffer)
        for r, t in zip(recs, treffer):
            hand_bilder.append(ausschnitt(bgr, r["box"]))
            if t is None:
                if args.bogen:
                    uebersehen.append((bgr, r["box"], (0, 0, 230), "uebersehen " + os.path.basename(f)))
            else:
                det_records.append(r)
                det_bilder.append(ausschnitt(bgr, det[t]))
        if args.bogen:
            for j in sorted(set(range(len(det))) - set(treffer)):
                fehlalarme.append((bgr, det[j], (220, 120, 0), "Fehlalarm " + os.path.basename(f)))

    hand = auswerten(model, test, hand_bilder, cfg, device)
    gefunden = auswerten(model, det_records, det_bilder, cfg, device)
    e2e = ende_zu_ende(gefunden, hand)
    ergebnis = {
        "quelle_detektor": quelle, "modell": args.modell, "imgsz": args.imgsz, "conf": args.conf, "iou": args.iou,
        "n_fotos": len(fotos), "n_hand_rahmen": len(test), "n_detektor_rahmen": n_det, "n_zugeordnet": n_tp,
        "detektor": {"recall": n_tp / len(test) if test else None,
                     # unterschätzt: nicht jeder Mast im Testfoto hat einen Hand-Rahmen
                     "praezision_gegen_hand": n_tp / n_det if n_det else None},
        "hand_rahmen": {k: hand.get(k) for key, n, _ in KENNZAHLEN for k in (key, n)} if hand else {},
        "ende_zu_ende": e2e,
        "nur_gefundene_masten": {k: gefunden.get(k) for key, n, _ in KENNZAHLEN for k in (key, n)} if gefunden else {},
    }
    os.makedirs(os.path.dirname(args.ausgabe) or ".", exist_ok=True)
    with open(args.ausgabe, "w", encoding="utf-8") as fh:
        json.dump(ergebnis, fh, ensure_ascii=False, indent=2)

    d = ergebnis["detektor"]
    print(f"Detektor ({quelle}): Recall {d['recall']:.3f} ({n_tp}/{len(test)}), "
          f"Präzision gegen Hand-Rahmen {d['praezision_gegen_hand'] or 0:.3f} ({n_tp}/{n_det}, unterschätzt)")
    print(f"{'Kennzahl':32s} {'Hand':>7s} {'Detektor':>9s} {'nur gef.':>9s}")
    fmt = lambda v: f"{v:.3f}" if v is not None else "  -  "
    for key, _, name in KENNZAHLEN:
        print(f"{name:32s} {fmt(hand.get(key)):>7s} {fmt(e2e.get(key)):>9s} {fmt(gefunden.get(key)):>9s}")
    print(f"-> {args.ausgabe}")
    if args.bogen:
        pfad = os.path.join(os.path.dirname(args.ausgabe), "bogen.jpg")
        auswahl = uebersehen[:12] + fehlalarme[:24 - min(12, len(uebersehen))]
        if kontaktbogen(auswahl, pfad):
            print(f"Kontaktbogen ({len(uebersehen)} übersehen, {len(fehlalarme)} Fehlalarme, max. 24 Kacheln): {pfad}")
        else:
            print("Kontaktbogen: keine übersehenen Masten und keine Fehlalarme")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--detektor", default=os.path.join("models", "yolo_mast.pt"), help="YOLO-Gewichte (.pt)")
    p.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.5, help="IoU-Schwelle für die Zuordnung Hand <-> Detektor")
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--device", default=None, help="für YOLO, z. B. cpu oder 0")
    p.add_argument("--max", type=int, default=None, help="nur die ersten N Testfotos (Probelauf)")
    p.add_argument("--hand-als-detektor", action="store_true", help="verrauschte Hand-Rahmen statt YOLO")
    p.add_argument("--ausgabe", default=os.path.join("results", "detektor", "ergebnis.json"))
    p.add_argument("--bogen", action="store_true", help="Kontaktbogen mit übersehenen Masten und Fehlalarmen")
    main(p.parse_args())
