"""Verwechslungsmatrix der Pfeil-Zusatzzeichen von Architektur A auf den echten Testfotos.

Zeilen: wahres Pfeilzeichen des Bildes, Spalten: vorhergesagtes (Schwelle 0,5).
"kein Pfeil" = kein Pfeilzeichen gelabelt bzw. vorhergesagt, "mehrere" = mehr als ein Pfeil vorhergesagt.

  python scripts/auswertung/verwechslung_pfeile.py --modell models/multitask/modell.pth
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.crop_records import build_records
from src.data.multitask_data import RealCropDataset
from src.data.zusatz_klassen import MODELL_KLASSEN
from src.models.multitask import MultiTaskResNet

PFEILE = ["Pfeil links", "Pfeil rechts", "Pfeile beidseitig"]
SCHWELLE = 0.5


def pfeil_label(vektor):
    treffer = [p for p in PFEILE if vektor[MODELL_KLASSEN.index(p)] >= SCHWELLE]
    return treffer[0] if len(treffer) == 1 else ("kein Pfeil" if not treffer else "mehrere")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    ap.add_argument("--ausgabe", default=os.path.join("results", "pfeile"))
    a = ap.parse_args()

    state = torch.load(a.modell, map_location="cpu", weights_only=False)
    cfg = state["config"]
    assert list(state["zusatz_klassen"]) == list(MODELL_KLASSEN), "Klassenliste des Modells weicht ab"
    model = MultiTaskResNet(len(state["haupt_klassen"]), len(MODELL_KLASSEN), pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()

    test = [r for r in build_records(allow_unreviewed=cfg["data"].get("ungepruefte_trainingsausschnitte", False))
            if r["split"] == "test" and r["geprueft"]]
    ds = RealCropDataset(test, cfg["data"]["image_size"], False, cfg["data"].get("clahe", True))
    probs, wahr = [], []
    with torch.no_grad():
        for x, t in DataLoader(ds, batch_size=64):
            probs.append(torch.sigmoid(model(x)["zusatz"]).numpy())
            wahr.append(t["zusatz"].numpy())
    probs, wahr = np.concatenate(probs), np.concatenate(wahr)

    zeilen = PFEILE + ["kein Pfeil"]
    spalten = PFEILE + ["kein Pfeil", "mehrere"]
    m = np.zeros((len(zeilen), len(spalten)), int)
    for p, w in zip(probs, wahr):
        zw = pfeil_label(w)
        if zw == "mehrere":
            continue                                   # Bild mit mehreren Pfeil-Labels: nicht eindeutig
        m[zeilen.index(zw), spalten.index(pfeil_label(p))] += 1

    os.makedirs(a.ausgabe, exist_ok=True)
    json.dump({"zeilen_wahr": zeilen, "spalten_vorhergesagt": spalten, "matrix": m.tolist(),
               "n_test": len(ds)}, open(os.path.join(a.ausgabe, "verwechslung_pfeile.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.imshow(m, cmap="Blues")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, m[i, j], ha="center", va="center", color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(len(spalten)), spalten, rotation=25, ha="right")
    ax.set_yticks(range(len(zeilen)), zeilen)
    ax.set_xlabel("vorhergesagt")
    ax.set_ylabel("wahr")
    ax.set_title("Pfeil-Zusatzzeichen, echte Testfotos")
    fig.tight_layout()
    fig.savefig(os.path.join(a.ausgabe, "verwechslung_pfeile.png"), dpi=150)
    print(m)


if __name__ == "__main__":
    main()
