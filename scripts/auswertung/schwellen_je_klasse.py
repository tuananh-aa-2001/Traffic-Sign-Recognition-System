"""Schwelle je Zusatzklasse auf den Validierungsregionen wählen und einmal auf dem echten Test messen.

Klassen mit zu wenigen positiven Val-Bildern behalten 0,5. Ergebnis: results/schwellen/schwellen.json

  python scripts/auswertung/schwellen_je_klasse.py --modell models/multitask/modell.pth
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))
import argparse
import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.crop_records import build_records
from src.data.multitask_data import RealCropDataset
from src.data.zusatz_klassen import MODELL_KLASSEN
from src.models.multitask import MultiTaskResNet
from src.training.zusatz_metriken import zusatz_kennzahlen

GITTER = np.round(np.arange(0.05, 0.96, 0.05), 2)


def wahrscheinlichkeiten(model, records, cfg):
    ds = RealCropDataset(records, cfg["data"]["image_size"], False, cfg["data"].get("clahe", True))
    p, w, g = [], [], []
    with torch.no_grad():
        for x, t in DataLoader(ds, batch_size=64):
            p.append(torch.sigmoid(model(x)["zusatz"]).numpy())
            w.append(t["zusatz"].numpy())
            g += t["gefahr"].numpy().tolist()
    return np.concatenate(p), np.concatenate(w), g


def f1(pred, true):
    tp, fp, fn = (pred * true).sum(), (pred * (1 - true)).sum(), ((1 - pred) * true).sum()
    return 2 * tp / max(2 * tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    ap.add_argument("--min_val", type=int, default=3, help="mindestens so viele positive Val-Bilder je Klasse")
    ap.add_argument("--ausgabe", default=os.path.join("results", "schwellen"))
    a = ap.parse_args()

    state = torch.load(a.modell, map_location="cpu", weights_only=False)
    cfg = state["config"]
    assert list(state["zusatz_klassen"]) == list(MODELL_KLASSEN)
    model = MultiTaskResNet(len(state["haupt_klassen"]), len(MODELL_KLASSEN), pretrained=False)
    model.load_state_dict(state["model"])
    model.eval()

    d = cfg["data"]
    rec = build_records(allow_unreviewed=d["ungepruefte_trainingsausschnitte"])
    val_reg = set(d["real_val_regionen"])
    train = [r for r in rec if r["split"] == "train" and r["region"] not in val_reg]
    val = [r for r in rec if r["split"] == "train" and r["region"] in val_reg]
    test = [r for r in rec if r["split"] == "test" and r["geprueft"]]
    trainierbar = {k for r in train for k in r["klassen"]}

    pv, wv, _ = wahrscheinlichkeiten(model, val, cfg)
    schwellen = np.full(len(MODELL_KLASSEN), 0.5)
    for j in range(len(MODELL_KLASSEN)):
        if wv[:, j].sum() >= a.min_val:
            werte = [f1((pv[:, j] >= s).astype(float), wv[:, j]) for s in GITTER]
            beste = max(werte)
            # bei Gleichstand die Schwelle am nächsten an 0,5 (robuster)
            schwellen[j] = min((s for s, v in zip(GITTER, werte) if v == beste), key=lambda s: abs(s - 0.5))

    pt, wt, gt = wahrscheinlichkeiten(model, test, cfg)
    fest = zusatz_kennzahlen((pt >= 0.5).astype(float), wt, gt, MODELL_KLASSEN, trainierbar)
    neu = zusatz_kennzahlen((pt >= schwellen).astype(float), wt, gt, MODELL_KLASSEN, trainierbar)

    os.makedirs(a.ausgabe, exist_ok=True)
    out = {"schwellen": {k: float(s) for k, s in zip(MODELL_KLASSEN, schwellen)},
           "n_val": len(val), "n_test": len(test), "test_fest_0_5": fest, "test_je_klasse": neu}
    json.dump(out, open(os.path.join(a.ausgabe, "schwellen.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

    print("n_val", len(val), "n_test", len(test))
    print("geänderte Schwellen:", {k: float(s) for k, s in zip(MODELL_KLASSEN, schwellen) if s != 0.5})
    for key in ("zusatz_exakt", "zielgruppe_korrekt_relevant", "zusatz_micro_f1", "zusatz_macro_f1",
                "zusatz_macro_f1_trainierbar"):
        print(f"{key:30s} {fest[key]:.3f} -> {neu[key]:.3f}")
    for k in ("Pfeil links", "Pfeil rechts", "Pfeile beidseitig"):
        print(f"{k:30s} {fest['zusatz_f1_je_klasse'][k]['f1']:.3f} -> {neu['zusatz_f1_je_klasse'][k]['f1']:.3f}")


if __name__ == "__main__":
    main()
