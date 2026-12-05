"""
Abbildungen für den Projektbericht (docs/bericht.md) aus den Colab-Ergebnissen in multitask_ergebnisse/.

  docs/bilder/lernkurve.png       E4 mit Pfeil-Oversampling, Mittel ± Std über die Seeds je Stufe
  docs/bilder/f1_je_klasse.png    F1 je Zusatzzeichen von Modell A auf dem echten Test

  python scripts/auswertung/berichtsbilder.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ERG = "multitask_ergebnisse"
ZIEL = os.path.join("docs", "bilder")
STUFEN = ["25", "50", "100", "150", "alle"]
E4_ORDNER = ["e4_pfeile", "e4_pfeile_seed1", "e4_pfeile_seed2"]
MODELL_A = "multitask_selten"
TUERKIS, DUNKEL = "#00a8a3", "#1d1d1b"


def lade(pfad):
    with open(pfad, encoding="utf-8") as f:
        return json.load(f)


def lernkurve():
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=200)
    for key, name, farbe in (("zielgruppe_korrekt_relevant", "Zielgruppe richtig", TUERKIS),
                             ("zusatz_exakt", "Zusatzzeichen exakt", DUNKEL)):
        mittel, std = [], []
        for s in STUFEN:
            werte = [lade(p)["echt_test"][key] for o in E4_ORDNER
                     if os.path.exists(p := os.path.join(ERG, o, f"n_{s}", "ergebnis.json"))]
            mittel.append(np.mean(werte))
            std.append(np.std(werte, ddof=1) if len(werte) > 1 else 0.0)
        x = np.arange(len(STUFEN))
        ax.errorbar(x, mittel, yerr=std, marker="o", color=farbe, label=name, capsize=3, linewidth=2)
        for xi, m in zip(x, mittel):
            ax.annotate(f"{m:.0%}", (xi, m), textcoords="offset points", xytext=(0, 8 if farbe == TUERKIS else -14),
                        ha="center", fontsize=8)
    ax.set_xticks(range(len(STUFEN)), STUFEN)
    ax.set_xlabel("echte Trainingsbilder je Zusatzzeichen (höchstens)")
    ax.set_ylim(0.75, 1.0)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="y", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(ZIEL, "lernkurve.png"))
    plt.close(fig)


def f1_je_klasse():
    je_klasse = lade(os.path.join(ERG, MODELL_A, "ergebnis.json"))["echt_test"]["zusatz_f1_je_klasse"]
    zeilen = sorted(((k, v["f1"], v["anzahl"]) for k, v in je_klasse.items() if v["anzahl"] > 0),
                    key=lambda z: (z[1], z[2]))
    fig, ax = plt.subplots(figsize=(7, 5.5), dpi=200)
    y = np.arange(len(zeilen))
    farben = [DUNKEL if "Pfeil" in k else TUERKIS for k, _, _ in zeilen]
    ax.barh(y, [f for _, f, _ in zeilen], color=farben)
    ax.set_yticks(y, [f"{k} (n = {n})" for k, _, n in zeilen], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("F1 auf dem echten Test (n = Testbilder der Klasse; Pfeile dunkel)")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(ZIEL, "f1_je_klasse.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(ZIEL, exist_ok=True)
    lernkurve()
    f1_je_klasse()
    print("ok:", ", ".join(sorted(os.listdir(ZIEL))))
