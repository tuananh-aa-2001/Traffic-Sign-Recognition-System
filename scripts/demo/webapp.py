"""
Demonstrator als Web-App: Foto eines Schildmasts -> Hauptschild, Zusatzzeichen und für wen die Regel gilt.

Läuft lokal auf der CPU, ohne Internet (keine externen Skripte oder Schriften). Im Browser öffnen:
http://127.0.0.1:8000

  python scripts/demo/webapp.py
  python scripts/demo/webapp.py --modell models/multitask/modell.pth --beispiele 16 --port 8000
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # Projektordner (src/)
import argparse
import os
import webbrowser

import uvicorn

from src.demo.vorhersage import Demonstrator
from src.demo.webapp import baue_app
from src.utils.zielgruppen import lesbar


def beispiele(n: int) -> list:
    """Echte Testausschnitte (Aachen, Eifel, Köln) mit Zusatzzeichen: reihum je ein Ausschnitt pro Zusatzzeichen,
    jeweils der größte, damit die Leiste viele verschiedene Klassen zeigt (keine Auswahl nach Erkennung)."""
    if n <= 0:
        return []
    from src.data.crop_records import build_records
    je_klasse = {}
    for r in build_records():
        if r["split"] == "test" and r["klassen"] != ["keins"] and r["haupt_synset"] and os.path.exists(r["crop"]):
            je_klasse.setdefault(r["klassen"][0], []).append(r)
    for liste in je_klasse.values():
        liste.sort(key=lambda r: (r["box"][2] - r["box"][0]) * (r["box"][3] - r["box"][1]), reverse=True)
    auswahl, k = [], 0
    while len(auswahl) < n and any(len(l) > k for l in je_klasse.values()):
        auswahl += [l[k] for l in je_klasse.values() if len(l) > k][:n - len(auswahl)]
        k += 1
    return [(r["crop"], f"{lesbar(r['haupt_synset'])} + {', '.join(r['klassen'])}") for r in auswahl]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Demonstrator als Web-App")
    p.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    p.add_argument("--beispiele", type=int, default=16, help="Anzahl echter Testausschnitte in der Beispielleiste")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--kein-browser", action="store_true", help="Browser nicht automatisch öffnen")
    a = p.parse_args()
    app = baue_app(Demonstrator(a.modell), beispiele(a.beispiele))
    if not a.kein_browser:
        webbrowser.open(f"http://127.0.0.1:{a.port}")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
