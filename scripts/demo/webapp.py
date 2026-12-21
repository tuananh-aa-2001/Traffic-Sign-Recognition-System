"""
Demonstrator als Web-App: Foto eines Schildmasts -> Hauptschild, Zusatzzeichen und für wen die Regel gilt.

Läuft lokal auf der CPU, ohne Internet (keine externen Skripte oder Schriften). Im Browser öffnen:
http://127.0.0.1:8000

  python scripts/demo/webapp.py
  python scripts/demo/webapp.py --modell models/multitask/modell.pth --beispiele 16 --port 8000
  python scripts/demo/webapp.py --detektor models/yolo_mast.pt    # optional: Schildmasten automatisch finden

Die Beispielleiste wird bei jedem Neuladen der Seite neu gezogen (je Zusatzzeichen ein zufälliger Testausschnitt).
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # Projektordner (src/)
import argparse
import os
import webbrowser

import uvicorn

from src.demo.vorhersage import Demonstrator
from src.demo.ocr import lade_leser
from src.demo.webapp import baue_app, lade_detektor
from src.utils.zielgruppen import lesbar


MIN_KANTE = 40    # sehr kleine Ausschnitte sind in der Leiste kaum zu erkennen


def beispiel_pool() -> list:
    """Alle geprüften echten Testausschnitte (Aachen, Eifel, Köln) mit Zusatzzeichen und Hauptschild-Label als
    (Pfad, Beschriftung, erstes Zusatzzeichen, ganzes Foto, Rahmen, Hauptschild, Zusatzzeichen). Keine Auswahl danach, ob das Modell sie erkennt."""
    from src.data.crop_records import build_records
    pool = []
    for r in build_records():
        x0, y0, x1, y1 = r["box"]
        if (r["split"] == "test" and r["klassen"] != ["keins"] and r["haupt_synset"] and os.path.exists(r["crop"])
                and min(x1 - x0, y1 - y0) >= MIN_KANTE):
            pool.append((r["crop"], f"{lesbar(r['haupt_synset'])} + {', '.join(r['klassen'])}", r["klassen"][0],
                         r["original"], tuple(int(v) for v in r["box"]), lesbar(r["haupt_synset"]), list(r["klassen"])))
    return pool


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Demonstrator als Web-App")
    p.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    p.add_argument("--beispiele", type=int, default=16, help="Anzahl echter Testausschnitte in der Beispielleiste")
    p.add_argument("--detektor", default=os.path.join("models", "yolo_mast.pt"),
                   help="YOLO-Gewichte für „Schilder automatisch finden“ (optional, braucht ultralytics)")
    p.add_argument("--ohne-ocr", action="store_true", help="Texterkennung für Zusatzschilder mit Schrift abschalten")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--kein-browser", action="store_true", help="Browser nicht automatisch öffnen")
    a = p.parse_args()
    pool = beispiel_pool() if a.beispiele > 0 else []
    print(f"{len(pool)} echte Testausschnitte im Beispiel-Pool")
    detektor = lade_detektor(a.detektor)
    print(f"YOLO-Detektor: {a.detektor}" if detektor else "kein YOLO-Detektor (nur Hand-Rahmen)")
    leser = None if a.ohne_ocr else lade_leser()
    print("Texterkennung (EasyOCR): an" if leser else "keine Texterkennung (easyocr fehlt oder --ohne-ocr)")
    app = baue_app(Demonstrator(a.modell), pool, a.beispiele, detektor, leser)
    if not a.kein_browser:
        webbrowser.open(f"http://127.0.0.1:{a.port}")
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
