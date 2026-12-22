"""
Automatische Prüfung der Web-App gegen die geprüften Testlabels (statt jedes Beispielbild von Hand anzusehen).

Schickt jeden Ausschnitt des Beispiel-Pools (scripts/demo/webapp.py beispiel_pool) wie die Oberfläche an
POST /api/erkennen (in-process per TestClient, kein Server, kein YOLO) und vergleicht wie zeigeVergleich in
src/demo/web/app.js: Hauptschild richtig, wenn haupt[0].name == Label; Zusatz exakt, wenn die Menge der
Zusatz-Namen gleich der Label-Menge ist.

  python scripts/auswertung/webapp_pruefung.py               # alle Ausschnitte, mit Texterkennung
  python scripts/auswertung/webapp_pruefung.py --max 20      # Probelauf
  python scripts/auswertung/webapp_pruefung.py --ohne-ocr

Ergebnis: results/webapp_pruefung/ergebnis.json (Kennzahlen, Fehlfälle) und bericht.html (nur Fehlfälle mit
Vorschaubild, offline lesbar).
"""

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))))  # Projektordner
import argparse
import base64
import html
import json
import os
import time
from collections import Counter

import cv2
from fastapi.testclient import TestClient

from scripts.demo.webapp import beispiel_pool
from src.demo.ocr import lade_leser
from src.demo.vorhersage import Demonstrator
from src.demo.webapp import baue_app

AUS = os.path.join("results", "webapp_pruefung")


class ZaehlLeser:
    """Hülle um den TextLeser, die mitzählt, wie oft die Texterkennung ausgelöst wurde."""

    def __init__(self, leser):
        self.leser, self.aufrufe = leser, 0

    def lies(self, rgb):
        self.aufrufe += 1
        return self.leser.lies(rgb)


def erkenne(client, pfad: str) -> dict:
    """Ausschnitt so an /api/erkennen schicken, wie es die Oberfläche tut (ohne Grad-CAM, kein ganzes Foto)."""
    with open(pfad, "rb") as f:
        r = client.post("/api/erkennen", files={"bild": (os.path.basename(pfad), f.read(), "image/jpeg")},
                        data={"gradcam": "false", "ganzes_bild": "false"})
    r.raise_for_status()
    return r.json()


def vergleiche(antwort: dict, soll_haupt: str, soll_zusatz: list) -> dict:
    """Vergleich wie zeigeVergleich in app.js."""
    haupt = antwort["haupt"][0]["name"] if antwort["haupt"] else ""
    zusatz = sorted({z["name"] for z in antwort["zusatz"]})
    return {"haupt_ist": haupt, "zusatz_ist": zusatz,
            "haupt_ok": haupt == soll_haupt, "zusatz_ok": set(zusatz) == set(soll_zusatz)}


def abweichung(f: dict) -> str:
    if not f["haupt_ok"] and not f["zusatz_ok"]:
        return "beides"
    return "Hauptschild" if not f["haupt_ok"] else "Zusatz"


def vorschau(pfad: str, kante: int = 96) -> str:
    bild = cv2.imread(pfad)
    if bild is None:
        return ""
    f = kante / max(bild.shape[:2])
    if f < 1:
        bild = cv2.resize(bild, (max(1, round(bild.shape[1] * f)), max(1, round(bild.shape[0] * f))),
                          interpolation=cv2.INTER_AREA)
    return "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", bild, [cv2.IMWRITE_JPEG_QUALITY, 80])[1]).decode()


def schreibe_html(pfad: str, kennzahlen: dict, fehler: list):
    e = html.escape
    reihen = []
    for f in sorted(fehler, key=lambda f: (["Hauptschild", "Zusatz", "beides"].index(f["art"]), f["zusatz_soll"])):
        ocr = f["ocr"] or {}
        reihen.append(
            f'<tr data-art="{e(f["art"])}"><td><img src="{vorschau(f["crop"])}" alt=""></td>'
            f'<td>{e(f["art"])}</td>'
            f'<td class="{"" if f["haupt_ok"] else "x"}">{e(f["haupt_ist"])}</td><td>{e(f["haupt_soll"])}</td>'
            f'<td class="{"" if f["zusatz_ok"] else "x"}">{e(", ".join(f["zusatz_ist"]) or "–")}</td>'
            f'<td>{e(", ".join(f["zusatz_soll"]))}</td>'
            f'<td>{e(ocr.get("text") or "")}</td><td class="pfad">{e(f["crop"])}</td></tr>')
    k = kennzahlen
    prozent = lambda x: f"{x}/{k['n']} ({100 * x / max(k['n'], 1):.1f} %)"  # noqa: E731
    arten = "".join(f'<button onclick="zeige(\'{a}\')">{a} ({n})</button>'
                    for a, n in Counter(f["art"] for f in fehler).most_common())
    inhalt = f"""<!DOCTYPE html><html lang="de"><head><meta charset="utf-8"><title>Web-App-Prüfung</title>
<style>body{{font-family:system-ui,sans-serif;margin:1.5em;color:#222}}table{{border-collapse:collapse;font-size:13px}}
td,th{{border:1px solid #ccc;padding:4px 6px;vertical-align:middle}}th{{background:#eee;cursor:pointer}}
td.x{{background:#fde2e2}}td.pfad{{color:#888;font-size:11px}}img{{max-width:96px;max-height:96px}}
.k td{{font-size:15px}}button{{margin:0 .4em .8em 0}}</style></head><body>
<h1>Web-App-Prüfung gegen die Testlabels</h1>
<table class="k"><tr><td>Ausschnitte</td><td>{k['n']}</td></tr>
<tr><td>Hauptschild richtig</td><td>{prozent(k['haupt_richtig'])}</td></tr>
<tr><td>Zusatz exakt</td><td>{prozent(k['zusatz_exakt'])}</td></tr>
<tr><td>beides richtig</td><td>{prozent(k['beides_richtig'])}</td></tr>
<tr><td>Texterkennung ausgelöst</td><td>{k['ocr_ausgeloest']}×{'' if k['ocr_an'] else ' (aus)'}</td></tr>
<tr><td>Laufzeit</td><td>{k['sekunden']:.0f} s</td></tr></table>
<h2>Fehlfälle ({len(fehler)})</h2>
<div><button onclick="zeige('')">alle</button>{arten}</div>
<table id="t"><thead><tr><th>Bild</th><th>Abweichung</th><th>Hauptschild erkannt</th><th>Hauptschild Label</th>
<th>Zusatz erkannt</th><th>Zusatz Label</th><th>OCR-Text</th><th>Ausschnitt</th></tr></thead>
<tbody>{''.join(reihen)}</tbody></table>
<script>
function zeige(a){{document.querySelectorAll('#t tbody tr').forEach(r=>r.style.display=(!a||r.dataset.art===a)?'':'none')}}
document.querySelectorAll('#t th').forEach((th,i)=>th.onclick=()=>{{const b=document.querySelector('#t tbody');
const auf=th.dataset.auf!=='1';th.dataset.auf=auf?'1':'0';
[...b.rows].sort((x,y)=>x.cells[i].innerText.localeCompare(y.cells[i].innerText,'de')*(auf?1:-1)).forEach(r=>b.appendChild(r))}});
</script></body></html>"""
    with open(pfad, "w", encoding="utf-8") as f:
        f.write(inhalt)


def main():
    p = argparse.ArgumentParser(description="Web-App automatisch gegen die Testlabels prüfen")
    p.add_argument("--modell", default=os.path.join("models", "multitask", "modell.pth"))
    p.add_argument("--ohne-ocr", action="store_true", help="Texterkennung abschalten")
    p.add_argument("--max", type=int, default=0, help="nur die ersten N Ausschnitte (Probelauf)")
    p.add_argument("--aus", default=AUS)
    a = p.parse_args()

    pool = beispiel_pool()
    if a.max:
        pool = pool[:a.max]
    leser = None if a.ohne_ocr else lade_leser()
    zaehler = ZaehlLeser(leser) if leser else None
    client = TestClient(baue_app(Demonstrator(a.modell), [], 0, None, zaehler))

    start, faelle = time.time(), []
    for i, (crop, _, _, _, _, haupt_soll, zusatz_soll) in enumerate(pool, 1):
        antwort = erkenne(client, crop)
        f = {"crop": crop.replace("\\", "/"), "haupt_soll": haupt_soll, "zusatz_soll": sorted(zusatz_soll),
             **vergleiche(antwort, haupt_soll, zusatz_soll), "ocr": antwort.get("ocr"), "regel": antwort["regel"]}
        faelle.append(f)
        if i % 100 == 0:
            print(f"  {i}/{len(pool)}", flush=True)

    n = len(faelle)
    fehler = [dict(f, art=abweichung(f)) for f in faelle if not (f["haupt_ok"] and f["zusatz_ok"])]
    kennzahlen = {"n": n,
                  "haupt_richtig": sum(f["haupt_ok"] for f in faelle),
                  "zusatz_exakt": sum(f["zusatz_ok"] for f in faelle),
                  "beides_richtig": sum(f["haupt_ok"] and f["zusatz_ok"] for f in faelle),
                  "ocr_an": zaehler is not None,
                  "ocr_ausgeloest": zaehler.aufrufe if zaehler else 0,
                  "ocr_mit_text": sum(1 for f in faelle if f["ocr"]),
                  "sekunden": round(time.time() - start, 1)}
    arten = Counter(f["art"] for f in fehler)
    muster = Counter(f"{f['art']}: {', '.join(f['zusatz_soll'])} -> {', '.join(f['zusatz_ist']) or '–'}"
                     if f["art"] == "Zusatz" else f"{f['art']}: {f['haupt_soll']} -> {f['haupt_ist']}" for f in fehler)

    os.makedirs(a.aus, exist_ok=True)
    with open(os.path.join(a.aus, "ergebnis.json"), "w", encoding="utf-8") as fh:
        json.dump({"kennzahlen": kennzahlen, "abweichungsarten": dict(arten),
                   "haeufigste_abweichungen": muster.most_common(20),
                   "faelle": faelle}, fh, ensure_ascii=False, indent=1)
    schreibe_html(os.path.join(a.aus, "bericht.html"), kennzahlen, fehler)

    pz = lambda x: f"{x}/{n} ({100 * x / max(n, 1):.1f} %)"  # noqa: E731
    print(f"Ausschnitte: {n}   Laufzeit: {kennzahlen['sekunden']:.0f} s   Texterkennung ausgelöst: "
          f"{kennzahlen['ocr_ausgeloest']}×" if zaehler else f"Ausschnitte: {n}   (ohne Texterkennung)")
    print(f"Hauptschild richtig: {pz(kennzahlen['haupt_richtig'])}\nZusatz exakt:        "
          f"{pz(kennzahlen['zusatz_exakt'])}\nbeides richtig:      {pz(kennzahlen['beides_richtig'])}")
    print(f"Fehlfälle: {len(fehler)} ({', '.join(f'{k} {v}' for k, v in arten.most_common())})")
    for m, c in muster.most_common(5):
        print(f"  {c}×  {m}")
    print(f"Bericht: {os.path.join(a.aus, 'bericht.html')}")


if __name__ == "__main__":
    main()
