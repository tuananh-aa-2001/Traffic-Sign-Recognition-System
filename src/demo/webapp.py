"""
Web-App des Demonstrators: FastAPI-Backend um Demonstrator (src/demo/vorhersage.py) und eine eigene Oberfläche
(src/demo/web/). Der Browser schneidet den markierten Schildmast selbst aus und schickt nur den Ausschnitt.

API:
  GET  /api/info                  Modell (Epoche, Anzahl Klassen)
  GET  /api/beispiele             bei jedem Aufruf neu gezogene echte Testausschnitte für die Beispielleiste
  GET  /api/beispiele/{nr}        Bild eines Beispiels (Ausschnitt)
  GET  /api/beispiele/{nr}/info   Beschriftung, Foto und Rahmen eines Beispiels
  GET  /api/beispiele/{nr}/foto   ganzes Straßenfoto des Beispiels (falls vorhanden)
  GET  /api/beispiele/{nr}/vorschau  verkleinertes Straßenfoto mit markiertem Schildmast für die Beispielleiste
  POST /api/erkennen              Formular: bild (Datei), gradcam (bool), ganzes_bild (bool, kein Rahmen: keine OCR)
                                  -> Erkennung, Regel, Grad-CAM als PNG
  POST /api/finden                Formular: bild (ganzes Foto) -> Rahmen der Schildmasten (nur mit YOLO-Detektor)

Der YOLO-Detektor (eine Klasse "schildmast", Gewichte models/yolo_mast.pt) ist optional: fehlen Gewichte oder
ultralytics, läuft alles wie bisher mit dem Hand-Rahmen, und /api/info meldet detektor=false.
Ebenso optional ist die Texterkennung (EasyOCR, src/demo/ocr.py) für Zusatzschilder mit Schrift; /api/info meldet ocr.

Gestartet wird sie mit scripts/demo/webapp.py.
"""

import base64
import os
import random
import threading

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from src.demo.ocr import braucht_ocr, ergaenze
from src.utils.zielgruppen import ist_gefahrzeichen, regel

WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
MAX_BYTES = 15 * 1024 * 1024
SICHER = 0.5          # unter dieser Wahrscheinlichkeit für das Hauptschild gilt das Ergebnis als unsicher
KNAPP = 0.4           # ein Zusatzzeichen knapp unter der Schwelle von 0,5 ab hier macht das Ergebnis unsicher


def dekodiere(daten: bytes) -> np.ndarray:
    """Bilddatei -> RGB-Array (H x W x 3, uint8); ValueError bei kaputten oder leeren Dateien."""
    bgr = cv2.imdecode(np.frombuffer(daten, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or min(bgr.shape[:2]) < 8:
        raise ValueError("kein lesbares Bild")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def als_png(rgb: np.ndarray, groesse: int = 256) -> str:
    gross = cv2.resize(rgb, (groesse, groesse), interpolation=cv2.INTER_CUBIC)
    ok, png = cv2.imencode(".png", cv2.cvtColor(gross, cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(png.tobytes()).decode()


def antwort(e: dict) -> dict:
    """Vorhersage des Demonstrators -> JSON für die Oberfläche."""
    paare = lambda liste: [{"name": n, "p": round(p, 4)} for n, p in liste]  # noqa: E731
    gelesen = e.get("ocr_anzeige") or {}
    zusatz = [{"name": n, "p": round(p, 4)} if n not in gelesen          # aus dem Text gewonnen: Anzeige statt %
              else {"name": n, "p": None, "anzeige": gelesen[n], "quelle": "ocr"} for n, p in e["zusatz"]]
    return {"haupt": paare(e["haupt"]),
            "zusatz_vorhanden": round(e["zusatz_vorhanden"], 4),
            "zusatz": zusatz,
            "zusatz_knapp": paare(e["zusatz_knapp"]),
            "regel": e["regel"],
            "ocr": e.get("ocr"),
            "unsicher": bool(gruende(e)),
            "gruende": gruende(e)}


def gruende(e: dict) -> list:
    """Warum das Ergebnis als unsicher gilt, als kurze Sätze für die Oberfläche (leer = sicher)."""
    aus = []
    name, p = e["haupt"][0]
    if p < SICHER:
        aus.append(f"Hauptschild nur zu {round(p * 100)} % sicher ({name}).")
    knapp = [f"{n} ({round(q * 100)} %)" for n, q in e["zusatz_knapp"] if q >= KNAPP]
    if knapp:
        aus.append("Zusatzzeichen knapp unter der Schwelle: " + ", ".join(knapp) + ".")
    return aus


def ziehe_beispiele(pool, n, rng=random):
    """Zufällige Auswahl für die Beispielleiste: reihum je ein zufälliges Bild pro Zusatzzeichen, damit viele
    verschiedene Klassen vorkommen, in zufälliger Reihenfolge. pool: Liste (Pfad, Beschriftung, Klasse, ...).
    Gibt die Indizes in pool zurück."""
    je_klasse = {}
    for i, (_, _, klasse, *_) in enumerate(pool):
        je_klasse.setdefault(klasse, []).append(i)
    stapel = [rng.sample(idx, len(idx)) for idx in je_klasse.values()]
    rng.shuffle(stapel)
    auswahl = []
    while len(auswahl) < n and any(stapel):
        auswahl += [s.pop() for s in stapel if s][:n - len(auswahl)]
    rng.shuffle(auswahl)
    return auswahl


class MastDetektor:
    """YOLO-Detektor für Schildmasten im ganzen Foto. finde(rgb) -> Liste {x0, y0, x1, y1, score} in Originalpixeln,
    nach Score absteigend. In Tests durch ein Objekt mit derselben Methode ersetzbar."""

    def __init__(self, gewichte: str, imgsz: int = 1280, conf: float = 0.25):
        from ultralytics import YOLO
        self.modell = YOLO(gewichte)
        self.imgsz, self.conf = imgsz, conf

    def finde(self, rgb: np.ndarray) -> list:
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)       # ultralytics erwartet numpy-Bilder in BGR
        r = self.modell.predict(bgr, imgsz=self.imgsz, conf=self.conf, device="cpu", verbose=False)[0]
        rahmen = [{"x0": round(x0, 1), "y0": round(y0, 1), "x1": round(x1, 1), "y1": round(y1, 1), "score": round(s, 3)}
                  for (x0, y0, x1, y1), s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        return sorted(rahmen, key=lambda b: -b["score"])


def lade_detektor(gewichte: str):
    """MastDetektor, wenn die Gewichte existieren und ultralytics importierbar ist, sonst None."""
    if not gewichte or not os.path.exists(gewichte):
        return None
    try:
        return MastDetektor(gewichte)
    except ImportError:
        return None


def baue_app(demo, beispiele=(), n_beispiele=16, detektor=None, leser=None) -> FastAPI:
    """demo: Demonstrator; beispiele: Pool echter Testausschnitte als (Pfad, Beschriftung, Klasse) oder
    (Pfad, Beschriftung, Klasse, ganzes Foto, Rahmen x0 y0 x1 y1[, Hauptschild, Zusatzzeichen]), aus dem
    /api/beispiele bei jedem Aufruf n_beispiele zieht; detektor: optionaler MastDetektor (oder None);
    leser: optionaler TextLeser (src/demo/ocr.py) für Zusatzschilder mit Schrift (oder None)."""
    app = FastAPI(title="Schildkombinationen", docs_url=None, redoc_url=None)
    sperre = threading.Lock()            # Grad-CAM nutzt Gradienten am gemeinsamen Modell
    beispiele = list(beispiele)

    @app.get("/api/info")
    def info():
        return {"epoche": demo.epoche, "n_haupt": len(demo.haupt_klassen), "n_zusatz": len(demo.zusatz_klassen),
                "detektor": detektor is not None, "ocr": leser is not None}

    vorschauen = {}

    def hat_foto(nr):
        return len(beispiele[nr]) >= 5 and os.path.exists(beispiele[nr][3])

    def eintrag(i):
        b = {"nr": i, "url": f"/api/beispiele/{i}", "label": beispiele[i][1]}
        if hat_foto(i):
            b.update(foto=f"/api/beispiele/{i}/foto", vorschau=f"/api/beispiele/{i}/vorschau",
                     rahmen=list(beispiele[i][4]))
        if len(beispiele[i]) >= 7:                      # Label als Struktur, damit die Oberfläche vergleichen kann
            b["soll"] = {"haupt": beispiele[i][5], "zusatz": list(beispiele[i][6])}
        return b

    @app.get("/api/beispiele")
    def beispiel_liste():
        return [eintrag(i) for i in ziehe_beispiele(beispiele, n_beispiele)]

    @app.get("/api/beispiele/{nr}/info")
    def beispiel_info(nr: int):
        pruefe(nr)
        return eintrag(nr)

    def pruefe(nr, foto=False):
        if not 0 <= nr < len(beispiele) or (foto and not hat_foto(nr)):
            raise HTTPException(404, "kein Beispiel mit dieser Nummer")

    @app.get("/api/beispiele/{nr}/foto")
    def beispiel_foto(nr: int):
        pruefe(nr, foto=True)
        return FileResponse(beispiele[nr][3], headers={"Cache-Control": "no-cache"})

    @app.get("/api/beispiele/{nr}/vorschau")
    def beispiel_vorschau(nr: int):
        pruefe(nr, foto=True)
        if nr not in vorschauen:
            bild = cv2.imread(beispiele[nr][3])
            x0, y0, x1, y1 = beispiele[nr][4]
            d = max(3, bild.shape[1] // 120)
            cv2.rectangle(bild, (x0 - d, y0 - d), (x1 + d, y1 + d), (170, 170, 0), d)
            f = 360 / bild.shape[1]
            klein = cv2.resize(bild, (360, round(bild.shape[0] * f)), interpolation=cv2.INTER_AREA)
            vorschauen[nr] = cv2.imencode(".jpg", klein, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        return Response(vorschauen[nr], media_type="image/jpeg")

    @app.get("/api/beispiele/{nr}")
    def beispiel_bild(nr: int):
        pruefe(nr)
        return FileResponse(beispiele[nr][0], headers={"Cache-Control": "no-cache"})

    async def lies_bild(bild: UploadFile) -> np.ndarray:
        daten = await bild.read()
        if len(daten) > MAX_BYTES:
            raise HTTPException(413, "Bild größer als 15 MB")
        try:
            return dekodiere(daten)
        except ValueError as fehler:
            raise HTTPException(400, str(fehler))

    @app.post("/api/finden")
    async def finden(bild: UploadFile = File(...)):
        if detektor is None:
            raise HTTPException(503, "kein Detektor geladen (models/yolo_mast.pt oder ultralytics fehlt)")
        rgb = await lies_bild(bild)
        with sperre:
            rahmen = detektor.finde(rgb)
        return {"breite": rgb.shape[1], "hoehe": rgb.shape[0], "rahmen": rahmen}

    @app.post("/api/erkennen")
    async def erkennen(bild: UploadFile = File(...), gradcam: bool = Form(True), ganzes_bild: bool = Form(False)):
        rgb = await lies_bild(bild)
        with sperre:
            e = demo.vorhersage(rgb)
            if leser is not None and braucht_ocr(e, ganzes_bild):
                e = ergaenze(e, leser.lies(rgb),
                             lambda z, g: regel(e["haupt_klasse"], z, ist_gefahrzeichen(e["haupt_klasse"]), g))
            cam = demo.grad_cam(rgb, "zusatz" if e["zusatz"] else "haupt") if gradcam else None
        aus = antwort(e)
        aus["gradcam"] = als_png(cam) if cam is not None else None
        return aus

    @app.get("/")
    def start():
        return FileResponse(os.path.join(WEB, "index.html"))

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app
