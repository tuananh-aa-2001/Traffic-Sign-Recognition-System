import os
import random

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from src.demo.vorhersage import Demonstrator
from src.demo.webapp import baue_app, ziehe_beispiele
from src.models.multitask import MultiTaskResNet


@pytest.fixture
def client(tmp_path):
    """Web-App mit zufällig initialisiertem Mini-Modell und einem Beispielbild."""
    haupt, zusatz = ["Parken", "Ueberholverbot", "Gehweg"], ["Rad frei", "LKW, Bus, Anhänger"]
    m = MultiTaskResNet(len(haupt), len(zusatz), pretrained=False)
    pfad = os.path.join(tmp_path, "modell.pth")
    torch.save({"model": m.state_dict(), "config": {"data": {"image_size": 64, "clahe": True}}, "epoche": 3,
                "haupt_klassen": haupt, "zusatz_klassen": zusatz}, pfad)
    beispiel = os.path.join(tmp_path, "beispiel.jpg")
    cv2.imwrite(beispiel, np.full((90, 50, 3), 128, np.uint8))
    return TestClient(baue_app(Demonstrator(pfad), [(beispiel, "Parken + Rad frei", "Rad frei")]))


def png(h=90, w=50):
    bild = np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8)
    return cv2.imencode(".png", bild)[1].tobytes()


def test_erkennen_liefert_erkennung_regel_und_gradcam(client):
    r = client.post("/api/erkennen", files={"bild": ("a.png", png(), "image/png")}, data={"gradcam": "true"})
    assert r.status_code == 200
    e = r.json()
    assert len(e["haupt"]) == 3 and all(0 <= h["p"] <= 1 for h in e["haupt"])
    assert {"gilt_fuer", "ausgenommen", "nicht_betroffen", "text"} <= e["regel"].keys()
    assert e["gradcam"].startswith("data:image/png;base64,")
    assert isinstance(e["unsicher"], bool) and e["unsicher"] == bool(e["gruende"])


def test_erkennen_ohne_gradcam(client):
    r = client.post("/api/erkennen", files={"bild": ("a.png", png(), "image/png")}, data={"gradcam": "false"})
    assert r.status_code == 200 and r.json()["gradcam"] is None


def test_kaputtes_bild_gibt_400(client):
    r = client.post("/api/erkennen", files={"bild": ("a.png", b"kein bild", "image/png")})
    assert r.status_code == 400


def test_info_und_beispiele(client):
    assert client.get("/api/info").json()["epoche"] == 3
    liste = client.get("/api/beispiele").json()
    assert liste == [{"nr": 0, "url": "/api/beispiele/0", "label": "Parken + Rad frei"}]
    assert client.get("/api/beispiele/0").status_code == 200
    assert client.get("/api/beispiele/5").status_code == 404


def test_ziehe_beispiele_zufaellig_und_vielfaeltig():
    pool = [(f"{k}{i}.jpg", f"{k}{i}", k) for k in "ABCD" for i in range(10)]
    auswahl = ziehe_beispiele(pool, 4, random.Random(1))
    assert len(auswahl) == 4 and len(set(auswahl)) == 4
    assert {pool[i][2] for i in auswahl} == set("ABCD")            # je Klasse eins, solange n reicht
    assert ziehe_beispiele(pool, 4, random.Random(2)) != auswahl  # anderer Zufall, andere Bilder
    assert len(ziehe_beispiele(pool[:3], 16)) == 3                  # nie mehr als der Pool hat


def test_startseite_und_statische_dateien(client):
    assert "Schildkombinationen" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200


def test_gruende_nennen_ursache():
    from src.demo.webapp import gruende
    sicher = {"haupt": [("Parken", 0.9)], "zusatz_knapp": [("PKW", 0.2)]}
    assert gruende(sicher) == []
    unsicher = {"haupt": [("Parken", 0.3)], "zusatz_knapp": [("PKW", 0.45)]}
    g = gruende(unsicher)
    assert len(g) == 2 and "30 %" in g[0] and "PKW (45 %)" in g[1]


class FakeDetektor:
    """Ersetzt den YOLO-Detektor: liefert feste Rahmen und merkt sich die Bildgröße."""
    def __init__(self):
        self.groessen = []

    def finde(self, rgb):
        self.groessen.append(rgb.shape)
        return [{"x0": 10.0, "y0": 5.0, "x1": 40.0, "y1": 80.0, "score": 0.9}]


def app_mit(tmp_path, detektor):
    m = MultiTaskResNet(2, 1, pretrained=False)
    pfad = os.path.join(tmp_path, "modell.pth")
    torch.save({"model": m.state_dict(), "config": {"data": {"image_size": 64, "clahe": True}}, "epoche": 1,
                "haupt_klassen": ["Parken", "Gehweg"], "zusatz_klassen": ["Rad frei"]}, pfad)
    return TestClient(baue_app(Demonstrator(pfad), [], detektor=detektor))


def test_finden_mit_fake_detektor(tmp_path):
    fake = FakeDetektor()
    c = app_mit(tmp_path, fake)
    assert c.get("/api/info").json()["detektor"] is True
    r = c.post("/api/finden", files={"bild": ("foto.png", png(120, 200), "image/png")})
    assert r.status_code == 200
    assert r.json() == {"breite": 200, "hoehe": 120,
                        "rahmen": [{"x0": 10.0, "y0": 5.0, "x1": 40.0, "y1": 80.0, "score": 0.9}]}
    assert fake.groessen == [(120, 200, 3)]
    assert c.post("/api/finden", files={"bild": ("a.png", b"kein bild", "image/png")}).status_code == 400


def test_ohne_detektor_meldet_info_false_und_finden_503(client):
    assert client.get("/api/info").json()["detektor"] is False
    r = client.post("/api/finden", files={"bild": ("foto.png", png(), "image/png")})
    assert r.status_code == 503


def test_lade_detektor_ohne_gewichte_gibt_none(tmp_path):
    from src.demo.webapp import lade_detektor
    assert lade_detektor(os.path.join(tmp_path, "fehlt.pt")) is None
    assert lade_detektor("") is None


# ---------------------------------------------------------------- Texterkennung (ohne EasyOCR, mit festem Text)
from src.demo.ocr import ENTFERNUNG, TEXT, ZEIT, braucht_ocr, deute, ergaenze  # noqa: E402
from src.utils.zielgruppen import regel  # noqa: E402


def lies(*teile):
    return [(t, 0.9) for t in teile]


def test_deute_zerlegt_den_ganzen_text():
    d = deute(lies("Lieferverkehr frei", "Mo-Fr 7-19 h"))
    assert d["ausgenommen"] == ["Lieferverkehr"] and d["bedingungen"] == ["Zeit: Mo-Fr 7-19 h"]
    assert set(d["klassen"]) == {TEXT, ZEIT}
    assert deute(lies("STOP", "8Om"))["hinweise"] == ["Halt in 80m"]
    assert deute(lies("STOP", "8Om"))["klassen"] == [ENTFERNUNG]
    assert deute(lies("7,5 t"))["klassen"] == []                   # Gewicht allein: oft vom Hauptschild
    assert deute(lies("Anlieger frei", "7,5 t"))["nur_fuer"] == ["Fahrzeuge über 7,5 t"]
    assert deute(lies("Bewohner mit Parkausweis Nr. 12 frei"))["ausgenommen"] == ["Bewohner mit Parkausweis Nr. 12"]
    assert deute(lies("Vorsicht", "Schulkinder"))["hinweise"] == ["Text: „Vorsicht Schulkinder“"]
    assert deute(lies("frei"))["klassen"] == []                    # „frei“ allein: Sinnbild-Schild
    assert deute(lies("[800"), "Arbeitsstelle")["hinweise"] == ["in 800 m (Einheit nicht gelesen)"]
    assert deute(lies("[800"), "Halteverbot")["klassen"] == []       # ohne Gefahrzeichen keine Entfernung
    assert deute([("Vorsicht", 0.2)])["text"] == ""                # zu unsicher gelesen


def test_ergaenze_baut_die_regel_aus_dem_text():
    e = {"haupt_klasse": "Verbot Der Einfahrt", "zusatz_vorhanden": 0.97, "zusatz": [],
         "zusatz_knapp": [(TEXT, 0.45), ("Zeitangabe", 0.3)], "regel": {}}
    assert braucht_ocr(e)
    neu = ergaenze(e, lies("Anlieger frei"), lambda z, g: regel("VerbotDerEinfahrt", z, False, g))
    assert [n for n, _ in neu["zusatz"]] == [TEXT] and neu["zusatz_knapp"] == []
    assert neu["regel"]["ausgenommen"] == ["Anlieger"] and neu["regel"]["unklar"] == []
    assert neu["ocr"] == {"text": "Anlieger frei", "klasse": TEXT, "korrigiert": ""}


def test_kein_ocr_ohne_zusatzschild():
    assert not braucht_ocr({"zusatz_vorhanden": 0.1, "zusatz": []})
    assert not braucht_ocr({"zusatz_vorhanden": 0.9, "zusatz": [("Rad frei", 0.9)]})


def test_beispiel_mit_ganzem_foto(tmp_path):
    haupt, zusatz = ["Parken", "Gehweg"], ["Rad frei"]
    m = MultiTaskResNet(len(haupt), len(zusatz), pretrained=False)
    pfad = os.path.join(tmp_path, "modell.pth")
    torch.save({"model": m.state_dict(), "config": {"data": {"image_size": 64, "clahe": True}}, "epoche": 1,
                "haupt_klassen": haupt, "zusatz_klassen": zusatz}, pfad)
    foto, aus = os.path.join(tmp_path, "foto.jpg"), os.path.join(tmp_path, "aus.jpg")
    cv2.imwrite(foto, np.full((300, 400, 3), 100, np.uint8))
    cv2.imwrite(aus, np.full((60, 30, 3), 100, np.uint8))
    c = TestClient(baue_app(Demonstrator(pfad), [(aus, "Parken + Rad frei", "Rad frei", foto, (100, 50, 130, 110))]))
    b = c.get("/api/beispiele").json()[0]
    assert b["rahmen"] == [100, 50, 130, 110] and b["foto"].endswith("/foto")
    assert c.get(b["foto"]).status_code == 200
    v = c.get(b["vorschau"])
    assert v.status_code == 200 and v.headers["content-type"] == "image/jpeg"
    assert c.get("/api/beispiele/5/vorschau").status_code == 404


def test_deute_faelle_aus_dem_code_review():
    assert deute(lies("1.000"), "Arbeitsstelle")["hinweise"] == ["in 1000 m (Einheit nicht gelesen)"]
    assert deute(lies("3,80 m"), "Verbot")["klassen"] == []          # Höhe, keine Uhrzeit, keine Entfernung
    assert deute(lies("2,2 m"), "Verbot")["klassen"] == []           # Breite vom Hauptschild
    assert deute(lies("Lido frei"))["ausgenommen"] == ["Lido"]         # „do“ ist kein Donnerstag
    assert deute(lies("Linienbus 2025"), "Kinder")["klassen"] == [TEXT]  # Jahreszahl ist keine Entfernung
    assert deute(lies("Schulbus 8OO m"))["hinweise"][0] == "in 800 m"
    assert deute(lies("Mo-Fr 0700-1700"))["bedingungen"] == ["Zeit: Mo-Fr 0700-1700"]


def test_kein_ocr_auf_ganzem_strassenfoto():
    e = {"zusatz_vorhanden": 0.9, "zusatz": []}
    assert braucht_ocr(e) and not braucht_ocr(e, ganzes_bild=True)


def test_deute_faelle_aus_dem_zweiten_code_review():
    assert deute(lies("Baustelle bis 2030"), "Arbeitsstelle")["klassen"] == [TEXT]   # Jahreszahl
    assert deute(lies("2.000"), "Arbeitsstelle")["hinweise"] == ["in 2000 m (Einheit nicht gelesen)"]
    assert deute(lies("Weihnachtsmarkt"))["bedingungen"] == []                        # „nachts“ im Wort
    d = deute(lies("Mofa frei Mo 8-12"))
    assert d["ausgenommen"] == ["Mofa"] and d["bedingungen"] == ["Zeit: Mo 8-12"]


def test_parkschein_und_einzelbuchstaben():
    d = deute(lies("P", "mil Parkschein"), "Parken")
    assert d["bedingungen"] == ["nur mit Parkschein"] and d["hinweise"] == []
    e = {"haupt_klasse": "Parken", "zusatz_vorhanden": 0.95, "zusatz": [], "zusatz_knapp": [], "regel": {}}
    neu = ergaenze(e, lies("P", "mil Parkschein"), lambda z, g: regel("Parken", z, False, g))
    assert neu["ocr_anzeige"] == {TEXT: "nur mit Parkschein"}
    assert neu["regel"]["bedingungen"] == ["nur mit Parkschein"]


def test_deute_faelle_aus_dem_dritten_code_review():
    from src.demo.ocr import NAESSE, STRECKE, _anzeige
    assert deute(lies("P Anlieger frei"), "Parken")["ausgenommen"] == ["Anlieger"]
    d = deute(lies("Bei Nässe Anlieger frei"), "Parken")
    assert d["ausgenommen"] == ["Anlieger"] and _anzeige(NAESSE, d) == "bei Nässe"
    assert _anzeige(TEXT, d) == "Anlieger frei"                        # „bei Nässe“ nicht doppelt
    d = deute(lies("auf 2 km 800 m"), "Gefahrenstelle")
    assert _anzeige(STRECKE, d) == "auf 2 km" and _anzeige(ENTFERNUNG, d) == "in 800 m"
    assert deute(lies("Schneeketten"))["bedingungen"] == []               # kein „bei Schnee“
    assert deute(lies("7,5 t Mo-Fr"), "VerbotFuerKraftfahrzeuge")["nur_fuer"] == []   # Gewicht vom Hauptschild
    assert deute(lies("Anlieger frei 7,5 t"))["nur_fuer"] == ["Fahrzeuge über 7,5 t"]


def test_wortkorrektur_und_gruppe_ohne_frei():
    from src.demo.ocr import korrigiere
    assert korrigiere("Anlleger") == "Anlieger" and korrigiere("mil Parkschein") == "mit Parkschein"
    assert korrigiere("Heidelberg Perlenau") == "Heidelberg Perlenau"           # Ortsnamen bleiben
    d = deute(lies("Anlleger"), "VerbotFuerKraftfahrzeuge")
    assert d["ausgenommen"] == ["Anlieger"] and d["korrigiert"] == "Anlieger"
    assert deute(lies("Anlieger", "Lieferverkehr frei"))["ausgenommen"] == ["Anlieger", "Lieferverkehr"]
    assert deute(lies("Bewohner mit Parkausweis Nr. 12"), "Parken")["ausgenommen"] == []   # kein „Bewohner frei“
