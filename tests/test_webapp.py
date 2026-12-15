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
