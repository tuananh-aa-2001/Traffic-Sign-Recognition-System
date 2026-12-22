"""Regressionstest der Web-App mit dem echten Modell auf geprüften Testausschnitten (in-process, kein Server).

Die Fälle stammen aus scripts/auswertung/webapp_pruefung.py (am 22.12.2026 richtig erkannt, Hauptschild p >= 0,8,
jedes Zusatzzeichen p >= 0,7, ohne Texterkennung). Wird übersprungen, wenn das Modell fehlt."""

import os
import random

import pytest

MODELL = os.path.join("models", "multitask", "modell.pth")
pytestmark = pytest.mark.skipif(not os.path.exists(MODELL), reason="models/multitask/modell.pth fehlt")

# (Ausschnitt, Hauptschild, Zusatzzeichen) – über den Pfad identifiziert, nicht über den Index im Pool
FAELLE = [
    ("crops/mapillary_gerettet/484699670515864_r1.jpg", "Parken", ["Bus"]),
    ("crops/mapillary/1662049988424607_1.jpg", "Gefahrenstelle", ["Länge einer Strecke"]),
    ("crops/mapillary/346866883733818_0.jpg", "Arbeitsstelle", ["Entfernung"]),
    ("crops/mapillary/177628828025945_0.jpg", "Schleuder Oder Rutschgefahr", ["Bei Nässe"]),
    ("crops/mapillary/1173458997199330_0.jpg", "Gehweg", ["Rad frei"]),
    ("crops/mapillary/878789146183244_0.jpg", "Arbeitsstelle", ["Pfeil rechts"]),
    ("crops/mapillary/3695612140536666_3.jpg", "Gefahrenstelle", ["Straßenbahn"]),
    ("crops/mapillary/141730864586289_1.jpg", "Vorfahrtsstraße", ["Abknickende Vorfahrt"]),
    ("crops/mapillary_gerettet/784802638810388_r1.jpg", "Vorgeschriebene Fahrtrichtung Geradeaus", ["LKW, Bus, Anhänger"]),
    ("crops/mapillary/215422337357996_0.jpg", "Einbahnstraße Rechtsweisend", ["Radverkehr beide Richtungen"]),
    ("crops/mapillary_gerettet/323983596543421_r1.jpg", "Parken", ["Schwerbehinderte"]),
    ("crops/mapillary/1334789900462534_1.jpg", "Verbot Kraftfahrzeuge", ["Landwirtschaft frei"]),
]
OCR_FALL = "crops/mapillary/1238767286602435_0.jpg"   # „Anlieger frei“, EasyOCR liest „Anlleger“

# Zusatz exakt auf der Stichprobe (60 Einträge, random.Random(0), ohne Texterkennung) am 22.12.2026: 53/60 = 88,3 %.
# Schwelle = gemessener Wert minus 5 Prozentpunkte.
ZUSATZ_EXAKT_MIN = 0.833


@pytest.fixture(scope="module")
def demo():
    from src.demo.vorhersage import Demonstrator
    return Demonstrator(MODELL)


@pytest.fixture(scope="module")
def client(demo):
    from fastapi.testclient import TestClient
    from src.demo.webapp import baue_app
    return TestClient(baue_app(demo, [], 0, None, None))


@pytest.fixture(scope="module")
def client_ocr(demo):
    from fastapi.testclient import TestClient
    from src.demo.ocr import lade_leser
    from src.demo.webapp import baue_app
    leser = lade_leser()
    if leser is None:
        pytest.skip("easyocr fehlt")
    return TestClient(baue_app(demo, [], 0, None, leser))


def erkenne(client, pfad):
    from scripts.auswertung.webapp_pruefung import erkenne as _erkenne
    if not os.path.exists(pfad):
        pytest.skip(f"{pfad} fehlt")
    return _erkenne(client, pfad)


@pytest.mark.parametrize("pfad,haupt,zusatz", FAELLE, ids=[os.path.basename(f[0]) for f in FAELLE])
def test_echter_ausschnitt_richtig(client, pfad, haupt, zusatz):
    e = erkenne(client, pfad)
    assert e["haupt"][0]["name"] == haupt
    assert {z["name"] for z in e["zusatz"]} == set(zusatz)


def test_ocr_anlieger_ausgenommen(client_ocr):
    e = erkenne(client_ocr, OCR_FALL)
    assert e["haupt"][0]["name"] == "Verbot Kraftfahrzeuge"
    assert "Anlieger" in e["regel"]["ausgenommen"]


def test_zusatz_exakt_auf_stichprobe(client):
    from scripts.demo.webapp import beispiel_pool
    pool = beispiel_pool()
    if len(pool) < 60:
        pytest.skip("zu wenige Testausschnitte")
    stichprobe = [pool[i] for i in sorted(random.Random(0).sample(range(len(pool)), 60))]
    exakt = sum({z["name"] for z in erkenne(client, crop)["zusatz"]} == set(soll)
                for crop, *_, soll in stichprobe)
    assert exakt / len(stichprobe) >= ZUSATZ_EXAKT_MIN, f"Zusatz exakt {exakt}/{len(stichprobe)}"
