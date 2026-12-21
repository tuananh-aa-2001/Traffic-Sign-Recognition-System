"""Rahmen (x0, y0, x1, y1) in Pixeln: IoU und eindeutige Zuordnung Hand-Rahmen <-> Detektor-Rahmen."""


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    schnitt = ix * iy
    vereinigung = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - schnitt
    return schnitt / vereinigung if vereinigung > 0 else 0.0


def zuordnen(hand, det, schwelle=0.5):
    """Gierig nach absteigender IoU, jeder Rahmen höchstens einmal.

    Rückgabe: Liste gleicher Länge wie hand, je Eintrag der Index in det oder None (übersehen)."""
    paare = sorted(((iou(h, d), i, j) for i, h in enumerate(hand) for j, d in enumerate(det)), reverse=True)
    treffer, belegt = [None] * len(hand), set()
    for wert, i, j in paare:
        if wert < schwelle:
            break
        if treffer[i] is None and j not in belegt:
            treffer[i] = j
            belegt.add(j)
    return treffer
