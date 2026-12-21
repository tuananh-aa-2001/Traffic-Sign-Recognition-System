from src.utils.rahmen import iou, zuordnen


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert abs(iou((0, 0, 10, 10), (5, 0, 15, 10)) - 50 / 150) < 1e-9


def test_zuordnen_eindeutig_und_schwelle():
    hand = [(0, 0, 10, 10), (100, 100, 120, 140), (300, 300, 310, 310)]
    det = [(101, 101, 121, 141), (1, 0, 11, 10), (0, 0, 10, 10), (305, 300, 315, 310)]
    # bester Partner gewinnt, ein Detektor-Rahmen nur einmal; IoU 1/3 bleibt unter 0,5
    assert zuordnen(hand, det, 0.5) == [2, 0, None]
    assert zuordnen(hand, det, 0.3) == [2, 0, 3]
    assert zuordnen(hand, [], 0.5) == [None, None, None]
    assert zuordnen([], det, 0.5) == []
