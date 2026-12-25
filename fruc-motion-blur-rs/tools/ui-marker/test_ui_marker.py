"""Drives the window with real mouse and key events, without showing it (Qt's offscreen platform),
on a copy of the data. Run: python test_ui_marker.py [folder for screenshots]"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).parent))

import ui_marker as u  # noqa: E402
from PySide6.QtCore import QPoint, QPointF, Qt  # noqa: E402
from PySide6.QtGui import QWheelEvent  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

shots = Path(sys.argv[1]) if len(sys.argv) > 1 else None
tmp = Path(tempfile.mkdtemp())
for n in ("cs2_flick", "roblox"):
    shutil.copytree(u.CLIPS / n, tmp / n, ignore=shutil.ignore_patterns("areas.json"))
u.CLIPS = tmp
app = QApplication([])
w = u.Window()
w.show()
app.processEvents()
c = w.canvas
c.fit()


def shot(name):
    if shots:
        w.grab().save(str(shots / f"{name}.png"))


def view(x, y):
    return c.to_view((x, y)).toPoint()


def click(x, y, b=Qt.LeftButton):
    QTest.mouseMove(c, view(x, y))
    QTest.mouseClick(c, b, Qt.NoModifier, view(x, y))


def drag(a, b, button=Qt.LeftButton, mod=Qt.NoModifier):
    QTest.mousePress(c, button, mod, a)
    QTest.mouseMove(c, (a + b) / 2)
    QTest.mouseMove(c, b)
    QTest.mouseRelease(c, button, mod, b)


def wheel(at, d):
    QApplication.sendEvent(c, QWheelEvent(QPointF(at), QPointF(at), QPoint(), QPoint(0, d), Qt.NoButton,
                                          Qt.NoModifier, Qt.NoScrollPhase, False))


def key(k, m=Qt.NoModifier):
    QTest.keyClick(w, k, m)


def saved(name="cs2_flick"):
    return json.loads((tmp / name / "areas.json").read_text("utf-8"))


assert w.clip.dir.name == "cs2_flick"
shot("1_start")
# zoom keeps the point under the mouse; dragging with the middle and right button moves
at = view(2300, 1000)
before, z = c.to_pic(at), c.zoom
wheel(at, 600)
assert c.zoom > 2 * z and (c.to_pic(at) - before).manhattanLength() < 0.01
for b in (Qt.MiddleButton, Qt.RightButton):
    o = QPointF(c.off)
    drag(QPoint(300, 300), QPoint(360, 340), b)
    assert c.off - o == QPointF(60, 40)
assert not c.areas and not c.draft
key(Qt.Key_F)
assert abs(c.zoom - z) < 1e-9
# pen: three corners, then the first one again
for p in ((100, 100), (400, 120), (300, 400), (100, 100)):
    click(*p)
assert len(c.areas) == 1 and len(c.areas[0]["pts"]) == 3 and saved()["areas"] == c.areas
# pen closed with Enter does not confirm the clip; Backspace takes a point back, Esc all
for p in ((600, 100), (800, 100), (900, 300), (700, 300)):
    click(*p)
key(Qt.Key_Backspace)
assert len(c.draft) == 3
key(Qt.Key_Return)
assert len(c.areas) == 2 and w.clip.dir.name == "cs2_flick" and not saved()["done"]
click(50, 50)
key(Qt.Key_Escape)
assert not c.draft and len(c.areas) == 2
# box, and a hole in it
key(Qt.Key_R)
drag(view(1000, 600), view(1400, 900))
key(Qt.Key_C)
drag(view(1100, 700), view(1200, 800))
key(Qt.Key_C)
assert [a["cut"] for a in c.areas] == [False, False, False, True]
x, y = zip(*c.areas[2]["pts"])
assert abs(min(x) - 1000) < 4 and abs(max(x) - 1400) < 4 and abs(max(y) - 900) < 4
shot("2_areas")
# edit: move a corner, then a whole area; undo both; delete
key(Qt.Key_E)
click(1050, 650)
assert c.sel == 2
p0 = json.dumps(c.areas)
drag(view(*c.areas[2]["pts"][0]), view(900, 500))
assert abs(c.areas[2]["pts"][0][0] - 900) < 4 and c.areas[2]["pts"][1] == json.loads(p0)[2]["pts"][1]
drag(view(1050, 650), view(1150, 650))
assert abs(c.areas[2]["pts"][1][0] - json.loads(p0)[2]["pts"][1][0] - 100) < 4
key(Qt.Key_Z, Qt.ControlModifier)
key(Qt.Key_Z, Qt.ControlModifier)
assert json.dumps(c.areas) == p0 and saved()["areas"] == c.areas
click(1050, 650)
key(Qt.Key_Delete)
assert len(c.areas) == 3
# an area for one moment only: O flips the one just drawn, later ones are for the whole clip again
key(Qt.Key_D)
key(Qt.Key_R)
drag(view(200, 600), view(500, 800))
assert c.areas[-1]["moment"] is None and w.b_only.isEnabled() and not w.b_only.isChecked()
key(Qt.Key_O)
assert c.moment == 1 and c.areas[-1]["moment"] == 1 and w.b_only.isChecked()
assert saved()["areas"] == c.areas
drag(view(1600, 900), view(1900, 1100))
assert c.areas[-1]["moment"] is None and len(c.visible_areas()) == 5
shot("6_moment")
key(Qt.Key_Delete)
assert not w.b_only.isEnabled()
key(Qt.Key_O)
key(Qt.Key_E)
click(350, 700)
assert w.b_only.isChecked()
key(Qt.Key_A)
assert len(c.visible_areas()) == 3 and c.sel is None
# and back to the whole clip through Edit, with undo
key(Qt.Key_D)
click(350, 700)
key(Qt.Key_O)
assert c.areas[-1]["moment"] is None and c.sel == len(c.areas) - 1
key(Qt.Key_Z, Qt.ControlModifier)
assert c.areas[-1]["moment"] == 1
key(Qt.Key_A)
# a whole-clip area that is missing in one picture: H there, still selectable, H again brings it back
key(Qt.Key_E)
click(270, 200)
n0 = c.sel
key(Qt.Key_D)
assert c.sel == n0
key(Qt.Key_H)
assert c.areas[n0]["hide"] == [1] and w.b_hide.isChecked() and n0 not in [i for i, _ in c.visible_areas()]
assert saved()["areas"] == c.areas
key(Qt.Key_A)
assert n0 in [i for i, _ in c.visible_areas()]
key(Qt.Key_D)
shot("8_hidden")
key(Qt.Key_Escape)
click(270, 200)
assert c.sel == n0
key(Qt.Key_H)
assert "hide" not in c.areas[n0]
key(Qt.Key_A)
# circle: fills the dragged box, any direction; Shift makes it exact; the sides and the whole can be moved
key(Qt.Key_Q)
drag(view(1300, 1200), view(1100, 1100))
a = c.areas[-1]
x, y = zip(*a["pts"])
assert len(a["pts"]) == 48 and abs(min(x) - 1100) < 4 and abs(max(x) - 1300) < 4 and abs(max(y) - 1200) < 4
key(Qt.Key_Z, Qt.ControlModifier)
drag(view(1100, 1100), view(1300, 1180), mod=Qt.ShiftModifier)
l, t, r, b = c.areas[-1]["round"]
assert abs((r - l) - (b - t)) < 0.3 and abs(r - l - 200) < 4
key(Qt.Key_E)
drag(view(r, (t + b) / 2), view(r + 100, (t + b) / 2))
l2, t2, r2, b2 = c.areas[-1]["round"]
assert (l2, t2, b2) == (l, t, b) and abs(r2 - r - 100) < 4 and abs(max(p[0] for p in c.areas[-1]["pts"]) - r2) < 0.2
shot("5_circle")
drag(view((l2 + r2) / 2, (t + b) / 2 + 20), view((l2 + r2) / 2, (t + b) / 2 - 80))
l3, t3, r3, b3 = c.areas[-1]["round"]
assert abs(t3 - t + 100) < 4 and abs((b3 - t3) - (b - t)) < 0.3 and abs(l3 - l) < 4
assert saved()["areas"] == c.areas
click((l3 + r3) / 2, (t3 + b3) / 2)
key(Qt.Key_Delete)
# suggestions
n = len(c.areas)
key(Qt.Key_U)
assert len(c.areas) == n + len(c.suggested) > n
shot("3_suggested_used")
# video: opens at this picture, plays, scrubs, cannot be drawn on, and goes back to the same picture
from PySide6.QtCore import QEventLoop, QTimer  # noqa: E402


def wait(until, ms=9000):
    loop, t = QEventLoop(), QTimer()
    n = [0]

    def look():
        n[0] += 40
        if until() or n[0] > ms:
            loop.quit()

    t.timeout.connect(look)
    t.start(40)
    loop.exec()
    assert until(), "waited too long"


key(Qt.Key_D)
key(Qt.Key_D)
vid, areas, still = w.video, json.dumps(c.areas), c.pix.cacheKey()
key(Qt.Key_V)
assert w.watching and vid.isVisible() and not w.tools[u.PEN].isEnabled()
wait(lambda: c.pix.cacheKey() != still)
wait(lambda: abs(vid.player.position() - w.clip.meta["times"][2] * 1000) < 60)
assert (c.pix.width(), c.pix.height()) == (w.clip.meta["width"], w.clip.meta["height"])
wait(lambda: abs(vid.player.duration() - w.clip.meta["duration"] * 1000) < 200)
shot("7_video")
key(Qt.Key_R)
drag(view(200, 200), view(600, 500))
key(Qt.Key_Delete)
assert json.dumps(c.areas) == areas and not c.draft
p0 = vid.player.position()
key(Qt.Key_Space)
wait(lambda: vid.player.position() > p0 + 300)
assert vid.b_play.text() == "Pause"
key(Qt.Key_Space)
assert vid.b_play.text() == "Play"
old = c.pix.cacheKey()
QTest.mouseClick(vid.line, Qt.LeftButton, Qt.NoModifier, QPoint(int(vid.line.x_of(8000)), 41))
wait(lambda: abs(vid.player.position() - 8000) < 80 and c.pix.cacheKey() != old)
key(Qt.Key_A)
wait(lambda: abs(vid.player.position() - 7800) < 80)
key(Qt.Key_V)
assert not w.watching and not vid.isVisible() and c.moment == 2 and w.s_moment.value() == 2 and w.tools[u.PEN].isEnabled()
app.processEvents()
assert c.pix.toImage() == u.QPixmap(str(w.clip.dir / "2.jpg")).toImage()
# a number on the timeline opens that picture
key(Qt.Key_V)
wait(lambda: vid.ready and vid.line.length > 1)
QTest.mouseClick(vid.line, Qt.LeftButton, Qt.NoModifier, QPoint(int(vid.line.x_of(w.clip.meta["times"][5] * 1000)), 15))
assert not w.watching and c.moment == 5 and c.pix.toImage() == u.QPixmap(str(w.clip.dir / "5.jpg")).toImage()
# a frame around several areas: only those completely inside; delete them at once, undo at once
key(Qt.Key_R)
for x in (1900, 2000, 2100):
    drag(view(x, 1250), view(x + 60, 1300))
key(Qt.Key_E)
n = len(c.areas)
drag(view(1870, 1230), view(2080, 1320))
assert len(c.group) == 2 and w.b_del.isEnabled() and c.sel is None
key(Qt.Key_H)
assert [a.get("hide") for a in c.areas[-3:]] == [[c.moment]] * 2 + [None]
key(Qt.Key_Z, Qt.ControlModifier)
drag(view(1870, 1230), view(2080, 1320))
shot("9_group")
key(Qt.Key_Delete)
assert len(c.areas) == n - 2 and not c.group and saved()["areas"] == c.areas
key(Qt.Key_Z, Qt.ControlModifier)
assert len(c.areas) == n
drag(view(1870, 1230), view(2080, 1320))
click(1000, 1300)
assert not c.group
# copy two areas into the next picture, drag them together, undo; a second paste at the same place adds nothing
n, k0 = len(c.areas), c.moment
drag(view(1870, 1230), view(2080, 1320))
two = [c.areas[i] for i in c.group]
assert len(two) == 2 and w.b_copy.isEnabled() and not w.b_paste.isEnabled()
key(Qt.Key_C, Qt.ControlModifier)
assert not c.cut and w.b_paste.isEnabled()
key(Qt.Key_D)
key(Qt.Key_P)
key(Qt.Key_V, Qt.ControlModifier)
assert not w.watching and len(c.areas) == n + 2 and c.tool == u.EDIT and len(c.group) == 2
assert [(a["pts"], a["moment"]) for a in c.areas[-2:]] == [(a["pts"], k0 + 1) for a in two]
key(Qt.Key_V, Qt.ControlModifier)
assert len(c.areas) == n + 2
drag(view(1930, 1275), view(1930, 1375))
assert all(abs(a["pts"][0][1] - b["pts"][0][1] - 100) < 4 for a, b in zip(c.areas[-2:], two)) and len(c.group) == 2
assert saved()["areas"] == c.areas
key(Qt.Key_Z, Qt.ControlModifier)
assert [a["pts"] for a in c.areas[-2:]] == [a["pts"] for a in two]
key(Qt.Key_Z, Qt.ControlModifier)
assert len(c.areas) == n
key(Qt.Key_A)
key(Qt.Key_A, Qt.ControlModifier)
assert len(c.group) == len(c.visible_areas()) > 5 and c.moment == k0
shot("10_copy")
# delete everything, and back
all_of_them = json.dumps(c.areas)
w.b_all.click()
assert not c.areas and not saved()["areas"] and not w.b_all.isEnabled()
key(Qt.Key_Z, Qt.ControlModifier)
assert json.dumps(c.areas) == all_of_them and saved()["areas"] == c.areas
# the AI's areas: replace everything, undo brings the own ones back
mine = json.dumps(c.areas)
w.clip.ai = [{"pts": [[0, 0], [50, 0], [50, 50]], "cut": False, "moment": 3}]
w.refresh()
assert w.b_ai.isVisible() and not w.b_use.isVisible()
w.b_ai.click()
assert c.areas == w.clip.ai and c.areas is not w.clip.ai
key(Qt.Key_Z, Qt.ControlModifier)
assert json.dumps(c.areas) == mine
# the file is held by another program (like a virus scanner): no message, saved as soon as it is free
said = []
u.QMessageBox.warning = lambda *a: said.append(a[-1])
f = tmp / "cs2_flick" / "areas.json"
n = len(c.areas)
hold = open(f)
for x in (900, 1000, 1100, 1200):
    key(Qt.Key_R)
    drag(view(x, 1300), view(x + 50, 1350))
assert len(json.loads(f.read_text("utf-8"))["areas"]) == n and w.waiting and not said
hold.close()
wait(lambda: not w.waiting)
assert saved()["areas"] == c.areas and len(c.areas) == n + 4 and not said
# confirm goes on; the state survives a restart
key(Qt.Key_Return)
assert saved()["done"] and w.clip.dir.name == "roblox"
shot("4_next")
u.QMessageBox.question = lambda *a: QMessageBox.No
key(Qt.Key_Return)
assert not w.clip.done
w2 = u.Window()
assert w2.clip.dir.name == "roblox" and sum(x.done for x in w2.clips) == 1
assert w2.clips[0].areas == saved()["areas"]
del w, w2, c
shutil.rmtree(tmp, ignore_errors=True)
print("all checks passed")
