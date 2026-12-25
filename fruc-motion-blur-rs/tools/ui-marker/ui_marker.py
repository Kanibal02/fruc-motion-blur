"""UI Marker: mark the UI (HUD) in game clips once per clip, as examples for the AI masking test.

Start it with "UI Marker.cmd". Everything is saved at once, per clip, to
compare/ai/clips/<name>/areas.json; the videos themselves are never changed.
"""

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtMultimedia import QMediaPlayer, QVideoSink
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFileDialog, QFrame, QHBoxLayout, QLabel, QMessageBox, QPushButton,
    QSizePolicy, QSlider, QVBoxLayout, QWidget,
)

ROOT = Path(__file__).resolve().parents[2]
CLIPS = ROOT / "compare" / "ai" / "clips"
FFMPEG = ROOT.parent / "ffmpeg" / "bin" / "ffmpeg.exe"
MASKER = ROOT / "compare" / "r13" / "maskx.exe"  # writes the engine's own UI mask as a video
AI = ROOT / "compare" / "ai"  # suggest.py draws the areas of a new clip with the trained network
MOMENTS = 8
NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

PEN, RECT, ROUND, EDIT = "pen", "rect", "round", "edit"


def oval(x0, y0, x1, y1, n=48):
    """The points of a circle or oval that fills this box."""
    cx, cy, a, b = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) / 2, (y1 - y0) / 2
    return [[round(cx + a * math.cos(2 * math.pi * k / n), 1), round(cy + b * math.sin(2 * math.pi * k / n), 1)]
            for k in range(n)]


def handles(area):
    """The points that can be dragged: the corners, or the left, top, right and bottom of a circle."""
    if area.get("round"):
        x0, y0, x1, y1 = area["round"]
        return [[x0, (y0 + y1) / 2], [(x0 + x1) / 2, y0], [x1, (y0 + y1) / 2], [(x0 + x1) / 2, y1]]
    return area["pts"]


# ---------------------------------------------------------------- clips on disk


def run(args, **kw):
    return subprocess.run([str(a) for a in args], capture_output=True, stdin=subprocess.DEVNULL,
                          creationflags=NO_WINDOW, **kw)


def probe(video):
    r = run([FFMPEG.with_name("ffprobe.exe"), "-v", "error", "-select_streams", "v:0", "-show_entries",
             "stream=width,height:format=duration", "-of", "json", video], text=True)
    d = json.loads(r.stdout or "{}")
    s = (d.get("streams") or [{}])[0]
    return int(s.get("width", 0)), int(s.get("height", 0)), float(d.get("format", {}).get("duration", 0))


def suggest(video, start, length, w, h):
    """Areas the engine itself takes for UI in most of a stretch of the clip, as polygons."""
    if not MASKER.exists():
        return []
    try:
        import cv2
        import numpy as np
    except ImportError:
        return []
    out = CLIPS / "_mask.mp4"
    run([MASKER, "render", "-i", video, "--ss", f"{start:.2f}", "-t", f"{length:.2f}", "-o", out,
         "--qp", "8", "--samples", "16", "--debug-view", "mask"])
    if not out.exists():
        return []
    raw = run([FFMPEG, "-v", "error", "-i", out, "-vf", "fps=10,format=gray", "-f", "rawvideo", "-"]).stdout
    out.unlink()
    w2, h2 = w & ~1, h & ~1
    n = len(raw) // (w2 * h2)
    if n < 3:
        return []
    m = np.frombuffer(raw[: n * w2 * h2], np.uint8).reshape(n, h2, w2)
    steady = ((m > 125).mean(0) > 0.45).astype(np.uint8) * 255
    k = max(3, h // 120) | 1
    steady = cv2.morphologyEx(steady, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    areas = []
    for c in cv2.findContours(steady, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(c) < (h / 1440) ** 2 * 90:
            continue
        p = cv2.approxPolyDP(c, max(1.0, h / 720), True).reshape(-1, 2)
        if len(p) >= 3:
            areas.append([[int(x), int(y)] for x, y in p])
    return areas


def import_clip(video, log=lambda t: None):
    """Takes MOMENTS pictures out of a video. Returns the clip's folder, or an error text."""
    video = Path(video)
    w, h, dur = probe(video)
    if not w or dur <= 0:
        return f"{video.name}: not a readable video"
    base = re.sub(r"[^\w-]+", "_", video.stem).strip("_")[:40] or "clip"
    for c in load_clips():
        if c.meta["video"] == str(video):
            return c.dir  # already here
    d, i = CLIPS / base, 2
    while d.exists():
        d, i = CLIPS / f"{base}_{i}", i + 1
    d.mkdir(parents=True)
    times = []
    for k in range(MOMENTS):
        t = dur * (k + 0.5) / MOMENTS
        log(f"{video.name}: picture {k + 1} of {MOMENTS}")
        run([FFMPEG, "-v", "error", "-y", "-ss", f"{t:.3f}", "-i", video, "-frames:v", "1", "-pix_fmt",
             "yuvj420p", "-q:v", "2", d / f"{len(times)}.jpg"])
        if (d / f"{len(times)}.jpg").exists():
            times.append(round(t, 3))
    if not times:
        d.rmdir()
        return f"{video.name}: no pictures could be read"
    log(f"{video.name}: looking for UI")
    meta = {"video": str(video), "width": w, "height": h, "duration": dur, "times": times, "suggested": []}
    (d / "clip.json").write_text(json.dumps(meta), "utf-8")
    if not ai_areas(d):
        length = min(3.0, dur)
        meta["suggested"] = suggest(video, max(0.0, dur * 0.5 - length / 2), length, w, h)
        (d / "clip.json").write_text(json.dumps(meta), "utf-8")
    return d


def ai_areas(folder):
    """Lets the network draw the areas; they become the clip's areas to correct. False if there is no network."""
    python, net = AI / "venv" / "Scripts" / "python.exe", AI / "nets" / "marker.pt"
    if not (python.exists() and net.exists()):
        return False
    run([python, AI / "suggest.py", "marker", folder])
    f = folder / "ai.json"
    if not f.exists() or (folder / "areas.json").exists():
        return f.exists()
    (folder / "areas.json").write_text(json.dumps({"done": False, "areas": json.loads(f.read_text("utf-8"))}), "utf-8")
    return True


class Clip:
    def __init__(self, folder):
        self.dir = folder
        self.meta = json.loads((folder / "clip.json").read_text("utf-8"))
        self.areas, self.done = [], False
        f = folder / "ai.json"
        self.ai = json.loads(f.read_text("utf-8")) if f.exists() else []
        f = folder / "areas.json"
        if f.exists():
            d = json.loads(f.read_text("utf-8"))
            self.areas, self.done = d["areas"], d["done"]

    def save(self):
        t = self.dir / "areas.tmp"
        t.write_text(json.dumps({"done": self.done, "areas": self.areas}), "utf-8")
        for k in range(6):  # a virus scanner or the search index may hold the file for a moment
            try:
                t.replace(self.dir / "areas.json")
                return
            except PermissionError:
                if k == 5:
                    raise
                time.sleep(0.02)


def load_clips():
    if not CLIPS.exists():
        return []
    return [Clip(d) for d in sorted(CLIPS.iterdir()) if (d / "clip.json").exists()]


class Importer(QThread):
    step = Signal(str)
    finished_all = Signal(list)

    def __init__(self, files):
        super().__init__()
        self.files = files

    def run(self):
        bad = []
        for f in self.files:
            try:
                r = import_clip(f, self.step.emit)
            except (OSError, ValueError) as e:
                r = f"{Path(f).name}: {e}"
            if isinstance(r, str):
                bad.append(r)
        self.finished_all.emit(bad)


# ---------------------------------------------------------------- the picture


class Canvas(QWidget):
    """The picture with its areas. An area: {"pts": [[x, y]..], "cut": bool, "moment": None or k}, maybe with
    "hide": [k..], the pictures of a whole-clip area in which it is not there;
    a circle also has "round": [left, top, right, bottom], its "pts" follow from that."""

    changed = Signal()
    state = Signal()

    def __init__(self):
        super().__init__()
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(500, 350)
        self.pix, self.areas, self.suggested = QPixmap(), [], []
        self.moment, self.tool, self.cut = 0, PEN, False
        self.alpha, self.show_suggested = 90, True
        self.zoom, self.off, self.fitted = 1.0, QPointF(0, 0), True
        self.draft, self.sel, self.grab_at, self.pan_from = [], None, None, None
        self.mouse, self.space, self.history = QPointF(0, 0), False, []
        self.locked = False  # while the video is shown: look only
        self.clipboard, self.together = None, None
        self.group, self.frame_from = [], None  # several areas at once: drag a frame around them with Edit

    # --- content
    def show_picture(self, pix, keep_view):
        self.pix = pix
        if not keep_view:
            self.fit()
        self.update()

    def set_areas(self, areas, suggested):
        self.areas, self.suggested = areas, suggested
        self.draft, self.sel, self.history = [], None, []
        self.state.emit()

    def __setattr__(self, name, value):
        if name in ("sel", "moment", "tool") and getattr(self, "group", None):
            super().__setattr__("group", [])
        super().__setattr__(name, value)

    def chosen(self):
        """The areas that O, H and Del work on."""
        n = len(self.areas)
        return [i for i in (self.group or ([] if self.sel is None else [self.sel])) if i < n]

    def remember(self):
        self.history.append(json.dumps(self.areas))
        del self.history[:-200]

    def undo(self):
        if self.draft and self.tool == PEN:
            self.draft.pop()
        elif self.history:
            self.areas[:] = json.loads(self.history.pop())
            self.sel = None
            self.changed.emit()
        self.state.emit()
        self.update()

    def add(self, pts, round_box=None):
        w, h = self.pix.width(), self.pix.height()
        pts = [[round(min(max(x, 0), w), 1), round(min(max(y, 0), h), 1)] for x, y in pts]
        self.remember()
        self.areas.append({"pts": pts, "cut": self.cut, "moment": None})
        if round_box:
            self.areas[-1]["round"] = [round(v, 1) for v in round_box]
        self.sel = len(self.areas) - 1
        self.changed.emit()
        self.state.emit()
        self.update()

    def use_suggested(self):
        if self.suggested:
            self.remember()
            self.areas += [{"pts": [list(p) for p in a], "cut": False, "moment": None} for a in self.suggested]
            self.sel = None
            self.changed.emit()
            self.state.emit()
            self.update()

    def done_with(self, keep_sel=True):
        if not keep_sel:
            self.sel = None
        self.changed.emit()
        self.state.emit()
        self.update()

    def toggle_only(self):
        """The chosen areas count for the whole clip, or only for the moment on screen."""
        c = self.chosen()
        if c:
            self.remember()
            whole = self.areas[c[0]]["moment"] is None
            for i in c:
                self.areas[i]["moment"] = self.moment if whole else None
                self.areas[i].pop("hide", None)
            self.done_with()

    def toggle_hide(self):
        """Whole-clip areas that are not there in the picture on screen (or are there after all)."""
        c = self.chosen()
        if not c:
            return
        self.remember()
        back = self.moment in self.areas[c[0]].get("hide", [])
        gone = []
        for i in c:
            a = self.areas[i]
            if a["moment"] is not None:
                gone.append(i)
                continue
            h = set(a.pop("hide", [])) - {self.moment} | (set() if back else {self.moment})
            if h:
                a["hide"] = sorted(h)
        for i in sorted(gone, reverse=True):
            del self.areas[i]
        self.done_with(not gone)

    def copy(self):
        c = self.chosen()
        if c:
            self.clipboard = (self.pix.width(), json.dumps([self.areas[i] for i in c]))
            self.state.emit()

    def paste(self):
        """The copied areas, for the picture on screen only and at the same place; they can be dragged together."""
        if not self.clipboard or self.pix.isNull():
            return
        z = self.pix.width() / self.clipboard[0]
        new = []
        for a in json.loads(self.clipboard[1]):
            a["pts"] = [[round(x * z, 1), round(y * z, 1)] for x, y in a["pts"]]
            if a.get("round"):
                a["round"] = [round(v * z, 1) for v in a["round"]]
            a["moment"] = self.moment
            a.pop("hide", None)
            if a not in self.areas:
                new.append(a)
        if new:
            self.remember()
            self.areas += new
            self.tool, self.sel = EDIT, None
            self.group = list(range(len(self.areas) - len(new), len(self.areas)))
            self.setCursor(Qt.ArrowCursor)
            self.done_with()

    def choose_all(self):
        self.tool, self.sel = EDIT, None
        self.group = [i for i, _ in self.visible_areas()]
        self.state.emit()
        self.update()

    def delete_all(self):
        """Every area of the clip, in all pictures."""
        if self.areas:
            self.remember()
            self.areas.clear()
            self.group = []
            self.done_with(False)

    def use_ai(self, areas):
        self.remember()
        self.areas[:] = json.loads(json.dumps(areas))
        self.sel = None
        self.changed.emit()
        self.state.emit()
        self.update()

    def delete_selected(self):
        c = self.chosen()
        if c:
            self.remember()
            for i in sorted(c, reverse=True):
                del self.areas[i]
            self.group = []
            self.done_with(False)

    def close_draft(self):
        if len(self.draft) >= 3:
            self.add(self.draft)
        self.draft = []
        self.state.emit()
        self.update()

    def cancel_draft(self):
        self.draft = []
        self.state.emit()
        self.update()

    def visible_areas(self):
        return [(i, a) for i, a in enumerate(self.areas) if a["moment"] in (None, self.moment)
                and self.moment not in a.get("hide", [])]

    def hidden_areas(self):
        return [(i, a) for i, a in enumerate(self.areas) if a["moment"] is None and self.moment in a.get("hide", [])]

    # --- view
    def fit(self):
        if self.pix.isNull():
            return
        self.zoom = min(self.width() / self.pix.width(), self.height() / self.pix.height()) * 0.98
        self.off = QPointF((self.width() - self.pix.width() * self.zoom) / 2,
                           (self.height() - self.pix.height() * self.zoom) / 2)
        self.fitted = True
        self.update()

    def to_pic(self, p):
        return QPointF((p.x() - self.off.x()) / self.zoom, (p.y() - self.off.y()) / self.zoom)

    def to_view(self, p):
        return QPointF(p[0] * self.zoom + self.off.x(), p[1] * self.zoom + self.off.y())

    def resizeEvent(self, _):
        if self.fitted:
            self.fit()

    def wheelEvent(self, e):
        d = e.angleDelta().y()
        if not d or self.pix.isNull():
            return
        at = self.to_pic(e.position())
        self.zoom = min(max(self.zoom * 1.0015 ** d, 0.05), 40)
        self.off = e.position() - QPointF(at.x() * self.zoom, at.y() * self.zoom)
        self.fitted = False
        self.update()

    # --- mouse
    def near(self, a, b, px=9):
        return (a - b).manhattanLength() <= px

    def hit(self, pos):
        """(area, point index or None) under the mouse; the selected area's points first."""
        order = sorted(self.visible_areas() + self.hidden_areas(), key=lambda t: (t[0] != self.sel, -t[0]))
        for i, a in order:
            for k, p in enumerate(handles(a)):
                if self.near(self.to_view(p), pos):
                    return i, k
        at = self.to_pic(pos)
        for i, a in order:
            if QPolygonF([QPointF(*p) for p in a["pts"]]).containsPoint(at, Qt.OddEvenFill):
                return i, None
        return None, None

    def drag_box(self, mods):
        """The box being dragged, in picture pixels; Shift makes it square (an exact circle)."""
        (x0, y0), b = self.draft[0], self.to_pic(self.mouse)
        dx, dy = b.x() - x0, b.y() - y0
        if mods & Qt.ShiftModifier:
            m = max(abs(dx), abs(dy))
            dx, dy = math.copysign(m, dx), math.copysign(m, dy)
        return min(x0, x0 + dx), min(y0, y0 + dy), max(x0, x0 + dx), max(y0, y0 + dy)

    def mousePressEvent(self, e):
        self.setFocus()
        pos = e.position()
        if e.button() in (Qt.MiddleButton, Qt.RightButton) or (e.button() == Qt.LeftButton and self.space):
            self.pan_from = pos - self.off
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() != Qt.LeftButton or self.pix.isNull() or self.locked:
            return
        at = self.to_pic(pos)
        if self.tool == PEN:
            if len(self.draft) >= 3 and self.near(self.to_view(self.draft[0]), pos, 12):
                self.close_draft()
                return
            self.draft.append([at.x(), at.y()])
        elif self.tool in (RECT, ROUND):
            self.draft = [[at.x(), at.y()]]
        else:
            i, k = self.hit(pos)
            if i is not None and i in self.group:
                self.remember()
                self.together = (at, {j: json.dumps(self.areas[j]) for j in self.group})
                return
            self.sel = i
            if self.sel is not None:
                self.remember()
                self.grab_at = (k, at, json.dumps(self.areas[self.sel]))
            else:
                self.frame_from = pos
        self.state.emit()
        self.update()

    @staticmethod
    def shifted(before, k, d):
        """An area (as text) moved by d, or only its point k."""
        a = json.loads(before)
        if a.get("round"):
            b = a["round"]
            for i in (0, 1, 2, 3) if k is None else (k,):
                b[i] = round(b[i] + (d.y() if i % 2 else d.x()), 1)
            a["pts"] = oval(*b)
        else:
            for i, p in enumerate(a["pts"]):
                if k is None or i == k:
                    p[0], p[1] = round(p[0] + d.x(), 1), round(p[1] + d.y(), 1)
        return a

    def mouseMoveEvent(self, e):
        self.mouse = e.position()
        if self.pan_from is not None:
            self.off = self.mouse - self.pan_from
            self.fitted = False
        elif self.together:
            d = self.to_pic(self.mouse) - self.together[0]
            for j, before in self.together[1].items():
                self.areas[j] = self.shifted(before, None, d)
        elif self.grab_at and self.sel is not None:
            k, start, before = self.grab_at
            self.areas[self.sel] = self.shifted(before, k, self.to_pic(self.mouse) - start)
        self.update()

    def mouseReleaseEvent(self, e):
        if self.pan_from is not None:
            self.pan_from = None
            self.unsetCursor()
        elif self.tool in (RECT, ROUND) and self.draft:
            self.mouse = e.position()
            x0, y0, x1, y1 = self.drag_box(e.modifiers())
            self.draft = []
            if (x1 - x0) * self.zoom > 3 and (y1 - y0) * self.zoom > 3:
                if self.tool == ROUND:
                    self.add(oval(x0, y0, x1, y1), (x0, y0, x1, y1))
                else:
                    self.add([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
        elif self.together:
            moved = any(json.dumps(self.areas[j]) != b for j, b in self.together[1].items())
            self.together = None
            if moved:
                self.changed.emit()
            else:
                self.history.pop()
        elif self.frame_from is not None:
            q = QRectF(self.frame_from, e.position()).normalized()
            self.frame_from = None
            self.group = [i for i, a in self.visible_areas() if all(q.contains(self.to_view(p)) for p in a["pts"])]
        elif self.grab_at:
            moved = self.sel is not None and json.dumps(self.areas[self.sel]) != self.grab_at[2]
            self.grab_at = None
            if moved:
                self.changed.emit()
            elif self.history:
                self.history.pop()
        self.state.emit()
        self.update()

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.LeftButton and self.tool == PEN and len(self.draft) >= 3 and not self.locked:
            self.close_draft()
        else:
            self.mousePressEvent(e)

    # --- drawing
    def paintEvent(self, _):
        q = QPainter(self)
        q.fillRect(self.rect(), QColor("#0f1014"))
        if self.pix.isNull():
            return
        q.setRenderHint(QPainter.SmoothPixmapTransform, self.zoom < 3)
        q.drawPixmap(QRectF(self.off.x(), self.off.y(), self.pix.width() * self.zoom,
                            self.pix.height() * self.zoom), self.pix, QRectF(self.pix.rect()))
        q.setRenderHint(QPainter.Antialiasing)

        def path(pts):
            p = QPainterPath()
            p.addPolygon(QPolygonF([self.to_view(x) for x in pts]))
            p.closeSubpath()
            return p

        if self.show_suggested:
            q.setPen(QPen(QColor(255, 190, 60), 1.5, Qt.DashLine))
            q.setBrush(QColor(255, 190, 60, self.alpha // 3))
            for a in self.suggested:
                q.drawPath(path(a))
        # the filled result, minus the cut-out areas: green = whole clip, pink = only this moment
        q.setPen(Qt.NoPen)
        for only, c in ((False, QColor(60, 220, 130, self.alpha)), (True, QColor(255, 90, 220, self.alpha))):
            full = QPainterPath()
            full.setFillRule(Qt.WindingFill)
            for _, a in self.visible_areas():
                if a["cut"]:
                    full = full.subtracted(path(a["pts"]))
                elif (a["moment"] is not None) == only:
                    full = full.united(path(a["pts"]))
            q.setBrush(c)
            q.drawPath(full)
        q.setBrush(Qt.NoBrush)
        for i, a in self.hidden_areas():
            q.setPen(QPen(QColor(255, 255, 255) if i == self.sel else QColor(150, 155, 170), 1.2, Qt.DotLine))
            q.drawPath(path(a["pts"]))
        for i, a in self.visible_areas():
            c = QColor(255, 90, 90) if a["cut"] else QColor(60, 220, 130)
            if a["moment"] is not None and not a["cut"]:
                c = QColor(255, 90, 220)
            on = i == self.sel or i in self.group
            q.setPen(QPen(QColor(255, 255, 255) if on else c, 2 if on else 1.5))
            q.drawPath(path(a["pts"]))
            if i == self.sel and self.tool == EDIT:
                q.setBrush(QColor(255, 255, 255))
                for p in handles(a):
                    q.drawEllipse(self.to_view(p), 4, 4)
                q.setBrush(Qt.NoBrush)
        if self.frame_from is not None:
            q.setPen(QPen(QColor(255, 255, 255), 1.2, Qt.DashLine))
            q.drawRect(QRectF(self.frame_from, self.mouse).normalized())
        if self.draft:
            q.setPen(QPen(QColor(255, 90, 90) if self.cut else QColor(120, 200, 255), 2))
            if self.tool in (RECT, ROUND):
                x0, y0, x1, y1 = self.drag_box(QApplication.keyboardModifiers())
                box = QRectF(self.to_view((x0, y0)), self.to_view((x1, y1)))
                q.drawEllipse(box) if self.tool == ROUND else q.drawRect(box)
            else:
                v = [self.to_view(p) for p in self.draft]
                q.drawPolyline(QPolygonF(v + [self.mouse]))
                close = len(v) >= 3 and self.near(v[0], self.mouse, 12)
                q.setBrush(QColor(255, 255, 255))
                for k, p in enumerate(v):
                    r = 8 if k == 0 and close else 4
                    q.drawEllipse(p, r, r)


# ---------------------------------------------------------------- the video


class Timeline(QWidget):
    """The clip from left to right; the numbers are the pictures. Drag to scrub, click a number to open it."""

    seek = Signal(int)
    picture = Signal(int)

    def __init__(self):
        super().__init__()
        self.setFixedHeight(58)
        self.setCursor(Qt.PointingHandCursor)
        self.length, self.pos_ms, self.times, self.now = 1, 0, [], 0

    def x_of(self, ms):
        return 24 + (self.width() - 48) * min(max(ms / max(1, self.length), 0), 1)

    def number_at(self, p):
        """The picture whose number is under the mouse; the closest one where they are close together."""
        near = [(abs(p.x() - self.x_of(t * 1000)), k) for k, t in enumerate(self.times)]
        return min(near)[1] if p.y() < 26 and near and min(near)[0] <= 12 else None

    def ms_at(self, x):
        return round(min(max((x - 24) / max(1, self.width() - 48), 0), 1) * self.length)

    def mousePressEvent(self, e):
        k = self.number_at(e.position())
        if k is not None:
            self.picture.emit(k)
        else:
            self.seek.emit(self.ms_at(e.position().x()))

    def mouseMoveEvent(self, e):
        if e.buttons() & Qt.LeftButton:
            self.seek.emit(self.ms_at(e.position().x()))

    def paintEvent(self, _):
        q = QPainter(self)
        q.setRenderHint(QPainter.Antialiasing)
        q.fillRect(self.rect(), QColor("#1d1f27"))
        q.setPen(Qt.NoPen)
        x, w = self.x_of(self.pos_ms), self.width() - 48
        q.setBrush(QColor("#3a3d4b"))
        q.drawRoundedRect(QRectF(24, 38, w, 6), 3, 3)
        q.setBrush(QColor("#6c5cff"))
        q.drawRoundedRect(QRectF(24, 38, x - 24, 6), 3, 3)
        for k, t in enumerate(self.times):
            c = self.x_of(t * 1000)
            q.setPen(Qt.NoPen)
            q.setBrush(QColor("#6c5cff" if k == self.now else "#3a3d4b"))
            q.drawEllipse(QPointF(c, 15), 10, 10)
            q.drawRect(QRectF(c - 0.5, 26, 1, 12))
            q.setPen(QColor("white"))
            q.drawText(QRectF(c - 12, 4, 24, 22), Qt.AlignCenter, str(k + 1))
        q.setPen(Qt.NoPen)
        q.setBrush(QColor("white"))
        q.drawEllipse(QPointF(x, 41), 8, 8)


class Video(QWidget):
    """Plays a clip into the canvas (no sound); below it the timeline."""

    frame = Signal(object)
    picture = Signal(int)

    def __init__(self):
        super().__init__()
        self.line = Timeline()
        self.b_play = QPushButton("Play", objectName="play")
        self.b_play.setFixedWidth(84)
        self.b_play.setFocusPolicy(Qt.NoFocus)
        self.b_play.setToolTip("Space")
        self.b_play.clicked.connect(self.toggle)
        self.l_time = QLabel()
        self.l_time.setFixedWidth(110)
        self.l_time.setAlignment(Qt.AlignCenter)
        h = QHBoxLayout(self)
        h.setContentsMargins(10, 4, 4, 4)
        h.addWidget(self.b_play)
        h.addWidget(self.l_time)
        h.addWidget(self.line, 1)
        self.sink, self.player = QVideoSink(), QMediaPlayer()
        self.player.setVideoSink(self.sink)
        self.sink.videoFrameChanged.connect(self.got)
        self.player.positionChanged.connect(self.moved)
        self.player.durationChanged.connect(self.known)
        self.player.playbackStateChanged.connect(lambda _: self.show_state())
        self.player.mediaStatusChanged.connect(self.status)
        self.want, self.ready, self.asked = None, False, 0.0
        self.timer = QTimer(self)  # scrubbing: the next jump waits for the picture of the last one
        self.timer.setInterval(15)
        self.timer.timeout.connect(self.jump)
        self.line.seek.connect(self.go)
        self.line.picture.connect(self.picture)
        self.line.seek.connect(lambda _: self.player.pause())

    def open(self, file, times, k):
        self.line.times, self.line.now = times, k
        self.want, self.ready, self.asked = round(times[k] * 1000), False, 0.0
        self.player.setSource(QUrl.fromLocalFile(file))
        self.player.pause()
        self.timer.start()
        self.show_state()

    def close_file(self):
        self.timer.stop()
        self.player.stop()
        self.player.setSource(QUrl())

    def status(self, s):
        if s in (QMediaPlayer.LoadedMedia, QMediaPlayer.BufferedMedia):
            self.ready = True

    def got(self, f):
        if f.isValid() and self.timer.isActive():
            self.asked = 0.0
            self.frame.emit(f.toImage())

    def known(self, ms):
        self.line.length = max(1, ms)
        self.line.update()

    def moved(self, ms):
        if self.want is None:
            self.line.pos_ms = ms
        self.show_state()

    def go(self, ms):
        self.want = self.line.pos_ms = min(max(ms, 0), max(0, self.line.length - 30) if self.line.length > 1 else ms)
        self.show_state()

    def step(self, d):
        self.player.pause()
        self.go(self.line.pos_ms + d)

    def jump(self):
        if self.want is not None and self.ready and time.monotonic() - self.asked > 0.8:
            ms, self.want, self.asked = self.want, None, time.monotonic()
            self.line.pos_ms = ms
            self.player.setPosition(ms)

    def toggle(self):
        if self.player.playbackState() == QMediaPlayer.PlayingState:
            self.player.pause()
            return
        if self.line.pos_ms > self.line.length - 120:
            self.player.setPosition(0)
        self.player.play()

    def show_state(self):
        self.b_play.setText("Pause" if self.player.playbackState() == QMediaPlayer.PlayingState else "Play")
        t = lambda ms: f"{int(ms // 60000)}:{ms % 60000 / 1000:04.1f}"
        self.l_time.setText(f"{t(self.line.pos_ms)} / {t(self.line.length)}")
        self.line.update()


# ---------------------------------------------------------------- the window

STYLE = """
QWidget { background: #17181e; color: #e6e7ee; font: 10.5pt 'Segoe UI'; }
QFrame#side, QFrame#side QLabel, QFrame#side QCheckBox, QFrame#side QSlider { background: #1d1f27; }
QFrame#side QPushButton { background: #2a2d38; border: 1px solid #3a3d4b; border-radius: 6px; padding: 7px 10px; }
QFrame#side QPushButton:hover { border-color: #8a7dff; }
QFrame#side QPushButton:checked { background: #6c5cff; border-color: #6c5cff; color: white; }
QFrame#side QPushButton:disabled { color: #6a6d7c; }
QFrame#side QPushButton#go { background: #6c5cff; border: none; color: white; font-weight: 600; padding: 12px; }
QFrame#side QPushButton#go:hover { background: #7d6fff; }
QPushButton#play { background: #2a2d38; border: 1px solid #3a3d4b; border-radius: 6px; padding: 8px 4px; }
QPushButton#play:hover { border-color: #8a7dff; }
QLabel#small { color: #9da0b0; font-size: 9.5pt; }
QLabel#title { font-size: 13pt; font-weight: 600; }
"""

HELP = """<b>Mark what should stay sharp:</b> health, map, text, icons, crosshair, webcam. <b>Not:</b> weapon, hands,
character, names above players.<br><br>
<span style="color:#3cdc82"><b>Green</b></span> = whole clip. <span style="color:#ff5adc"><b>Pink</b></span> = only
this moment.<br>Click an area with Edit, then: <b>O</b> only here, <b>H</b> not here, <b>Del</b> wrong.
Drag a frame around several to choose and move them together<br><br>
<b>Wheel</b> zoom &nbsp; <b>Middle or right drag</b> move<br>
<b>Pen:</b> click the first corner again to close<br>
<b>Circle:</b> <b>Shift</b> = exact circle<br>
<b>Ctrl+Z</b> undo &nbsp; <b>Ctrl+A</b> all &nbsp; <b>F</b> whole picture<br>
<b>Video:</b> <b>Space</b> play, <b>A</b> / <b>D</b> jump, click a number to open that picture"""


class Window(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UI Marker")
        self.resize(1500, 900)
        self.setStyleSheet(STYLE)
        self.clips, self.at, self.importer, self.watching = [], 0, None, False
        self.waiting = set()  # clips whose file was blocked
        self.canvas = Canvas()
        self.canvas.changed.connect(self.save)
        self.canvas.state.connect(self.refresh)

        side = QFrame(objectName="side")
        side.setFixedWidth(330)
        v = QVBoxLayout(side)
        v.setContentsMargins(16, 16, 16, 16)
        v.setSpacing(9)
        self.title, self.info = QLabel(objectName="title"), QLabel(objectName="small")
        self.title.setWordWrap(True)
        self.info.setWordWrap(True)
        v.addWidget(self.title)
        v.addWidget(self.info)

        def button(text, tip, slot, checkable=False, name=""):
            b = QPushButton(text, objectName=name)
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setFocusPolicy(Qt.NoFocus)
            b.clicked.connect(slot)
            return b

        def row(*w):
            h = QHBoxLayout()
            h.setSpacing(6)
            for x in w:
                h.addWidget(x)
            v.addLayout(h)

        self.tools = {
            PEN: button("Pen (P)", "Straight lines from corner to corner", lambda: self.set_tool(PEN), True),
            RECT: button("Box (R)", "Drag a rectangle", lambda: self.set_tool(RECT), True),
            ROUND: button("Circle (Q)", "Drag over something round; hold Shift for an exact circle",
                          lambda: self.set_tool(ROUND), True),
            EDIT: button("Edit (E)", "Drag points or whole areas", lambda: self.set_tool(EDIT), True),
        }
        row(self.tools[PEN], self.tools[RECT])
        row(self.tools[ROUND], self.tools[EDIT])
        self.b_cut = button("Cut (C)", "What you draw now is taken away from the areas (a hole)",
                            self.toggle_cut, True)
        self.b_only = button("Only here (O)", "For the selected area: it is only there now, like a menu",
                             self.canvas.toggle_only, True)
        self.b_hide = button("Not here (H)", "The selected area is not there now, but in the rest of the clip",
                             self.canvas.toggle_hide, True)
        row(self.b_only, self.b_hide)
        self.b_undo = button("Undo", "Ctrl+Z", self.canvas.undo)
        self.b_del = button("Delete", "Del", self.canvas.delete_selected)
        row(self.b_cut, self.b_undo, self.b_del)
        self.b_copy = button("Copy (Ctrl+C)", "The selected areas", self.canvas.copy)
        self.b_paste = button("Paste (Ctrl+V)", "Into the picture on screen, at the same place; also into another clip",
                              self.canvas.paste)
        row(self.b_copy, self.b_paste)

        v.addSpacing(6)
        self.c_sug = QCheckBox("Show what the program found (S)")
        self.c_sug.setChecked(True)
        self.c_sug.setFocusPolicy(Qt.NoFocus)
        self.c_sug.toggled.connect(self.toggle_suggested)
        v.addWidget(self.c_sug)
        self.b_use = button("Use those as my areas (U)", "Copies the orange areas; fix them with Edit",
                            self.canvas.use_suggested)
        v.addWidget(self.b_use)
        self.b_ai = button("AI's areas again", "Replaces all areas of this clip (Ctrl+Z brings yours back)",
                           lambda: self.canvas.use_ai(self.clip.ai))
        self.b_all = button("Delete ALL", "Every area in all pictures of this clip (Ctrl+Z brings them back)",
                            self.canvas.delete_all)
        row(self.b_ai, self.b_all)

        v.addSpacing(6)
        v.addWidget(QLabel("See-through", objectName="small"))
        self.s_alpha = QSlider(Qt.Horizontal)
        self.s_alpha.setRange(0, 230)
        self.s_alpha.setValue(self.canvas.alpha)
        self.s_alpha.setInvertedAppearance(True)
        self.s_alpha.setFocusPolicy(Qt.NoFocus)
        self.s_alpha.valueChanged.connect(self.set_alpha)
        v.addWidget(self.s_alpha)
        self.l_moment = QLabel(objectName="small")
        v.addWidget(self.l_moment)
        self.s_moment = QSlider(Qt.Horizontal)
        self.s_moment.setPageStep(1)
        self.s_moment.setFocusPolicy(Qt.NoFocus)
        self.s_moment.setTickPosition(QSlider.TicksBelow)
        self.s_moment.valueChanged.connect(self.show_moment)
        v.addWidget(self.s_moment)
        self.b_video = button("Watch the video (V)", "Scrub through the clip to see what appears and disappears",
                              self.toggle_video, True)
        v.addWidget(self.b_video)

        v.addStretch(1)
        h = QLabel(HELP, objectName="small")
        h.setWordWrap(True)
        v.addWidget(h)
        v.addStretch(1)
        self.b_add = button("Add videos...", "More clips to mark; the videos are only read", self.add_videos)
        v.addWidget(self.b_add)
        self.b_back = button("Back", "The clip before", lambda: self.go(-1))
        self.b_skip = button("Skip", "Leave this clip for later", lambda: self.go(1))
        row(self.b_back, self.b_skip)
        self.b_go = button("Confirm, next clip (Enter)", "Marks this clip as finished", self.confirm, name="go")
        v.addWidget(self.b_go)

        m = QHBoxLayout(self)
        m.setContentsMargins(0, 0, 0, 0)
        m.setSpacing(0)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.video = Video()
        self.video.frame.connect(self.show_frame)
        self.video.picture.connect(self.open_picture)
        self.video.hide()
        left = QVBoxLayout()
        left.setSpacing(0)
        left.addWidget(self.canvas, 1)
        left.addWidget(self.video)
        m.addLayout(left, 1)
        m.addWidget(side)
        self.set_tool(PEN)
        self.reload()

    @property
    def clip(self):
        return self.clips[self.at] if self.clips else None

    def reload(self, keep=None):
        self.clips = load_clips()
        names = [c.dir.name for c in self.clips]
        if keep in names:
            self.at = names.index(keep)
        else:
            self.at = next((i for i, c in enumerate(self.clips) if not c.done), 0)
        self.open_clip()

    def toggle_video(self):
        if self.watching:
            self.open_picture(self.canvas.moment)
        elif self.clip and Path(self.clip.meta["video"]).exists():
            self.canvas.cancel_draft()
            self.watching = self.canvas.locked = True
            self.video.show()
            self.video.open(self.clip.meta["video"], self.clip.meta["times"], self.canvas.moment)
        elif self.clip:
            QMessageBox.information(self, "UI Marker", f"The video is not there anymore:\n{self.clip.meta['video']}")
        self.refresh()

    def stop_video(self):
        if self.watching:
            self.watching = self.canvas.locked = False
            self.video.close_file()
            self.video.hide()

    def show_frame(self, image):
        if self.watching and not image.isNull():
            self.canvas.show_picture(QPixmap.fromImage(image), True)

    def open_picture(self, k):
        """Back from the video to picture k."""
        self.stop_video()
        self.s_moment.blockSignals(True)
        self.s_moment.setValue(k)
        self.s_moment.blockSignals(False)
        self.show_moment(k)

    def open_clip(self):
        self.stop_video()
        c = self.clip
        if c:
            self.canvas.set_areas(c.areas, c.meta["suggested"])
            self.s_moment.blockSignals(True)
            self.s_moment.setRange(0, len(c.meta["times"]) - 1)
            self.s_moment.setValue(0)
            self.s_moment.blockSignals(False)
            self.show_moment(0, keep_view=False)
        self.refresh()

    def show_moment(self, k, keep_view=True):
        c = self.clip
        if c:
            self.canvas.moment = k
            if self.canvas.sel not in [i for i, _ in self.canvas.visible_areas() + self.canvas.hidden_areas()]:
                self.canvas.sel = None
            self.canvas.show_picture(QPixmap(str(c.dir / f"{k}.jpg")), keep_view)
        self.refresh()

    def refresh(self):
        c, busy = self.clip, self.importer is not None
        done = sum(x.done for x in self.clips)
        if c:
            self.title.setText(f"{c.dir.name}{'  ✓' if c.done else ''}")
            if not busy:
                n = len(self.canvas.areas)
                self.info.setText(f"Clip {self.at + 1} of {len(self.clips)}, {done} finished, "
                                  f"{n} area{'' if n == 1 else 's'} here")
            self.l_moment.setText(f"Look at other moments of the clip (A / D): {self.canvas.moment + 1} of "
                                  f"{len(c.meta['times'])}")
        else:
            self.title.setText("No clips yet")
            if not busy:
                self.info.setText("Add videos to start.")
            self.l_moment.setText("")
        for t, b in self.tools.items():
            b.setChecked(self.canvas.tool == t)
        self.b_cut.setChecked(self.canvas.cut)
        cv = self.canvas
        sel = cv.areas[cv.chosen()[0]] if cv.chosen() else None
        self.b_only.setEnabled(sel is not None)
        self.b_only.setChecked(sel is not None and sel["moment"] is not None)
        self.b_hide.setEnabled(sel is not None)
        self.b_hide.setChecked(sel is not None and cv.moment in sel.get("hide", []))
        ai = bool(c and c.ai)
        self.b_ai.setVisible(ai)
        self.b_all.setEnabled(bool(cv.areas))
        self.b_copy.setEnabled(bool(cv.chosen()))
        self.b_paste.setEnabled(cv.clipboard is not None)
        self.b_use.setVisible(not ai)
        self.c_sug.setVisible(not ai)
        self.b_undo.setEnabled(bool(self.canvas.history or self.canvas.draft))
        self.b_del.setEnabled(bool(self.canvas.chosen()))
        self.b_use.setEnabled(bool(self.canvas.suggested))
        self.b_add.setEnabled(not busy)
        for b in (self.b_go, self.b_back, self.b_skip, self.b_video):
            b.setEnabled(bool(c))
        self.b_video.setChecked(self.watching)
        self.b_video.setText("Back to the picture (V)" if self.watching else "Watch the video (V)")
        if self.watching:
            for b in (*self.tools.values(), self.b_cut, self.b_only, self.b_hide, self.b_ai, self.b_all, self.b_copy, self.b_paste, self.b_undo, self.b_del, self.b_use, self.s_moment):
                b.setEnabled(False)
        else:
            for b in (*self.tools.values(), self.b_cut, self.b_ai, self.s_moment):
                b.setEnabled(True)

    def save(self, clip=None, tries=0):
        """Saves; if the file is blocked, quietly again a little later. Only a lasting problem is reported."""
        clip = clip or self.clip
        if not clip:
            return
        try:
            clip.save()
            self.waiting.discard(clip)
        except OSError as e:
            if tries == 0 and clip in self.waiting:
                return  # another try is already on its way
            self.waiting.add(clip)
            if tries < 20:
                QTimer.singleShot(250, lambda: clip in self.waiting and self.save(clip, tries + 1))
            else:
                self.waiting.discard(clip)
                QMessageBox.warning(self, "UI Marker", f"Could not save {clip.dir.name}. Your areas are still here; "
                                    f"change something to try again.\n\n{e}")

    def set_tool(self, t):
        self.canvas.tool = t
        self.canvas.cancel_draft()
        self.canvas.setCursor(Qt.ArrowCursor if t == EDIT else Qt.CrossCursor)

    def toggle_cut(self):
        self.canvas.cut = not self.canvas.cut
        self.refresh()

    def toggle_suggested(self, on):
        self.canvas.show_suggested = on
        self.canvas.update()

    def set_alpha(self, a):
        self.canvas.alpha = a
        self.canvas.update()

    def go(self, d):
        if self.clips:
            self.at = (self.at + d) % len(self.clips)
            self.open_clip()

    def confirm(self):
        c = self.clip
        if not c:
            return
        if not c.areas:
            q = QMessageBox.question(self, "UI Marker", "Nothing is marked. Does this clip really have no UI?")
            if q != QMessageBox.Yes:
                return
        c.done = True
        self.save()
        left = [i for i, x in enumerate(self.clips) if not x.done]
        if not left:
            self.refresh()
            QMessageBox.information(self, "UI Marker", "All clips are finished. Thank you! You can add more "
                                    "videos or close the window.")
            return
        self.at = next((i for i in left if i > self.at), left[0])
        self.open_clip()

    def add_videos(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Add videos", "", "Videos (*.mp4 *.mkv *.mov *.webm *.avi)")
        if files:
            self.importer = Importer(files)
            self.importer.step.connect(self.info.setText)
            self.importer.finished_all.connect(self.added)
            self.importer.start()
            self.refresh()

    def added(self, bad):
        self.importer.wait()
        self.importer = None
        self.canvas.draft = []
        self.reload(self.clip.dir.name if self.clip else None)
        if bad:
            QMessageBox.warning(self, "UI Marker", "\n".join(bad))

    def keyPressEvent(self, e):
        k, cv = e.key(), self.canvas
        if e.modifiers() & Qt.ControlModifier:
            f = {Qt.Key_Z: cv.undo, Qt.Key_C: cv.copy, Qt.Key_V: cv.paste, Qt.Key_A: cv.choose_all}.get(k)
            if f and not self.watching:
                f()
        elif k == Qt.Key_V:
            self.toggle_video()
        elif self.watching:
            f = {Qt.Key_Space: self.video.toggle, Qt.Key_A: lambda: self.video.step(-200), Qt.Key_D: lambda: self.video.step(200),
                 Qt.Key_Left: lambda: self.video.step(-200), Qt.Key_Right: lambda: self.video.step(200),
                 Qt.Key_F: cv.fit, Qt.Key_S: self.c_sug.toggle, Qt.Key_Escape: self.toggle_video}.get(k)
            if f:
                f()
        elif k == Qt.Key_Space:
            cv.space = True
        elif k in (Qt.Key_Return, Qt.Key_Enter):
            cv.close_draft() if cv.draft else self.confirm()
        elif k == Qt.Key_Escape:
            cv.sel = None
            cv.cancel_draft()
        elif k == Qt.Key_Backspace and cv.draft:
            cv.undo()
        elif k == Qt.Key_Delete:
            cv.delete_selected()
        elif k == Qt.Key_F:
            cv.fit()
        elif k in (Qt.Key_A, Qt.Key_Left):
            self.s_moment.setValue(self.s_moment.value() - 1)
        elif k in (Qt.Key_D, Qt.Key_Right):
            self.s_moment.setValue(self.s_moment.value() + 1)
        elif k == Qt.Key_S:
            self.c_sug.toggle()
        else:
            f = {Qt.Key_P: lambda: self.set_tool(PEN), Qt.Key_R: lambda: self.set_tool(RECT),
                 Qt.Key_Q: lambda: self.set_tool(ROUND), Qt.Key_E: lambda: self.set_tool(EDIT),
                 Qt.Key_C: self.toggle_cut,
                 Qt.Key_O: cv.toggle_only, Qt.Key_H: cv.toggle_hide, Qt.Key_U: cv.use_suggested}.get(k)
            if f:
                f()

    def keyReleaseEvent(self, e):
        if e.key() == Qt.Key_Space and not e.isAutoRepeat():
            self.canvas.space = False

    def closeEvent(self, e):
        self.stop_video()
        for _ in range(40):  # nothing may get lost: wait up to 2 s for a blocked file
            for x in list(self.waiting):
                self.save(x, 1)
            if not self.waiting:
                break
            time.sleep(0.05)
        if self.importer:
            self.importer.wait()
        e.accept()


def start_log():
    """Starts, normal ends and errors go to a small file, so a sudden end leaves a trace."""
    import faulthandler
    import traceback
    f = open(ROOT / "compare" / "ai" / "ui_marker.log", "a", encoding="utf-8", buffering=1)

    def say(text):
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")

    sys.excepthook = lambda *e: say("ERROR " + "".join(traceback.format_exception(*e)))
    faulthandler.enable(f)
    return say


if __name__ == "__main__":
    say = start_log()
    say("started")
    app = QApplication(sys.argv)
    w = Window()
    w.show()
    code = app.exec()
    say("closed normally")
    sys.exit(code)
