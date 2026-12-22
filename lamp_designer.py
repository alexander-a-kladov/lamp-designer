#!/usr/bin/env python3
"""Lamp designer.  pip install numpy pillow PySide6 pyvista pyvistaqt"""
import json, shutil, sys
from pathlib import Path
import numpy as np
from PIL import Image
import pyvista as pv
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtGui, QtWidgets as W


# ---------------- geometry (units: mm) ----------------
def spline(pts, n, smooth=True):
    """Curve through control points, resampled evenly by length."""
    p = np.array(pts, float)
    if smooth and len(p) > 2:
        q = np.vstack([2*p[0]-p[1], p, 2*p[-1]-p[-2]])
        t = np.linspace(0, 1, 40)[:, None]
        p = np.vstack([0.5*(2*b + (c-a)*t + (2*a-5*b+4*c-d)*t**2 + (3*b-a-3*c+d)*t**3)
                       for a, b, c, d in zip(q, q[1:], q[2:], q[3:])])
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    u = np.linspace(0, s[-1], n)
    return np.c_[np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1])]

def normals(c):
    t = np.gradient(c, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
    return np.c_[t[:, 1], -t[:, 0]]

def section(pts, n):
    """pts: [r, z, curved] per corner; 'curved' is for the edge to the next corner.
    Returns counter-clockwise samples and their position 0..1 along the perimeter."""
    p = np.array(pts, float)
    xy, curved, m = p[:, :2], p[:, 2] > 0.5, len(p)
    x, z = xy.T
    if np.sum(x*np.roll(z, -1) - np.roll(x, -1)*z) < 0:
        xy, curved = np.vstack([xy[:1], xy[:0:-1]]), curved[::-1]
    norm = lambda v: max(np.linalg.norm(v), 1e-6)
    u = np.linspace(0, 1, 30, endpoint=False)[:, None]
    dense = []
    for i in range(m):
        a, b, c, d = (xy[(i+j-1) % m] for j in range(4))
        if not curved[i]:
            dense.append(b[None])
            continue
        e = c - b
        t1, t2, t3 = norm(b-a)**0.5, norm(e)**0.5, norm(d-c)**0.5
        m1 = m2 = None
        if curved[i-1]:
            m1 = e + t2*((b-a)/t1 - (c-a)/(t1+t2))
        elif np.dot(b-a, e) > 0.7*norm(b-a)*norm(e):  # blend into straight edge
            m1 = (b-a)/norm(b-a)*norm(e)
        if curved[(i+1) % m]:
            m2 = e + t2*((d-c)/t3 - (d-b)/(t2+t3))
        elif np.dot(d-c, e) > 0.7*norm(d-c)*norm(e):
            m2 = (d-c)/norm(d-c)*norm(e)
        if m1 is None:
            m1 = e if m2 is None else 1.5*e - 0.5*m2
        if m2 is None:
            m2 = 1.5*e - 0.5*m1
        dense.append((2*u**3-3*u**2+1)*b + (u**3-2*u**2+u)*m1
                     + (3*u**2-2*u**3)*c + (u**3-u**2)*m2)
    p = np.vstack(dense)
    d = np.roll(p, -1, 0) - p
    length = np.linalg.norm(d, axis=1)
    counts = np.maximum(2, np.ceil(n*length/length.sum())).astype(int)
    c = np.vstack([a + e*np.linspace(0, 1, k, endpoint=False)[:, None]
                   for a, e, k in zip(p, d, counts)])
    step = np.linalg.norm(np.roll(c, -1, 0) - c, axis=1)
    return c, np.r_[0, np.cumsum(step)[:-1]] / step.sum()

def default_image():
    y, x = np.mgrid[-1:1:256j, -1:1:256j]
    r, a = np.hypot(x, y), np.arctan2(y, x)
    return np.clip((0.55 + 0.4*np.cos(6*a) - r) * 3, 0, 1)

def load_image(path):
    im = Image.open(path).convert("RGBA")
    bg = Image.new("RGBA", im.size, "black")
    return np.asarray(Image.alpha_composite(bg, im).convert("L"), float) / 255

def soften(L):
    """Upscale and blur the relief image (cached), to remove stair steps."""
    key = (id(L["_img"]), L["smooth"])
    if L.get("_key") != key:
        im = Image.fromarray(np.float32(L["_img"]), mode="F")
        k = 768 / max(im.size)
        if k > 1:
            im = im.resize((round(im.width*k), round(im.height*k)), Image.BICUBIC)
        a = np.asarray(im, float)
        r = L["smooth"]*max(a.shape)/600  # Gaussian sigma in pixels
        if r > 0:
            x = np.arange(-int(3*r)-1, int(3*r)+2)
            g = np.exp(-x**2/(2*r*r)); g /= g.sum()
            for axis in (0, 1):
                a = np.apply_along_axis(
                    lambda v: np.convolve(np.pad(v, len(x)//2, mode="edge"), g, "valid"), axis, a)
        L["_key"], L["_soft"] = key, np.clip(a, 0, 1)
    return L["_soft"]

def heights(layers, target, s, theta):
    """Relief height for every (position along profile s, angle theta)."""
    total = np.zeros((len(s), len(theta)))
    S, T = np.meshgrid(s, theta, indexing="ij")
    for L in layers:
        if L["target"] != target or L["end"] <= L["start"]:
            continue
        img = soften(L)
        v = (S - L["start"]/100) / ((L["end"] - L["start"])/100)
        u = T/(2*np.pi)*L["count"] + L["shift"]/100 + L["twist"]/100*v
        u = (u % 1 - 0.5) / (L["fill"]/100) + 0.5
        inside = (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        x = u[inside]*(img.shape[1]-1)
        y = (1-v[inside])*(img.shape[0]-1)
        x0, y0 = x.astype(int), y.astype(int)
        x1 = np.minimum(x0+1, img.shape[1]-1)
        y1 = np.minimum(y0+1, img.shape[0]-1)
        fx, fy = x-x0, y-y0
        g = ((img[y0, x0]*(1-fx) + img[y0, x1]*fx)*(1-fy)
             + (img[y1, x0]*(1-fx) + img[y1, x1]*fx)*fy)
        if L["invert"]:
            g = 1-g
        # fade at tile borders, to avoid vertical cliffs
        e = np.minimum.reduce([u[inside], 1-u[inside], v[inside], 1-v[inside]])
        total[inside] += g * np.clip(e/0.03, 0, 1) * L["height"]
    return total

def closed_mesh(verts):
    """verts[i, j]: i runs along a closed section loop, j around. Watertight."""
    ni, nj = verts.shape[:2]
    idx = np.arange(ni*nj).reshape(ni, nj)
    a, b = idx, np.roll(idx, -1, 1)
    c, d = np.roll(b, -1, 0), np.roll(a, -1, 0)
    tri = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3),
                     np.stack([a, c, d], -1).reshape(-1, 3)])
    pts = verts.reshape(-1, 3)
    p0, p1, p2 = (pts[tri[:, k]] for k in range(3))
    if np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() < 0:  # inside out
        tri = tri[:, ::-1]
    return pv.PolyData(pts, np.c_[np.full(len(tri), 3), tri].ravel())

def revolve(pts, layers, target, nu, nv):
    c, s = section(pts, 2*nv)
    th = np.linspace(0, 2*np.pi, nu, endpoint=False)
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
    n = np.c_[t[:, 1], -t[:, 0]]  # outward
    h = heights(layers, target, s, th)
    v = c[:, None, :] + n[:, None, :]*h[:, :, None]
    r, z = np.maximum(v[..., 0], 0.2), v[..., 1]
    return np.stack([r*np.cos(th), r*np.sin(th), z], -1)


def tube(pts, diameter, wall, layers, nu, nv):
    c, th = spline(pts, nv), np.linspace(0, 2*np.pi, nu, endpoint=False)
    n = normals(c)
    P = np.c_[c[:, 0], 0*c[:, 0], c[:, 1]]
    N = np.c_[n[:, 0], 0*n[:, 0], n[:, 1]]
    ring = N[:, None, :]*np.cos(th)[None, :, None] + np.array([0, 1, 0])*np.sin(th)[None, :, None]
    wall = min(wall, diameter/2 - 0.2)
    h = np.maximum(heights(layers, "tube", np.linspace(0, 1, nv), th), -0.7*wall)
    outer = P[:, None, :] + ring*(diameter/2 + h)[:, :, None]
    inner = P[:, None, :] + ring*(diameter/2 - wall)
    return closed_mesh(np.vstack([outer, inner[::-1]]))


def textured(verts, repeat):
    """Preview mesh with a duplicated seam, so a texture can wrap around."""
    V = np.pad(verts, ((0, 1), (0, 1), (0, 0)), mode="wrap")
    ni, nj = V.shape[:2]
    idx = np.arange(ni*nj).reshape(ni, nj)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    tri = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3),
                     np.stack([a, c, d], -1).reshape(-1, 3)])
    mesh = pv.PolyData(V.reshape(-1, 3), np.c_[np.full(len(tri), 3), tri].ravel())
    z = V[..., 2]
    u = np.tile(np.linspace(0, repeat, nj), (ni, 1))
    mesh.active_texture_coordinates = np.c_[u.ravel(), ((z-z.min())/(np.ptp(z)+1e-9)).ravel()]
    return mesh

def write_obj(path, parts):
    """parts: (name, verts or mesh, color, texture path, repeat). Writes OBJ + MTL."""
    base = Path(path)
    nv = nt = 0
    with open(base, "w") as obj, open(base.with_suffix(".mtl"), "w") as mtl:
        obj.write(f"mtllib {base.with_suffix('.mtl').name}\n")
        for k, (name, geo, color, tex, repeat) in enumerate(parts):
            rgb = QtGui.QColor("white" if tex else color).getRgbF()[:3]
            mtl.write(f"newmtl m{k}\nKd {rgb[0]:.3f} {rgb[1]:.3f} {rgb[2]:.3f}\n")
            if tex:  # copy next to the OBJ so the pair can be moved together
                copy = f"{base.stem}_tex{k}{Path(tex).suffix}"
                shutil.copy(tex, base.parent / copy)
                mtl.write(f"map_Kd {copy}\n")
            obj.write(f"o {name.replace(' ', '_')}_{k}\nusemtl m{k}\n")
            if isinstance(geo, pv.PolyData):
                for p in geo.points:
                    obj.write("v %.4f %.4f %.4f\n" % tuple(p))
                for tri in geo.faces.reshape(-1, 4)[:, 1:] + nv + 1:
                    obj.write("f %d %d %d\n" % tuple(tri))
                nv += geo.n_points
                continue
            ni, nj = geo.shape[:2]
            for p in geo.reshape(-1, 3):
                obj.write("v %.4f %.4f %.4f\n" % tuple(p))
            z0, dz = geo[..., 2].min(), np.ptp(geo[..., 2]) + 1e-9
            for i in range(ni+1):
                for j in range(nj+1):
                    obj.write(f"vt {j/nj*repeat:.4f} {(geo[i % ni, j % nj, 2]-z0)/dz:.4f}\n")
            for i in range(ni):
                for j in range(nj):
                    q = ((i, j), (i, j+1), (i+1, j+1), (i+1, j))
                    obj.write("f " + " ".join(
                        f"{nv+(a % ni)*nj+b % nj+1}/{nt+a*(nj+1)+b+1}" for a, b in q) + "\n")
            nv += ni*nj
            nt += (ni+1)*(nj+1)


# ---------------- user interface ----------------
class Editor(W.QWidget):
    """Left click: add/drag point. Right click: delete."""
    changed = QtCore.Signal()

    def __init__(self, pts, allow_negative):
        super().__init__()
        self.pts, self.neg, self.drag = pts, allow_negative, None
        self.closed, self.bands, self.ghosts = not allow_negative, [], []
        self.move_from, self.move_mode = None, False
        self.setMinimumSize(340, 300)
        self.history, self.before = [], None

    def scale(self):
        return min(self.width()/320, self.height()/270)

    def to_px(self, p):
        k = self.scale()
        return QtCore.QPointF(self.width()/2 + p[0]*k, self.height() - 10*k - p[1]*k)

    def to_mm(self, q):
        k = self.scale()
        x = (q.x() - self.width()/2)/k
        return [x if self.neg else max(x, 0), (self.height() - 10*k - q.y())/k]

    def paintEvent(self, _):
        g = QtGui.QPainter(self)
        g.setRenderHint(QtGui.QPainter.Antialiasing)
        g.fillRect(self.rect(), QtGui.QColor("#20242b"))
        for mm in range(-150, 301, 50):
            g.setPen(QtGui.QColor("#3a404a"))
            g.drawLine(self.to_px((mm, -10)), self.to_px((mm, 300)))
            g.drawLine(self.to_px((-160, mm)), self.to_px((160, mm)))
            g.setPen(QtGui.QColor("#808896"))
            g.drawText(self.to_px((mm, -8)), str(mm))
        g.setPen(QtGui.QPen(QtGui.QColor("#e06060"), 1, QtCore.Qt.DashLine))
        g.drawLine(self.to_px((0, -10)), self.to_px((0, 300)))
        g.setPen(QtGui.QPen(QtGui.QColor("#ffcc66"), 2))
        if self.closed:
            g.setPen(QtGui.QPen(QtGui.QColor("#606a78"), 1))
            for other in self.ghosts:
                g.drawPolygon([self.to_px(p) for p in section(other, 200)[0]])
            g.setPen(QtGui.QPen(QtGui.QColor("#ffcc66"), 2))
            c, s = section(self.pts, 600)
            g.drawPolygon([self.to_px(p) for p in c])
            g.setPen(QtGui.QPen(QtGui.QColor("#50d0ff"), 4))
            for a, b in self.bands:
                g.drawPoints([self.to_px(p) for p in c[(s >= a/100) & (s <= b/100)]])
            g.setPen(QtGui.QPen(QtGui.QColor("#ffcc66"), 2))
            g.drawText(self.to_px(self.pts[0]) + QtCore.QPointF(8, 12), "start")
        else:
            g.drawPolyline([self.to_px(p) for p in spline(self.pts, 200)])
        for p in self.pts:
            g.drawEllipse(self.to_px(p), 5, 5)

    def undo(self):
        if self.drag is None and self.history:
            self.pts[:] = self.history.pop()  # in place: bodies share this list
            self.update(); self.changed.emit()

    def mousePressEvent(self, e):
        if self.before is None:
            self.before = [list(p) for p in self.pts]
        q = e.position()
        if self.closed and e.button() == QtCore.Qt.LeftButton and (
                self.move_mode or e.modifiers() & QtCore.Qt.ControlModifier):
            self.move_from = self.to_mm(q)
            return
        dist = [QtCore.QLineF(q, self.to_px(p)).length() for p in self.pts]
        i = int(np.argmin(dist))
        if e.button() == QtCore.Qt.RightButton:
            if dist[i] < 10 and len(self.pts) > (3 if self.closed else 2):
                del self.pts[i]
                self.update(); self.changed.emit()
            return
        if dist[i] >= 10:
            m = np.array(self.to_mm(q))
            def detour(k):  # insert where it lengthens the path least
                L = lambda a, b: np.linalg.norm(np.subtract(a[:2], b[:2]))
                if k == 0 and not self.closed: return L(m, self.pts[0])
                if k == len(self.pts): return L(m, self.pts[-1])
                a, b = self.pts[k-1], self.pts[k]
                return L(a, m) + L(m, b) - L(a, b)
            i = min(range(len(self.pts)+1), key=detour)
            new = m.tolist()
            if self.closed:
                edge = self.pts[i-1]
                if e.modifiers() & QtCore.Qt.ShiftModifier:  # toggle straight/curved
                    edge[2] = 1 - edge[2]
                    self.update(); self.changed.emit()
                    return
                new.append(edge[2])
            self.pts.insert(i, new)
        self.drag = i
        self.update()

    def mouseMoveEvent(self, e):
        if self.move_from is not None:
            now = self.to_mm(e.position())
            dr = max(now[0]-self.move_from[0], -min(p[0] for p in self.pts))
            for p in self.pts:
                p[0] += dr
                p[1] += now[1]-self.move_from[1]
            self.move_from = now
            self.update(); self.changed.emit()
        elif self.drag is not None:
            self.pts[self.drag][:2] = self.to_mm(e.position())
            self.update(); self.changed.emit()

    def mouseReleaseEvent(self, _):
        self.drag = self.move_from = None
        if self.before is not None and self.before != self.pts:
            self.history = self.history[-99:] + [self.before]  # one step per click or drag
        self.before = None
        self.changed.emit()


def spin(lo, hi, val, step=1.0):
    s = W.QDoubleSpinBox()
    s.setRange(lo, hi); s.setValue(val); s.setSingleStep(step)
    return s


class App(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lamp designer")
        self.layers, self.first = [], True
        self.timer = QtCore.QTimer(singleShot=True, interval=150)
        self.timer.timeout.connect(self.rebuild)

        self.bodies, self.next_id, self.shown = [], 1, set()
        self.body = Editor([[0, 0, 0], [10, 0, 0], [10, 10, 0]], False)
        self.path = Editor([[0, 195], [0, 240], [50, 260], [110, 235]], True)
        self.use_tube = W.QCheckBox("Show tube")
        self.use_tube.setChecked(True)
        self.diam, self.twall = spin(2, 80, 14), spin(0.4, 20, 2, 0.2)

        tabs = W.QTabWidget()
        tabs.addTab(self.body_page(), "Bodies")
        tabs.addTab(self.page(self.use_tube, self.path,
                              [("Diameter, mm", self.diam), ("Wall, mm", self.twall)]), "Tube")
        tabs.addTab(self.decor_page(), "Decoration")

        undo = QtGui.QShortcut(QtGui.QKeySequence.Undo, self)
        undo.activated.connect(lambda: tabs.currentIndex() < 2
                               and (self.body, self.path)[tabs.currentIndex()].undo())

        side = W.QWidget(); v = W.QVBoxLayout(side); v.addWidget(tabs)
        row = W.QHBoxLayout(); v.addLayout(row)
        for name, fn in (("Open", self.open), ("Save", self.save), ("Export", self.export)):
            b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        self.view = QtInteractor(self)
        self.view.enable_anti_aliasing()
        self.detail = W.QComboBox()
        self.detail.addItems(["Preview: draft", "Preview: normal", "Preview: fine (slower)"])
        self.detail.setCurrentIndex(1)
        self.detail.currentIndexChanged.connect(self.timer.start)
        v.addWidget(self.detail)
        self.live = W.QCheckBox("Update 3D while dragging")
        v.addWidget(self.live)
        split = W.QSplitter()
        split.addWidget(side); split.addWidget(self.view.interactor)
        split.setSizes([400, 800])
        self.setCentralWidget(split)

        for e in (self.body, self.path):
            e.changed.connect(self.timer.start)
        for s in (self.diam, self.twall):
            s.valueChanged.connect(self.timer.start)
        for c in (self.use_tube,):
            c.toggled.connect(self.timer.start)
        self.add_body()
        self.add_layer()

    def page(self, check, editor, fields):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        v.addWidget(check); v.addWidget(editor, 1)
        form = W.QFormLayout(); v.addLayout(form)
        for label, s in fields:
            form.addRow(label, s)
        return w

    def body_page(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        self.blist = W.QListWidget(); self.blist.setMaximumHeight(90); v.addWidget(self.blist)
        def buttons(items):
            row = W.QHBoxLayout(); v.addLayout(row)
            for name, fn in items:
                b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        buttons((("Add", lambda: self.add_body()), ("Duplicate", self.copy_body),
                 ("Remove", self.remove_body)))
        buttons((("Color", self.pick_color), ("Texture", self.pick_texture),
                 ("No texture", lambda: self.set_body(texture=""))))
        self.move = W.QPushButton("Move body tool (drag anywhere)")
        self.move.setCheckable(True)
        self.move.toggled.connect(self.set_move)
        v.addWidget(self.move)
        v.addWidget(self.body, 1)
        v.addWidget(W.QLabel("Shift+click edge: straight/curved. Ctrl+drag: move body."))
        buttons((("All straight", lambda: self.all_edges(0)), ("All curved", lambda: self.all_edges(1))))
        self.visible = W.QCheckBox("Show this body")
        self.repeat = spin(1, 50, 1)
        form = W.QFormLayout(); v.addLayout(form)
        form.addRow("Texture repeats", self.repeat)
        form.addRow(self.visible)
        self.visible.toggled.connect(lambda on: self.set_body(visible=on))
        self.repeat.valueChanged.connect(lambda x: self.set_body(repeat=x))
        self.blist.currentRowChanged.connect(self.show_body)
        return w

    def set_move(self, on):
        self.body.move_mode = on
        self.body.setCursor(QtCore.Qt.SizeAllCursor if on else QtCore.Qt.ArrowCursor)

    def current(self):
        i = self.blist.currentRow()
        return self.bodies[i] if 0 <= i < len(self.bodies) else None

    def add_body(self, data=None):
        n = self.next_id
        z = 20 + 30*len(self.bodies)
        B = dict(id=n, name=f"Body {n}", color="#e8dcc0", texture="", repeat=1.0, visible=True,
                 pts=[[r, h, 0] for r, h in ((60, z), (80, z+40), (77, z+40), (57, z))])
        B.update(data or {})
        B["history"] = []
        self.next_id = max(n, B["id"]) + 1
        self.bodies.append(B)
        self.blist.addItem(B["name"])
        self.target.addItem(B["name"], B["id"])
        self.blist.setCurrentRow(len(self.bodies)-1)
        self.timer.start()

    def copy_body(self):
        src = self.current()
        if src:
            n = self.next_id
            data = {k: v for k, v in src.items() if k != "history"}
            data.update(id=n, name=f"Body {n}", pts=[[r, z+20, c] for r, z, c in src["pts"]])
            self.add_body(data)
            for L in [L for L in self.layers if L["target"] == src["id"]]:
                self.add_layer({**{k: v for k, v in L.items() if not k.startswith("_")}, "target": n})

    def remove_body(self):
        i = self.blist.currentRow()
        if i < 0 or len(self.bodies) == 1:
            return
        gone = self.bodies.pop(i)["id"]
        self.target.removeItem(self.target.findData(gone))
        for k in reversed(range(len(self.layers))):
            if self.layers[k]["target"] == gone:
                del self.layers[k]
                self.list.takeItem(k)
        self.blist.takeItem(i)
        self.show_body(self.blist.currentRow())
        self.show_layer(self.list.currentRow())
        self.timer.start()

    def show_body(self, i):
        B = self.current()
        if not B:
            return
        self.body.pts, self.body.history = B["pts"], B["history"]
        for x, set_value, key in ((self.visible, self.visible.setChecked, "visible"),
                                  (self.repeat, self.repeat.setValue, "repeat")):
            x.blockSignals(True); set_value(B[key]); x.blockSignals(False)
        self.timer.start()

    def set_body(self, **change):
        if self.current():
            self.current().update(change)
            self.timer.start()

    def pick_color(self):
        c = W.QColorDialog.getColor(QtGui.QColor(self.current()["color"]), self)
        if c.isValid():
            self.set_body(color=c.name(), texture="")

    def pick_texture(self):
        f, _ = W.QFileDialog.getOpenFileName(self, "Texture", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if f:
            self.set_body(texture=f)

    def all_edges(self, value):
        B = self.current()
        B["history"].append([list(p) for p in B["pts"]])
        for p in B["pts"]:
            p[2] = value
        self.timer.start()

    def decor_page(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        self.list = W.QListWidget(); v.addWidget(self.list)
        row = W.QHBoxLayout(); v.addLayout(row)
        for name, fn in (("Add layer", self.add_layer), ("Remove", self.remove_layer),
                         ("Load image", self.pick_image)):
            b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        form = W.QFormLayout(); v.addLayout(form)
        self.target = W.QComboBox(); self.target.addItem("Tube", "tube")
        self.invert = W.QCheckBox()
        form.addRow("Apply to", self.target)
        self.fields = {}
        for key, label, lo, hi, val in (
                ("count", "Repeats around", 1, 100, 8), ("height", "Height, mm", -10, 20, 2.5),
                ("start", "From, % of profile", 0, 100, 8), ("end", "To, % of profile", 0, 100, 40),
                ("fill", "Tile width, %", 5, 100, 90), ("shift", "Rotate, % of tile", -100, 100, 0),
                ("twist", "Twist, % of tile", -500, 500, 0),
                ("smooth", "Smoothing", 0, 10, 2)):
            s = self.fields[key] = spin(lo, hi, val)
            if key == "count":
                s.setDecimals(0)
            s.valueChanged.connect(self.store_layer)
            form.addRow(label, s)
        form.addRow("Invert gray", self.invert)
        self.defaults = {k: s.value() for k, s in self.fields.items()}
        self.target.currentIndexChanged.connect(self.store_layer)
        self.invert.toggled.connect(self.store_layer)
        self.list.currentRowChanged.connect(self.show_layer)
        return w

    def add_layer(self, data=None):
        L = dict(data) if isinstance(data, dict) else dict(
            self.defaults, target=self.current()["id"], invert=False, image="")
        try:
            L.setdefault("smooth", 2.0)
            L["_img"] = load_image(L["image"]) if L["image"] else default_image()
        except OSError:
            W.QMessageBox.warning(self, "Image not found", L["image"])
            L["_img"] = default_image()
        self.layers.append(L)
        self.list.addItem(L["image"] or "built-in flower")
        self.list.setCurrentRow(len(self.layers)-1)
        self.timer.start()

    def remove_layer(self):
        i = self.list.currentRow()
        if i >= 0:
            del self.layers[i]
            self.list.takeItem(i)
            self.show_layer(self.list.currentRow())
            self.timer.start()

    def show_layer(self, i):
        if not 0 <= i < len(self.layers):
            return
        L = self.layers[i]
        widgets = [*self.fields.values(), self.target, self.invert]
        for x in widgets: x.blockSignals(True)
        for k, s in self.fields.items(): s.setValue(L[k])
        self.target.setCurrentIndex(self.target.findData(L["target"])); self.invert.setChecked(L["invert"])
        for x in widgets: x.blockSignals(False)

    def store_layer(self, *_):
        i = self.list.currentRow()
        if i >= 0:
            self.layers[i].update({k: s.value() for k, s in self.fields.items()},
                                  target=self.target.currentData(), invert=self.invert.isChecked())
            self.timer.start()

    def pick_image(self):
        i = self.list.currentRow()
        f, _ = W.QFileDialog.getOpenFileName(self, "Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)")
        if f and i >= 0:
            self.layers[i].update(image=f, _img=load_image(f))
            self.list.item(i).setText(f)
            self.timer.start()

    def around(self, target, base, per_tile):
        """Mesh columns: enough vertices for every repeated tile."""
        count = max([L["count"] for L in self.layers if L["target"] == target], default=0)
        return int(min(max(base, count*per_tile), 1800))

    def parts(self, nu, nv, per_tile):
        """(name, geometry, color, texture, repeat) for everything visible."""
        out = [(B["name"], revolve(B["pts"], self.layers, B["id"],
                                   self.around(B["id"], nu, per_tile), nv),
                B["color"], B["texture"], B["repeat"]) for B in self.bodies if B["visible"]]
        if self.use_tube.isChecked():
            out.append(("tube", tube(self.path.pts, self.diam.value(), self.twall.value(),
                                     self.layers, self.around("tube", nu//3, per_tile), nv), "#b89050", "", 1))
        return out

    def quality(self):
        dragging = any(e.drag is not None or e.move_from is not None
                       for e in (self.body, self.path))
        levels = ((240, 150, 32), (480, 300, 80), (720, 500, 128))  # around, along, per tile
        return levels[0 if dragging else self.detail.currentIndex()]

    def waiting_for_release(self):
        return not self.live.isChecked() and any(
            e.drag is not None or e.move_from is not None for e in (self.body, self.path))

    def rebuild(self):
        if self.waiting_for_release():
            return  # releasing the mouse triggers another rebuild
        B = self.current()
        self.body.ghosts = [o["pts"] for o in self.bodies if o is not B and o["visible"]]
        self.body.bands = [(L["start"], L["end"]) for L in self.layers if L["target"] == B["id"]]
        self.body.update()
        names = set()
        for name, geo, color, tex, repeat in self.parts(*self.quality()):
            options = dict(color=color)
            if tex and Path(tex).exists():
                texture = pv.read_texture(tex)
                texture.repeat = True
                geo, options = textured(geo, repeat), dict(texture=texture)
            elif not isinstance(geo, pv.PolyData):
                geo = closed_mesh(geo)
            self.view.add_mesh(geo, name=name, smooth_shading=True, split_sharp_edges=True, feature_angle=60,
                               reset_camera=False, **options)
            names.add(name)
        for name in self.shown - names:
            self.view.remove_actor(name)
        self.shown = names
        if self.first:
            self.view.reset_camera(); self.view.view_isometric(); self.first = False

    def export(self):
        f, kind = W.QFileDialog.getSaveFileName(
            self, "Export", "lamp.stl", "STL, one file per part (*.stl);;OBJ with colors (*.obj)")
        if not f:
            return
        if kind.startswith("OBJ"):
            write_obj(Path(f).with_suffix(".obj"), self.parts(480, 350, 96))
            return
        base = Path(f).with_suffix("")
        for name, geo, *_ in self.parts(900, 600, 128):
            mesh = geo if isinstance(geo, pv.PolyData) else closed_mesh(geo)
            mesh.save(f"{base}_{name.replace(' ', '_')}.stl")

    def save(self):
        f, _ = W.QFileDialog.getSaveFileName(self, "Save", "lamp.json", "JSON (*.json)")
        if f:
            data = dict(bodies=[{k: v for k, v in B.items() if k != "history"}
                                for B in self.bodies], path=self.path.pts, diam=self.diam.value(), twall=self.twall.value(),
                        layers=[{k: v for k, v in L.items() if not k.startswith("_")} for L in self.layers])
            with open(f, "w") as out:
                json.dump(data, out, indent=1)

    def open(self):
        f, _ = W.QFileDialog.getOpenFileName(self, "Open", "", "JSON (*.json)")
        if not f:
            return
        with open(f) as src:
            d = json.load(src)
        if "bodies" not in d:
            W.QMessageBox.warning(self, "Old project", "This file is from an earlier version.")
            return
        self.path.pts[:] = d["path"]
        self.path.history.clear()
        self.diam.setValue(d["diam"]); self.twall.setValue(d["twall"])
        self.layers.clear(); self.list.clear()
        self.bodies.clear(); self.blist.clear()
        while self.target.count() > 1:
            self.target.removeItem(1)
        for B in d["bodies"]:
            self.add_body(B)
        for L in d["layers"]:
            self.add_layer(L)
        self.path.update()


if __name__ == "__main__":
    qt = W.QApplication(sys.argv)
    win = App(); win.resize(1200, 750); win.show()
    sys.exit(qt.exec())
