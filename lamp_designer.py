#!/usr/bin/env python3
"""Lamp designer.  pip install numpy pillow PySide6 pyvista pyvistaqt"""
import json, sys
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

def round_closed(p, k=30):
    """Closed centripetal Catmull-Rom spline through all points (no cusps)."""
    out, m = [], len(p)
    u = np.linspace(0, 1, k, endpoint=False)[:, None]
    for i in range(m):
        a, b, c, d = (p[(i+j-1) % m] for j in range(4))
        t1, t2, t3 = (max(np.linalg.norm(y-x)**0.5, 1e-6) for x, y in ((a, b), (b, c), (c, d)))
        m1 = c - b + t2*((b-a)/t1 - (c-a)/(t1+t2))
        m2 = c - b + t2*((d-c)/t3 - (d-b)/(t2+t3))
        out.append((2*u**3-3*u**2+1)*b + (u**3-2*u**2+u)*m1
                   + (3*u**2-2*u**3)*c + (u**3-u**2)*m2)
    return np.vstack(out)

def section(pts, n, smooth=False):
    """Closed polygon (counter-clockwise, first point kept): samples and position 0..1."""
    p = np.array(pts, float)
    x, z = p.T
    if np.sum(x*np.roll(z, -1) - np.roll(x, -1)*z) < 0:
        p = np.vstack([p[:1], p[:0:-1]])
    if smooth:
        p = round_closed(p)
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

def heights(layers, target, s, theta):
    """Relief height for every (position along profile s, angle theta)."""
    total = np.zeros((len(s), len(theta)))
    S, T = np.meshgrid(s, theta, indexing="ij")
    for L in layers:
        if L["target"] != target or L["end"] <= L["start"]:
            continue
        img = L["_img"]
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

def revolve(pts, layers, nu, nv, smooth=False):
    c, s = section(pts, 2*nv, smooth)
    th = np.linspace(0, 2*np.pi, nu, endpoint=False)
    t = np.roll(c, -1, 0) - np.roll(c, 1, 0)
    t /= np.linalg.norm(t, axis=1)[:, None] + 1e-12
    n = np.c_[t[:, 1], -t[:, 0]]  # outward
    h = heights(layers, "body", s, th)
    v = c[:, None, :] + n[:, None, :]*h[:, :, None]
    r, z = np.maximum(v[..., 0], 0.2), v[..., 1]
    return closed_mesh(np.stack([r*np.cos(th), r*np.sin(th), z], -1))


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


# ---------------- user interface ----------------
class Editor(W.QWidget):
    """Left click: add/drag point. Right click: delete."""
    changed = QtCore.Signal()

    def __init__(self, pts, allow_negative):
        super().__init__()
        self.pts, self.neg, self.drag = pts, allow_negative, None
        self.closed, self.bands, self.smooth = not allow_negative, [], False
        self.setMinimumSize(340, 300)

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
            c, s = section(self.pts, 600, self.smooth)
            if self.smooth:  # faint control polygon
                g.setPen(QtGui.QPen(QtGui.QColor("#707886"), 1, QtCore.Qt.DashLine))
                g.drawPolygon([self.to_px(p) for p in self.pts])
                g.setPen(QtGui.QPen(QtGui.QColor("#ffcc66"), 2))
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

    def mousePressEvent(self, e):
        q = e.position()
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
                L = lambda a, b: np.linalg.norm(np.subtract(a, b))
                if k == 0 and not self.closed: return L(m, self.pts[0])
                if k == len(self.pts): return L(m, self.pts[-1])
                a, b = self.pts[k-1], self.pts[k]
                return L(a, m) + L(m, b) - L(a, b)
            i = min(range(len(self.pts)+1), key=detour)
            self.pts.insert(i, m.tolist())
        self.drag = i
        self.update()

    def mouseMoveEvent(self, e):
        if self.drag is not None:
            self.pts[self.drag] = self.to_mm(e.position())
            self.update(); self.changed.emit()

    def mouseReleaseEvent(self, _):
        self.drag = None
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

        self.body = Editor([[60, 20], [90, 70], [70, 140], [40, 200],
                            [37, 199], [67, 139], [87, 70], [57, 20]], False)
        self.path = Editor([[0, 195], [0, 240], [50, 260], [110, 235]], True)
        self.use_body, self.use_tube = W.QCheckBox("Show body"), W.QCheckBox("Show tube")
        self.use_body.setChecked(True); self.use_tube.setChecked(True)
        self.diam, self.twall = spin(2, 80, 14), spin(0.4, 20, 2, 0.2)

        tabs = W.QTabWidget()
        self.smooth = W.QCheckBox("Smooth curves")
        self.smooth.toggled.connect(self.set_smooth)
        tabs.addTab(self.page(self.use_body, self.body, [("", self.smooth)]), "Body")
        tabs.addTab(self.page(self.use_tube, self.path,
                              [("Diameter, mm", self.diam), ("Wall, mm", self.twall)]), "Tube")
        tabs.addTab(self.decor_page(), "Decoration")

        side = W.QWidget(); v = W.QVBoxLayout(side); v.addWidget(tabs)
        row = W.QHBoxLayout(); v.addLayout(row)
        for name, fn in (("Open", self.open), ("Save", self.save), ("Export STL", self.export)):
            b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        self.view = QtInteractor(self)
        split = W.QSplitter()
        split.addWidget(side); split.addWidget(self.view.interactor)
        split.setSizes([400, 800])
        self.setCentralWidget(split)

        for e in (self.body, self.path):
            e.changed.connect(self.timer.start)
        for s in (self.diam, self.twall):
            s.valueChanged.connect(self.timer.start)
        for c in (self.use_body, self.use_tube):
            c.toggled.connect(self.timer.start)
        self.add_layer()

    def page(self, check, editor, fields):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        v.addWidget(check); v.addWidget(editor, 1)
        form = W.QFormLayout(); v.addLayout(form)
        for label, s in fields:
            form.addRow(label, s)
        return w

    def set_smooth(self, on):
        self.body.smooth = on
        self.body.update()
        self.timer.start()

    def decor_page(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        self.list = W.QListWidget(); v.addWidget(self.list)
        row = W.QHBoxLayout(); v.addLayout(row)
        for name, fn in (("Add layer", self.add_layer), ("Remove", self.remove_layer),
                         ("Load image", self.pick_image)):
            b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        form = W.QFormLayout(); v.addLayout(form)
        self.target = W.QComboBox(); self.target.addItems(["body", "tube"])
        self.invert = W.QCheckBox()
        form.addRow("Apply to", self.target)
        self.fields = {}
        for key, label, lo, hi, val in (
                ("count", "Repeats around", 1, 100, 8), ("height", "Height, mm", -10, 20, 2.5),
                ("start", "From, % of profile", 0, 100, 8), ("end", "To, % of profile", 0, 100, 40),
                ("fill", "Tile width, %", 5, 100, 90), ("shift", "Rotate, % of tile", -100, 100, 0),
                ("twist", "Twist, % of tile", -500, 500, 0)):
            s = self.fields[key] = spin(lo, hi, val)
            if key == "count":
                s.setDecimals(0)
            s.valueChanged.connect(self.store_layer)
            form.addRow(label, s)
        form.addRow("Invert gray", self.invert)
        self.defaults = {k: s.value() for k, s in self.fields.items()}
        self.target.currentTextChanged.connect(self.store_layer)
        self.invert.toggled.connect(self.store_layer)
        self.list.currentRowChanged.connect(self.show_layer)
        return w

    def add_layer(self, data=None):
        L = dict(data) if isinstance(data, dict) else dict(
            self.defaults, target="body", invert=False, image="")
        try:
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
        self.target.setCurrentText(L["target"]); self.invert.setChecked(L["invert"])
        for x in widgets: x.blockSignals(False)

    def store_layer(self, *_):
        i = self.list.currentRow()
        if i >= 0:
            self.layers[i].update({k: s.value() for k, s in self.fields.items()},
                                  target=self.target.currentText(), invert=self.invert.isChecked())
            self.timer.start()

    def pick_image(self):
        i = self.list.currentRow()
        f, _ = W.QFileDialog.getOpenFileName(self, "Image", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)")
        if f and i >= 0:
            self.layers[i].update(image=f, _img=load_image(f))
            self.list.item(i).setText(f)
            self.timer.start()

    def meshes(self, nu, nv):
        out = {}
        if self.use_body.isChecked():
            out["body"] = revolve(self.body.pts, self.layers, nu, nv,
                                  self.body.smooth)
        if self.use_tube.isChecked():
            out["tube"] = tube(self.path.pts, self.diam.value(), self.twall.value(),
                               self.layers, max(nu//3, 48), nv)
        return out

    def rebuild(self):
        self.body.bands = [(L["start"], L["end"]) for L in self.layers if L["target"] == "body"]
        self.body.update()
        found = self.meshes(360, 200)
        for name, color in (("body", "#e8dcc0"), ("tube", "#b89050")):
            if name in found:
                self.view.add_mesh(found[name], name=name, color=color, smooth_shading=True,
                                   split_sharp_edges=True, reset_camera=False)
            else:
                self.view.remove_actor(name)
        if self.first:
            self.view.reset_camera(); self.view.view_isometric(); self.first = False

    def export(self):
        f, _ = W.QFileDialog.getSaveFileName(self, "Export", "lamp.stl", "STL (*.stl)")
        if f:
            parts = list(self.meshes(900, 500).values())
            if parts:
                pv.merge(parts, merge_points=False).save(f)

    def save(self):
        f, _ = W.QFileDialog.getSaveFileName(self, "Save", "lamp.json", "JSON (*.json)")
        if f:
            data = dict(body=self.body.pts, smooth=self.body.smooth, path=self.path.pts, diam=self.diam.value(), twall=self.twall.value(),
                        layers=[{k: v for k, v in L.items() if k != "_img"} for L in self.layers])
            with open(f, "w") as out:
                json.dump(data, out, indent=1)

    def open(self):
        f, _ = W.QFileDialog.getOpenFileName(self, "Open", "", "JSON (*.json)")
        if not f:
            return
        with open(f) as src:
            d = json.load(src)
        self.body.pts[:], self.path.pts[:] = d["body"], d["path"]
        self.diam.setValue(d["diam"]); self.twall.setValue(d["twall"])
        self.smooth.setChecked(d.get("smooth", False))
        self.layers.clear(); self.list.clear()
        for L in d["layers"]:
            self.add_layer(L)
        self.body.update(); self.path.update(); self.timer.start()


if __name__ == "__main__":
    qt = W.QApplication(sys.argv)
    win = App(); win.resize(1200, 750); win.show()
    sys.exit(qt.exec())
