#!/usr/bin/env python3
"""Lamp designer.  pip install numpy pillow PySide6 pyvista pyvistaqt manifold3d"""
import copy, json, multiprocessing, queue, shutil, sys, threading, time
from pathlib import Path
import numpy as np
from PIL import Image
import pyvista as pv
import manifold3d
from pyvistaqt import QtInteractor
from PySide6 import QtCore, QtGui, QtWidgets as W


# ---------------- geometry (units: mm) ----------------
def spline(pts, n, bend=0.0):
    """Open path, resampled evenly. pts: [x, z, curved]; 'curved' (default 1) is for
    the segment to the next point. Corners between straight segments are rounded."""
    xy = np.array([p[:2] for p in pts], float)
    curved = [len(p) < 3 or p[2] > 0.5 for p in pts]
    m = len(xy)
    u = np.linspace(0, 1, 40)[:, None]
    parts = []
    for i in range(m-1):
        b, c = xy[i], xy[i+1]
        e, length = c - b, np.linalg.norm(c - b)
        if curved[i]:
            a = xy[i-1] if i > 0 else 2*b - c
            d = xy[i+2] if i+2 < m else 2*c - b
            m1, m2 = (c-a)/2, (d-b)/2
            if i > 0 and not curved[i-1]:  # leave a straight segment smoothly
                m1 = (b-a)/max(np.linalg.norm(b-a), 1e-9)*length
            if i+2 < m and not curved[i+1]:
                m2 = (d-c)/max(np.linalg.norm(d-c), 1e-9)*length
            parts.append((2*u**3-3*u**2+1)*b + (u**3-2*u**2+u)*m1
                         + (3*u**2-2*u**3)*c + (u**3-u**2)*m2)
            continue
        start, end = b, c
        if i > 0 and not curved[i-1] and bend > 0:
            start = b + e/max(length, 1e-9)*min(bend, 0.45*length)
        if i+2 < m and not curved[i+1] and bend > 0:
            end = c - e/max(length, 1e-9)*min(bend, 0.45*length)
            after = xy[i+2] - c
            far = c + after/max(np.linalg.norm(after), 1e-9)*min(bend, 0.45*np.linalg.norm(after))
            parts.append(start + (end-start)*u)
            parts.append((1-u)**2*end + 2*u*(1-u)*c + u**2*far)
        else:
            parts.append(start + (end-start)*u)
    p = np.vstack(parts)
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    q = np.linspace(0, s[-1], n)
    return np.c_[np.interp(q, s, p[:, 0]), np.interp(q, s, p[:, 1])]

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
    u = np.linspace(0, 1, int(np.clip(n//(2*m), 6, 30)), endpoint=False)[:, None]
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
    counts = np.maximum(1, np.ceil(n*length/length.sum())).astype(int)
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

SOFT = {}

def soften(L):
    """Upscale and blur the relief image (cached), to remove stair steps."""
    key = (id(L["_img"]), L["smooth"])
    if key not in SOFT:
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
        SOFT[key] = L["_img"], np.clip(a, 0, 1)  # keeping the source keeps its id unique
    return SOFT[key][1]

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


TUBE_SHAPE_KEYS = ("id", "pts", "bend", "thread", "pitch", "tlen", "shape", "diam", "wall", "stem_w", "stem_l", "rot")

def ring2d(T, offset, k):
    """Tube cross-section, counter-clockwise, grown by offset (negative: shrunk).
    First coordinate lies across the path in the drawing plane, second is depth."""
    R = T["diam"]/2 + offset
    if T["shape"] == "keyhole":  # round head plus a narrower straight-sided stem
        half = np.clip(min(T["stem_w"], 0.95*T["diam"])/2 + offset, 0.1, 0.97*R)
        bottom = T["diam"]/2 + T["stem_l"] + offset
        xj = np.sqrt(R*R - half*half)
        side, cap = max(4, k//10), max(8, k//6)
        a = np.linspace(np.arcsin(half/R), 2*np.pi - np.arcsin(half/R),
                        k - 2*side - cap, endpoint=False)
        centre = max(bottom - half, xj + 0.01)  # of the rounded stem end
        line = lambda p, q: np.linspace(p, q, side, endpoint=False)
        e = np.linspace(-np.pi/2, np.pi/2, cap, endpoint=False)
        p = np.vstack([np.c_[R*np.cos(a), R*np.sin(a)],
                       line((xj, -half), (centre, -half)),
                       np.c_[centre + half*np.cos(e), half*np.sin(e)],
                       line((centre, half), (xj, half))])
    else:
        a = np.linspace(0, 2*np.pi, k, endpoint=False)
        p = R*np.c_[np.cos(a), np.sin(a)]
    r = np.radians(T["rot"])
    return p @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])

def thread_zones(T, total):
    """Stretches of the path (mm from its start) that carry a screw thread."""
    if T["thread"] == "none" or T["shape"] != "round":
        return []
    L = min(T["tlen"], total)
    ends = {"start": [(0, L)], "end": [(total-L, total)], "both": [(0, L), (total-L, total)]}
    return ends[T["thread"]]

def stations(T, n, zone=None):
    """Points along the path, much denser where there is a thread."""
    fine = spline(T["pts"], 4000, T["bend"])
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(fine, axis=0), axis=1))]
    step = T["pitch"]/16
    if zone:
        D = np.linspace(*zone, max(8, int((zone[1]-zone[0])/step)))
    else:
        D = np.linspace(0, d[-1], n)
        for a, b in thread_zones(T, d[-1]):
            D = np.r_[D, np.arange(a, b, step), a, b, max(a-0.01, 0), min(b+0.01, d[-1])]
        D = np.unique(D)
    return D, d[-1], np.c_[np.interp(D, d, fine[:, 0]), np.interp(D, d, fine[:, 1])]

def threaded(T, ring, D, total):
    """Cross-sections (stations, k, 2) with the screw groove cut into them."""
    rings = np.repeat(ring[None], len(D), axis=0)
    inside = np.zeros(len(D), bool)
    for a, b in thread_zones(T, total):
        inside |= (D >= a) & (D <= b)
    depth = max(0.0, min(1.0, T["wall"] - 0.6, 0.35*T["pitch"]))
    if not inside.any() or depth == 0:
        return rings, inside
    phase = (D[:, None]/T["pitch"] - np.arctan2(ring[:, 1], ring[:, 0])/(2*np.pi)) % 1
    crest = np.clip(1.6*(1 - 2*np.abs(phase - 0.5)) - 0.3, 0, 1)
    dr = depth*(1 - crest)*inside[:, None]
    return rings - ring/np.linalg.norm(ring, axis=1)[:, None]*dr[:, :, None], inside

def sweep(c, ring):
    """Carry 2D points (k, 2), or one set per station (n, k, 2), along the points c."""
    nm = normals(c)
    P = np.c_[c[:, 0], 0*c[:, 0], c[:, 1]]
    N = np.c_[nm[:, 0], 0*nm[:, 0], nm[:, 1]]
    ring = np.broadcast_to(ring, (len(c),) + ring.shape[-2:])
    return P[:, None, :] + N[:, None, :]*ring[..., :1] + np.array([0, 1, 0])*ring[..., 1:]

def tube(T, layers, nu, nv):
    """Hollow tube: (vertex grid, position along the path per vertex)."""
    wall = min(T["wall"], T["diam"]/2 - 0.2)
    if T["shape"] == "keyhole":
        wall = min(wall, min(T["stem_w"], 0.95*T["diam"])/2 - 0.1)
    outer, inner = ring2d(T, 0, nu), ring2d(T, -wall, nu)
    edge = np.roll(outer, -1, 0) - np.roll(outer, 1, 0)
    out = np.c_[edge[:, 1], -edge[:, 0]] / (np.linalg.norm(edge, axis=1)[:, None] + 1e-12)
    step = np.linalg.norm(np.roll(outer, -1, 0) - outer, axis=1)
    theta = 2*np.pi*np.r_[0, np.cumsum(step)[:-1]]/step.sum()
    D, total, c = stations(T, nv)
    s = D/total
    rings, thread = threaded(T, outer, D, total)
    h = np.maximum(heights(layers, T["id"], s, theta), -0.7*wall)
    h[thread] = 0  # no decoration on the screw
    verts = np.vstack([sweep(c, rings + out*h[:, :, None]), sweep(c, inner)[::-1]])
    return verts, np.tile(np.r_[s, s[::-1]][:, None], (1, nu))


def rod(T, gap, zone=None, screw=False, n=200, sides=96):
    """Solid bar with closed ends along a tube: cutting tool, or collar."""
    D, total, c = stations(T, n, zone)
    ring = ring2d(T, gap, sides)
    rings = sweep(c, threaded(T, ring, D, total)[0] if screw else ring)
    n = len(D)
    v = np.vstack([rings.reshape(-1, 3), rings[0].mean(0), rings[-1].mean(0)])
    idx = np.arange(n*sides).reshape(n, sides)
    a, b = idx[:-1], np.roll(idx[:-1], -1, 1)
    d, e = idx[1:], np.roll(idx[1:], -1, 1)
    start = np.c_[np.full(sides, n*sides), np.roll(idx[0], -1), idx[0]]
    end = np.c_[np.full(sides, n*sides+1), idx[-1], np.roll(idx[-1], -1)]
    tri = np.vstack([np.stack([a, b, e], -1).reshape(-1, 3),
                     np.stack([a, e, d], -1).reshape(-1, 3), start, end])
    p0, p1, p2 = (v[tri[:, k]] for k in range(3))
    if np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() < 0:
        tri = tri[:, ::-1]
    return v, tri

def solid(v, tri):
    # a separate face id per triangle stops the library from merging flat areas
    # into long slivers, which look ragged when shaded
    return manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.asarray(v, np.float32), tri_verts=np.asarray(tri, np.uint32),
        face_id=np.arange(len(tri), dtype=np.uint32)))

def solid_of(mesh):
    return solid(mesh.points, mesh.faces.reshape(-1, 4)[:, 1:])

def drill(mesh, cutters):
    """Subtract tubes (tube, clearance). A threaded tube leaves a matching thread
    in the material that is already there; nothing is added."""
    result, touched = solid_of(mesh), False
    for T, gap in cutters:
        tool = solid(*rod(T, gap, screw=True))
        if not (result ^ tool).is_empty():
            result, touched = result - tool, True
    if not touched:
        return mesh  # unchanged: the same object
    out = result.to_mesh()
    v, tri = np.array(out.vert_properties[:, :3], float), np.array(out.tri_verts)
    return pv.PolyData(v, np.c_[np.full(len(tri), 3), tri].ravel())

def thread_owners(bodies, tubes):
    """{(tube id, 'start' or 'end'): id of the one part that gets the thread}.
    Of the parts a threaded end passes through, it is the one nearest the tip."""
    screws = [T for T in tubes if T["thread"] != "none" and T["shape"] == "round"]
    if not screws:
        return {}
    spec = lambda T: {k: T[k] for k in TUBE_SHAPE_KEYS}
    hosts = []
    for B in bodies:
        if B["hole"] and B["visible"]:
            args, pose = body_job(B, [], 96, 100)
            hosts.append((B["id"], B["gap"], solid_of(closed_mesh(place(revolve(*args), pose)))))
    for T in tubes:
        if T["holes"] and T["visible"]:
            hosts.append((T["id"], T["gap"], solid_of(closed_mesh(tube(spec(T), [], 64, 100)[0]))))
    owners = {}
    for T in screws:
        path = spline(T["pts"], 600, T["bend"])
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        L = min(T["tlen"], d[-1])
        for end, zone in (("start", (0, L)), ("end", (d[-1]-L, d[-1]))):
            if T["thread"] not in (end, "both"):
                continue
            reach = {}
            for host, gap, body in hosts:
                if host == T["id"]:
                    continue
                hit = body ^ solid(*rod(spec(T), gap, zone))
                if hit.is_empty():
                    continue
                v = np.array(hit.to_mesh().vert_properties[:, [0, 2]], float)
                near = ((v[:, None, :] - path[None])**2).sum(-1).argmin(1)
                reach[host] = d[near].max() if end == "end" else d[-1] - d[near].min()
            if reach:
                owners[T["id"], end] = max(reach, key=reach.get)
    return owners

def corner_uv(mesh, pose, repeat):
    """Texture coordinates per triangle corner, wrapped around the body's axis."""
    x0, z0, angle = pose
    d, n = axis_vectors(angle)
    p = mesh.points
    rel = p[:, [0, 2]] - [x0, z0]
    tri = mesh.faces.reshape(-1, 4)[:, 1:]
    u = (np.arctan2(p[:, 1], rel @ n) / (2*np.pi) % 1)[tri]
    u[(np.ptp(u, axis=1) > 0.5)[:, None] & (u < 0.5)] += 1  # triangles on the seam
    h = rel @ d
    v = ((h - h.min()) / (np.ptp(h) + 1e-9))[tri]
    return np.stack([u*repeat, v], -1).reshape(-1, 2)

def simplify(mesh, tolerance):
    """Merge triangles while the surface moves by no more than about 'tolerance' mm.
    Fast, keeps the mesh closed, and removes most where the surface is flat."""
    tri = mesh.faces.reshape(-1, 4)[:, 1:]
    # no face ids here: unlike in the preview, merging flat areas is what we want
    out = manifold3d.Manifold(manifold3d.Mesh(
        vert_properties=np.asarray(mesh.points, np.float32),
        tri_verts=np.asarray(tri, np.uint32))).simplify(tolerance).to_mesh()
    v, tri = np.array(out.vert_properties[:, :3], float), np.array(out.tri_verts)
    if not len(tri):
        return mesh  # not a clean solid: keep it as it is
    return pv.PolyData(v, np.c_[np.full(len(tri), 3), tri].ravel())

def export_worker(parts, base, tolerance, queue):
    """Runs in a separate process, so the window never freezes."""
    try:
        report = []
        for k, (name, kind, args) in enumerate(parts):
            def tell(fraction, text):
                queue.put(("progress", int(100*(k+fraction)/len(parts)), f"{name}: {text}"))
            tell(0, "building mesh")
            if kind == "body":
                mesh = closed_mesh(place(revolve(*args[0]), args[1]))
                if args[2]:
                    tell(0.1, "cutting the hole")
                    mesh = drill(mesh, *args[2])
            else:
                mesh = closed_mesh(tube(*args[0])[0])
                if args[1]:
                    tell(0.1, "cutting holes")
                    mesh = drill(mesh, *args[1])
            before = mesh.n_cells
            if tolerance:
                tell(0.6, "removing triangles")
                mesh = simplify(mesh, tolerance)
            tell(0.85, "saving file")
            out = Path(f"{base}_{name.replace(' ', '_')}.stl")
            mesh.save(out)
            report.append(f"{out.name}: {before:,} → {mesh.n_cells:,} triangles, "
                          f"{out.stat().st_size/1e6:.1f} MB")
        queue.put(("done", 100, "\n".join(report) or "Nothing visible to export."))
    except Exception as error:
        queue.put(("error", 0, str(error)))

def axis_vectors(angle):
    """Unit vectors along and across an axis, in the drawing plane (x, z)."""
    a = np.radians(angle)
    return np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)])

def place(verts, pose):
    """From the body's own axis coordinates into the lamp."""
    x0, z0, angle = pose
    d, n = axis_vectors(angle)
    x, y, z = verts[..., 0], verts[..., 1], verts[..., 2]
    return np.stack([x0 + n[0]*x + d[0]*z, y, z0 + n[1]*x + d[1]*z], -1)

def body_job(B, layers, nu, nv):
    """Arguments for revolve (measured from the body's axis) and its pose."""
    d, n = axis_vectors(B["axis"][2])
    rel = np.array([p[:2] for p in B["pts"]], float) - B["axis"][:2]
    r, h = rel @ n, rel @ d
    if r.mean() < 0:  # drawn on the other side of the axis: same solid
        r = -r
    pts = [[a, b, p[2]] for a, b, p in zip(r, h, B["pts"])]
    return (pts, layers, B["id"], nu, nv), tuple(B["axis"])

def textured(verts, repeat, z):
    """Preview mesh with a duplicated seam, so a texture can wrap around."""
    V = np.pad(verts, ((0, 1), (0, 1), (0, 0)), mode="wrap")
    ni, nj = V.shape[:2]
    idx = np.arange(ni*nj).reshape(ni, nj)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    tri = np.vstack([np.stack([a, b, c], -1).reshape(-1, 3),
                     np.stack([a, c, d], -1).reshape(-1, 3)])
    mesh = pv.PolyData(V.reshape(-1, 3), np.c_[np.full(len(tri), 3), tri].ravel())
    z = np.pad(z, ((0, 1), (0, 1)), mode="wrap")
    u = np.tile(np.linspace(0, repeat, nj), (ni, 1))
    mesh.active_texture_coordinates = np.c_[u.ravel(), ((z-z.min())/(np.ptp(z)+1e-9)).ravel()]
    return mesh

def write_obj(path, parts):
    """parts: (name, verts or mesh, color, texture path, repeat). Writes OBJ + MTL."""
    base = Path(path)
    nv = nt = 0
    with open(base, "w") as obj, open(base.with_suffix(".mtl"), "w") as mtl:
        obj.write(f"mtllib {base.with_suffix('.mtl').name}\n")
        for k, (name, geo, color, tex, repeat, height) in enumerate(parts):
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
                uv = geo.field_data["corner_uv"] if "corner_uv" in geo.field_data else None
                if uv is not None:
                    for q in uv:
                        obj.write("vt %.4f %.4f\n" % tuple(q))
                for k3, tri in enumerate(geo.faces.reshape(-1, 4)[:, 1:] + nv + 1):
                    if uv is None:
                        obj.write("f %d %d %d\n" % tuple(tri))
                    else:
                        obj.write("f " + " ".join(f"{i}/{nt+3*k3+c+1}" for c, i in enumerate(tri)) + "\n")
                if uv is not None:
                    nt += len(uv)
                nv += geo.n_points
                continue
            ni, nj = geo.shape[:2]
            for p in geo.reshape(-1, 3):
                obj.write("v %.4f %.4f %.4f\n" % tuple(p))
            z0, dz = height.min(), np.ptp(height) + 1e-9
            for i in range(ni+1):
                for j in range(nj+1):
                    obj.write(f"vt {j/nj*repeat:.4f} {(height[i % ni, j % nj]-z0)/dz:.4f}\n")
            for i in range(ni):
                for j in range(nj):
                    q = ((i, j), (i, j+1), (i+1, j+1), (i+1, j))
                    obj.write("f " + " ".join(
                        f"{nv+(a % ni)*nj+b % nj+1}/{nt+a*(nj+1)+b+1}" for a, b in q) + "\n")
            nv += ni*nj
            nt += (ni+1)*(nj+1)


# ---------------- user interface ----------------
def spoiler(layout, title, expanded=True):
    """Collapsible block; returns the layout to put widgets into."""
    head = W.QToolButton()
    head.setText(title); head.setCheckable(True); head.setChecked(expanded)
    head.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    head.setArrowType(QtCore.Qt.DownArrow if expanded else QtCore.Qt.RightArrow)
    box = W.QWidget()
    inner = W.QVBoxLayout(box); inner.setContentsMargins(0, 0, 0, 0)
    box.setVisible(expanded)
    def toggle(on):
        box.setVisible(on)
        head.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
    head.toggled.connect(toggle)
    layout.addWidget(head); layout.addWidget(box)
    return inner


class Editor(W.QWidget):
    """Left click: add/drag point. Right click: delete."""
    changed = QtCore.Signal()

    def __init__(self, pts, allow_negative):
        super().__init__()
        self.pts, self.neg, self.drag = pts, allow_negative, None
        self.closed, self.bands, self.overlays = not allow_negative, [], []
        self.axis_drag = None
        self.move_from, self.move_mode = None, False
        self.setMinimumSize(300, 240)
        self.history, self.before, self.axis = [], None, [0.0, 0.0, 0.0]
        self.k, self.cx, self.cz = None, 0, 0
        self.tool, self.pan, self.mouse = None, None, [0, 0]
        self.bend, self.named = 20.0, []
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.marked, self.guides = [], []

    bp = {}  # blueprint shared by both editors: path, pm, s (mm/px), x, z (top left), opacity

    locked = False  # shared by both editors
    show_sizes, lamp = True, None  # lamp: (low, high) corner of everything visible

    def snap(self, m):
        """Hold the nearest neighbouring edge horizontal or vertical; the point
        stays free to slide along it. A second edge catches only when close."""
        i, n, found = self.drag, len(self.pts), []
        for j in (i-1, i+1):
            if self.closed or 0 <= j < n:
                q = self.pts[j % n]
                found += [(abs(m[k]-q[k]), k, q[k]) for k in (0, 1)]
        if self.closed and self.axis[2] == 0 and abs(m[0]-self.axis[0])*self.k < 10:
            found.append((abs(m[0]-self.axis[0]), 0, self.axis[0]))  # gravity to the axis
        out, self.guides = list(m), []
        for off, k, value in sorted(found):
            taken = [g[0] for g in self.guides]
            if k not in taken and (not taken or off*self.k < 8):
                out[k] = value
                self.guides.append((k, value))
        return out

    def label(self, g, where, text):
        box = QtCore.QRectF(g.fontMetrics().boundingRect(text)).adjusted(-3, -1, 3, 1)
        box.moveCenter(where)
        g.fillRect(box, QtGui.QColor(20, 22, 28, 215))
        g.drawText(box, QtCore.Qt.AlignCenter, text)

    def dimension(self, g, a, b, shift, color, name=""):
        """Dimension line between two points in mm, moved aside by 'shift' pixels."""
        p, q = self.to_px(a), self.to_px(b)
        length = float(np.hypot(b[0]-a[0], b[1]-a[1]))
        line = QtCore.QLineF(p, q)
        if line.length() < 2:
            return
        side = QtCore.QPointF(-line.dy(), line.dx())/line.length()
        off = side*shift
        g.setPen(QtGui.QPen(QtGui.QColor(color), 1))
        g.drawLine(p, p+off*1.15)
        g.drawLine(q, q+off*1.15)
        g.drawLine(p+off, q+off)
        for end in (p+off, q+off):
            g.drawLine(end - side*4, end + side*4)
        self.label(g, (p+q)/2 + off, f"{name}{length:.1f}")

    def draw_sizes(self, g):
        if self.lamp:  # whole lamp, front view
            (x0, z0), (x1, z1) = self.lamp
            self.dimension(g, (x0, z0), (x1, z0), 40, "#8fd18f", "lamp W ")
            self.dimension(g, (x0, z0), (x0, z1), 40, "#8fd18f", "lamp H ")
        if self.closed:  # selected body, measured along and across its axis
            d, n = axis_vectors(self.axis[2])
            origin = np.array(self.axis[:2])
            rel = section(self.pts, 400)[0] - origin
            r, h = rel @ n, rel @ d
            R = np.abs(r).max()
            side = 1 if r.mean() >= 0 else -1
            at = lambda u, v: origin + n*u + d*v
            self.dimension(g, at(-R, h.min()), at(R, h.min()), 18, "#ff9f9f", "Ø ")
            self.dimension(g, at(side*R, h.max()), at(side*R, h.min()), 18*side, "#ff9f9f", "H ")
        else:  # selected tube path
            c = spline(self.pts, 400, self.bend)
            total = np.linalg.norm(np.diff(c, axis=0), axis=1).sum()
            (x0, z0), (x1, z1) = c.min(0), c.max(0)
            self.dimension(g, (x0, z1), (x1, z1), -18, "#ff9f9f")
            self.dimension(g, (x1, z1), (x1, z0), -18, "#ff9f9f")
            g.setPen(QtGui.QColor("#ff9f9f"))
            self.label(g, self.to_px(c[-1]) + QtCore.QPointF(0, 18), f"path length {total:.1f}")
        # edges at the point being dragged, or under the cursor
        target = ("point", self.drag) if self.drag is not None else self.hit(self.to_px(self.mouse))
        if target:
            kind, i = target
            n = len(self.pts)
            g.setPen(QtGui.QColor("white"))
            for k in ([i-1, i] if kind == "point" else [i]):
                if self.closed or 0 <= k < n-1:
                    a, b = self.pts[k % n], self.pts[(k+1) % n]
                    mid = (self.to_px(a) + self.to_px(b))/2
                    self.label(g, mid, f"{np.hypot(b[0]-a[0], b[1]-a[1]):.1f}")

    def names_at(self, q):
        """Names of the bodies and tubes under the screen position q."""
        found = []
        for name, shapes, radius in self.named:
            for s in shapes:
                px = [self.to_px(p) for p in s]
                near = min(QtCore.QLineF(q, p).length() for p in px)
                inside = radius is None and QtGui.QPolygonF(px).containsPoint(q, QtCore.Qt.OddEvenFill)
                if inside or near < max(6, (radius or 0)*self.k):
                    found.append(name)
                    break
        return found

    def fit(self):
        p = np.array([q[:2] for q in self.pts] + [self.axis[:2]], float)
        lo, hi = p.min(0), p.max(0)
        if self.bp:
            w, h = self.bp["pm"].width()*self.bp["s"], self.bp["pm"].height()*self.bp["s"]
            lo = np.minimum(lo, [self.bp["x"], self.bp["z"]-h])
            hi = np.maximum(hi, [self.bp["x"]+w, self.bp["z"]])
        size = np.maximum(hi-lo, 20)*1.35
        self.k = min(self.width()/size[0], self.height()/size[1])
        self.cx, self.cz = (lo+hi)/2
        self.update()

    def to_px(self, p):
        return QtCore.QPointF(self.width()/2 + (p[0]-self.cx)*self.k,
                              self.height()/2 - (p[1]-self.cz)*self.k)

    def raw(self, q):
        return [self.cx + (q.x()-self.width()/2)/self.k, self.cz - (q.y()-self.height()/2)/self.k]

    def to_mm(self, q):
        x, z = self.raw(q)
        return [x, z]

    def wheelEvent(self, e):
        q = e.position()
        before = self.raw(q)
        self.k = float(np.clip(self.k * 1.2**(e.angleDelta().y()/120), 0.3, 200))
        after = self.raw(q)
        self.cx += before[0]-after[0]
        self.cz += before[1]-after[1]
        self.update()

    def paintEvent(self, _):
        if self.k is None:
            self.fit()
        g = QtGui.QPainter(self)
        g.setRenderHint(QtGui.QPainter.Antialiasing)
        g.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        g.fillRect(self.rect(), QtGui.QColor("#20242b"))
        if self.bp:
            pm, s = self.bp["pm"], self.bp["s"]*self.k
            g.setOpacity(self.bp["opacity"])
            corner = self.to_px((self.bp["x"], self.bp["z"]))
            g.drawPixmap(QtCore.QRectF(corner, QtCore.QSizeF(pm.width()*s, pm.height()*s)),
                         pm, QtCore.QRectF(pm.rect()))
            g.setOpacity(1)
        step = next((s for s in (1, 2, 5, 10, 20, 50, 100, 200) if s*self.k >= 35), 500)
        (x0, z1), (x1, z0) = self.raw(QtCore.QPointF(0, 0)), self.raw(QtCore.QPointF(self.width(), self.height()))
        for x in np.arange(np.floor(x0/step)*step, x1, step):
            px = self.to_px((x, 0)).x()
            g.setPen(QtGui.QColor(128, 136, 150, 70))
            g.drawLine(QtCore.QPointF(px, 0), QtCore.QPointF(px, self.height()))
            g.setPen(QtGui.QColor("#a0a8b6"))
            g.drawText(QtCore.QPointF(px+2, self.height()-3), f"{x:g}")
        for z in np.arange(np.floor(z0/step)*step, z1, step):
            py = self.to_px((0, z)).y()
            g.setPen(QtGui.QColor(128, 136, 150, 70))
            g.drawLine(QtCore.QPointF(0, py), QtCore.QPointF(self.width(), py))
            g.setPen(QtGui.QColor("#a0a8b6"))
            g.drawText(QtCore.QPointF(2, py-2), f"{z:g}")
        g.setPen(QtGui.QPen(QtGui.QColor("#e06060"), 1, QtCore.Qt.DashLine))
        d = axis_vectors(self.axis[2])[0]
        origin = np.array(self.axis[:2])
        g.drawLine(self.to_px(origin - 3000*d), self.to_px(origin + 3000*d))
        if self.closed:  # handles: square moves the axis, diamond rotates it
            g.setBrush(QtGui.QColor("#e06060"))
            g.drawRect(QtCore.QRectF(self.to_px(origin) - QtCore.QPointF(6, 6), QtCore.QSizeF(12, 12)))
            q = self.to_px(origin + d*60/self.k)
            g.drawPolygon([q + QtCore.QPointF(x, y) for x, y in ((0, -8), (8, 0), (0, 8), (-8, 0))])
            g.setBrush(QtCore.Qt.NoBrush)
        for color, dashed, closed, line in self.overlays:
            g.setPen(QtGui.QPen(QtGui.QColor(color), 1,
                                QtCore.Qt.DashLine if dashed else QtCore.Qt.SolidLine))
            draw = g.drawPolygon if closed else g.drawPolyline
            draw([self.to_px(p) for p in line])
        yellow = QtGui.QPen(QtGui.QColor("#ffcc66"), 2)
        if self.closed:
            c, s = section(self.pts, 2000)
            g.setPen(yellow)
            g.drawPolygon([self.to_px(p) for p in c])
            g.setPen(QtGui.QPen(QtGui.QColor("#50d0ff"), 4))
            for a, b in self.bands:
                g.drawPoints([self.to_px(p) for p in c[(s >= a/100) & (s <= b/100)]])
            g.setPen(yellow)
            g.drawText(self.to_px(self.pts[0]) + QtCore.QPointF(8, 12), "start")
        else:
            g.setPen(yellow)
            g.drawPolyline([self.to_px(p) for p in spline(self.pts, 1000, self.bend)])
        for p in self.pts:
            g.drawEllipse(self.to_px(p), 5, 5)
        if self.marked:  # what the menu is about to delete
            g.setPen(QtGui.QPen(QtGui.QColor("white"), 3))
            g.drawPolyline([self.to_px(p) for p in self.marked])
            for p in self.marked:
                g.drawEllipse(self.to_px(p), 7, 7)
        g.setPen(QtGui.QPen(QtGui.QColor("#50ffa0"), 1, QtCore.Qt.DashLine))
        for k, v in self.guides:
            a, b = ((v, z0), (v, z1)) if k == 0 else ((x0, v), (x1, v))
            g.drawLine(self.to_px(a), self.to_px(b))
        if self.show_sizes:
            self.draw_sizes(g)
        if self.underMouse() and self.drag is None:
            q = self.to_px(self.mouse)
            names = self.names_at(q)
            if names:
                g.setPen(QtGui.QColor("#ffe9a8"))
                self.label(g, q + QtCore.QPointF(20, -20), ", ".join(names))
        if self.locked:
            g.setPen(QtGui.QColor("#ff9f9f"))
            g.drawText(6, 32, "LOCKED (Ctrl+L)")
        g.setPen(QtGui.QColor("white"))
        hint = {"cal1": "Click the first end of a known length", "cal2": "Click the second end",
                "zero": "Click the point that is x=0 (lamp axis), z=0 (base)",
                "move": "Drag the blueprint"}.get(self.tool, "")
        g.drawText(6, 16, f"x {self.mouse[0]:.1f}  z {self.mouse[1]:.1f} mm   {hint}")

    def blueprint_click(self, p):
        if self.tool == "cal1":
            self.first_point, self.tool = p, "cal2"
        elif self.tool == "cal2":
            a, self.tool = self.first_point, None
            now = float(np.hypot(p[0]-a[0], p[1]-a[1]))
            real, ok = W.QInputDialog.getDouble(self, "Calibrate", "Real length, mm", now, 0.1, 1e5, 2)
            if ok and now > 0:
                k = real/now
                self.bp.update(s=self.bp["s"]*k, x=a[0]+(self.bp["x"]-a[0])*k,
                               z=a[1]+(self.bp["z"]-a[1])*k)
        elif self.tool == "zero":
            self.bp.update(x=self.bp["x"]-p[0], z=self.bp["z"]-p[1])
            self.cx -= p[0]
            self.cz -= p[1]
            self.tool = None
        self.update()

    def undo(self):
        if not self.locked and self.drag is None and self.history:
            pts, self.axis[:] = self.history.pop()
            self.pts[:] = pts  # in place: the body shares this list
            self.update(); self.changed.emit()

    def hit(self, q):
        """('point'|'line', index) under the screen position q, or None."""
        px = [self.to_px(p) for p in self.pts]
        dist = [QtCore.QLineF(q, p).length() for p in px]
        if min(dist) < 10:
            return "point", int(np.argmin(dist))
        best, found = 25, None
        for k in range(len(px) if self.closed else len(px)-1):
            a, b = px[k], px[(k+1) % len(px)]
            ab, aq = b-a, q-a
            u = QtCore.QPointF.dotProduct(aq, ab) / max(QtCore.QPointF.dotProduct(ab, ab), 1e-9)
            d = QtCore.QLineF(q, a + ab*min(max(u, 0), 1)).length()
            if d < best:
                best, found = d, ("line", k)
        return found

    def delete(self, target):
        n = len(self.pts)
        if self.locked or target is None or n <= (3 if self.closed else 2):
            return
        self.history.append(([list(p) for p in self.pts], list(self.axis)))
        kind, i = target
        if kind == "line":  # shrink the line to its midpoint
            j = (i+1) % n
            a, b = self.pts[i], self.pts[j]
            a[:] = [(a[0]+b[0])/2, (a[1]+b[1])/2, *b[2:]]
            i = j
        del self.pts[i]
        self.update(); self.changed.emit()

    def context_menu(self, q, where):
        target = self.hit(q)
        if target is None:
            return
        kind, i = target
        ends = [i] if kind == "point" else [i, (i+1) % len(self.pts)]
        self.marked = [self.pts[k][:2] for k in ends]
        self.update()
        menu = W.QMenu(self)
        action = menu.addAction(f"Delete {kind}")
        action.setEnabled(len(self.pts) > (3 if self.closed else 2))
        chosen = menu.exec(where)
        self.marked = []
        if chosen == action:
            self.delete(target)
        self.update()

    def leaveEvent(self, _):
        self.update()

    def enterEvent(self, _):
        self.setFocus()  # so the Delete key acts on what is under the cursor

    def keyPressEvent(self, e):
        if e.key() in (QtCore.Qt.Key_Delete, QtCore.Qt.Key_Backspace):
            if self.drag is None:
                self.delete(self.hit(self.mapFromGlobal(QtCore.QPointF(QtGui.QCursor.pos()))))
        else:
            super().keyPressEvent(e)

    def mousePressEvent(self, e):
        if e.button() == QtCore.Qt.RightButton:
            if not self.tool and not self.locked:
                self.context_menu(e.position(), e.globalPosition().toPoint())
            return
        q, left = e.position(), e.button() == QtCore.Qt.LeftButton
        if e.button() == QtCore.Qt.MiddleButton or (left and e.modifiers() & QtCore.Qt.AltModifier):
            self.pan = q
            return
        if self.tool and self.bp:
            if left and self.tool == "move":
                self.pan = q
            elif left:
                self.blueprint_click(self.raw(q))
            return
        if self.locked:
            return  # zoom, pan and blueprint tools still work above
        if self.before is None:
            self.before = ([list(p) for p in self.pts], list(self.axis))
        q = e.position()
        if self.closed and e.button() == QtCore.Qt.LeftButton and (
                self.move_mode or e.modifiers() & QtCore.Qt.ControlModifier):
            self.move_from, self.moved = self.raw(q), [0.0, 0.0]
            return
        dist = [QtCore.QLineF(q, self.to_px(p)).length() for p in self.pts]
        i = int(np.argmin(dist))
        if self.closed and e.button() == QtCore.Qt.LeftButton and dist[i] >= 10:
            origin = np.array(self.axis[:2])
            tip = origin + axis_vectors(self.axis[2])[0]*60/self.k
            for mode, spot in (("move", origin), ("turn", tip)):
                if QtCore.QLineF(q, self.to_px(spot)).length() < 11:
                    self.axis_drag = mode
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
            # the edge that was clicked, or split by the new point
            edge = self.pts[i-1 if self.closed else min(max(i-1, 0), len(self.pts)-2)]
            if e.modifiers() & QtCore.Qt.ShiftModifier:  # toggle straight/curved
                edge[2] = 1 - edge[2]
                self.update(); self.changed.emit()
                return
            new = m.tolist() + [edge[2]]
            self.pts.insert(i, new)
        self.drag = i
        self.update()

    def mouseMoveEvent(self, e):
        self.mouse = self.raw(e.position())
        self.update()
        if self.pan is not None:
            d = (e.position()-self.pan)/self.k
            self.pan = e.position()
            if self.tool == "move":
                self.bp["x"] += d.x()
                self.bp["z"] -= d.y()
            else:
                self.cx -= d.x()
                self.cz += d.y()
            return
        if self.axis_drag:
            x, z = self.raw(e.position())
            if self.axis_drag == "move":
                self.axis[:2] = [x, z]
            else:
                angle = float(np.degrees(np.arctan2(x-self.axis[0], z-self.axis[1])))
                if e.modifiers() & QtCore.Qt.ShiftModifier:
                    angle = 15.0*round(angle/15)
                self.axis[2] = angle
            self.update(); self.changed.emit()
        elif self.move_from is not None:
            now = self.raw(e.position())
            total = [now[0]-self.move_from[0], now[1]-self.move_from[1]]  # since the press
            self.guides = []
            if e.modifiers() & QtCore.Qt.ShiftModifier:  # only sideways or only up/down
                k = 0 if abs(total[0]) < abs(total[1]) else 1
                total[k] = 0.0
                self.guides = [(k, self.move_from[k])]
            dx, dz = total[0]-self.moved[0], total[1]-self.moved[1]
            self.moved = total
            for p in self.pts:
                p[0] += dx
                p[1] += dz
            self.axis[0] += dx  # the axis travels with its body
            self.axis[1] += dz
            self.update(); self.changed.emit()
        elif self.drag is not None:
            m = self.to_mm(e.position())
            self.guides = []
            if e.modifiers() & QtCore.Qt.ShiftModifier:
                m = self.snap(m)
            self.pts[self.drag][:2] = m
            self.update(); self.changed.emit()

    def mouseReleaseEvent(self, _):
        if self.pan is not None or self.tool:
            if self.pan is not None and self.tool == "move":
                self.tool = None
            self.pan = None
            return
        self.drag = self.move_from = self.axis_drag = None
        self.guides = []
        if self.before is not None and self.before != (self.pts, self.axis):
            self.history = self.history[-99:] + [self.before]  # one step per click or drag
        self.before = None
        self.changed.emit()


def spin(lo, hi, val, step=1.0):
    s = W.QDoubleSpinBox()
    s.setRange(lo, hi); s.setValue(val); s.setSingleStep(step)
    return s


class PreviewJob(threading.Thread):
    """Builds preview meshes from a private copy of the project. No Qt widgets here."""

    def __init__(self, app, quality, shape_only):
        super().__init__(daemon=True)
        own = lambda d: {k: (v if k.startswith("_") else copy.deepcopy(v))
                         for k, v in d.items() if k != "history"}
        self.bodies, self.tubes, self.layers = (
            [own(d) for d in group] for group in (app.bodies, app.tubes, app.layers))
        self.cache, self.shown = app.cache, dict(app.shown)
        self.quality, self.shape_only = quality, shape_only
        self.total = sum(d["visible"] for d in self.bodies + self.tubes)
        self.done, self.current, self.cancelled = 0, "", False
        self.result, self.error = {}, None

    # the same geometry code as for export, run on the copies
    def around(self, *a): return App.around(self, *a)
    def hole_job(self, *a): return App.hole_job(self, *a)
    def tube_spec(self, T): return App.tube_spec(self, T)
    def tube_hole_job(self, *a): return App.tube_hole_job(self, *a)
    def cutter(self, *a): return App.cutter(self, *a)

    def report(self, name):
        if self.cancelled:
            raise InterruptedError
        self.current = name

    def run(self):
        try:
            for name, geo, color, tex, repeat, height in App.parts(
                    self, *self.quality, decorate=not self.shape_only, cache=True):
                sign = (self.cache[name][0], color, tex, repeat)
                mesh, options = None, dict(color=color)
                if self.shown.get(name) != sign:
                    self.report(name)
                    mesh, options = self.prepare(geo, options, tex, repeat, height)
                self.result[name] = sign, mesh, options
                self.done += 1
        except InterruptedError:
            pass
        except Exception as error:
            self.error = f"{type(error).__name__}: {error}"

    def prepare(self, geo, options, tex, repeat, height):
        """Everything slow that the screen needs: mesh, texture mapping, normals."""
        textured_part = tex and Path(tex).exists()
        if textured_part:
            texture = pv.read_texture(tex)
            texture.repeat = True
            options = dict(texture=texture)
        if textured_part and height is None:  # body with a hole: flat-shaded
            tri = geo.faces.reshape(-1, 4)[:, 1:].ravel()
            mesh = pv.PolyData(geo.points[tri], np.c_[np.full(len(tri)//3, 3),
                               np.arange(len(tri)).reshape(-1, 3)].ravel())
            mesh.active_texture_coordinates = np.asarray(geo.field_data["corner_uv"])
            return mesh, dict(options, smooth_shading=False)
        if textured_part:
            geo = textured(geo, repeat, height)
        elif not isinstance(geo, pv.PolyData):
            geo = closed_mesh(geo)
        mesh = geo.compute_normals(cell_normals=False, split_vertices=True, feature_angle=60)
        return mesh, dict(options, smooth_shading=True)


class WheelGuard(QtCore.QObject):
    """Scrolling over a field that was not clicked scrolls the panel instead."""

    def eventFilter(self, obj, event):
        if event.type() == QtCore.QEvent.Wheel and not obj.hasFocus():
            event.ignore()
            return True
        return False


class App(W.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Lamp designer")
        self.layers, self.first = [], True
        self.timer = QtCore.QTimer(singleShot=True, interval=150)
        self.timer.timeout.connect(self.rebuild)

        self.bodies, self.next_id, self.shown = [], 1, {}
        self.cache, self.file, self.saved = {}, "", ""
        self.body = Editor([[0, 0, 0], [10, 0, 0], [10, 10, 0]], False)
        self.path = Editor([[0, 0], [1, 0]], True)
        self.tubes, self.next_tube = [], 1
        tabs = W.QTabWidget()
        tabs.addTab(self.body_page(), "Bodies")
        tabs.addTab(self.tube_page(), "Tubes")
        tabs.addTab(self.decor_page(), "Decoration")

        undo = QtGui.QShortcut(QtGui.QKeySequence.Undo, self)
        undo.activated.connect(lambda: tabs.currentIndex() < 2
                               and (self.body, self.path)[tabs.currentIndex()].undo())

        side = W.QWidget(); v = W.QVBoxLayout(side); v.addWidget(tabs)
        self.view = QtInteractor(self)
        self.view.enable_anti_aliasing()
        opts = spoiler(v, "3D preview options", False)
        self.live = W.QCheckBox("Update 3D while dragging")
        opts.addWidget(self.live)
        self.manual = W.QCheckBox("Redraw polygon edits only on Apply")
        opts.addWidget(self.manual)
        self.manual.toggled.connect(lambda on: on or self.apply_now())
        self.apply = W.QPushButton("Apply to 3D")
        self.apply.setEnabled(False)
        self.apply.clicked.connect(self.apply_now)
        self.apply.setStyleSheet("QPushButton:enabled {background: #c0392b; color: white; padding: 4px 12px;}")
        self.shape_only = W.QCheckBox("Shape only (no decorations, fast)")
        self.shape_only.toggled.connect(self.timer.start)
        bar = self.addToolBar("File")
        bar.setMovable(False)
        for text, fn, key in (("Load", self.open, "Ctrl+O"), ("Save", self.save, "Ctrl+S"),
                              ("Save as…", self.save_as, "Ctrl+Shift+S"), ("Export", self.export, "Ctrl+E")):
            action = bar.addAction(text)
            action.setShortcut(QtGui.QKeySequence(key))
            action.triggered.connect(lambda _=False, fn=fn: fn())
        bar.addSeparator()
        bar.addWidget(self.apply)
        bar.addSeparator()
        bar.addWidget(self.shape_only)
        bar.addSeparator()
        self.lock = W.QCheckBox("Lock drawing")
        self.lock.setShortcut(QtGui.QKeySequence("Ctrl+L"))
        self.lock.toggled.connect(self.set_lock)
        bar.addWidget(self.lock)
        bar.addSeparator()
        self.edit_detail, self.export_detail = spin(5, 200, 40, 5), spin(10, 200, 100, 10)
        for label, field, tip in (
                (" Edit triangles ", self.edit_detail, "Fewer: faster preview, less memory"),
                (" Export triangles ", self.export_detail, "Used for STL and OBJ files")):
            field.setDecimals(0); field.setSuffix(" %"); field.setToolTip(tip)
            bar.addWidget(W.QLabel(label)); bar.addWidget(field)
        self.edit_detail.valueChanged.connect(self.timer.start)
        def buttons(items, into=v):
            row = W.QHBoxLayout(); into.addLayout(row)
            for name, fn in items:
                b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        bp = spoiler(v, "Blueprint and view")
        buttons((("Blueprint…", self.pick_blueprint), ("Calibrate", lambda: self.tool("cal1")),
                 ("Set zero", lambda: self.tool("zero")), ("Move print", lambda: self.tool("move")),
                 ("Remove print", self.remove_blueprint)), bp)
        self.opacity = W.QSlider(QtCore.Qt.Horizontal)
        self.opacity.setRange(5, 100); self.opacity.setValue(50)
        self.opacity.valueChanged.connect(self.set_opacity)
        row = W.QHBoxLayout(); bp.addLayout(row)
        row.addWidget(W.QLabel("Blueprint opacity")); row.addWidget(self.opacity)
        self.big = W.QPushButton("Big editor"); self.big.setCheckable(True)
        self.big.toggled.connect(self.set_big)
        row.addWidget(self.big)
        buttons((("Fit view (both editors)", self.fit_views),), bp)
        sizes = W.QCheckBox("Show sizes (mm)")
        sizes.setChecked(True)
        sizes.toggled.connect(self.set_sizes)
        bp.addWidget(sizes)
        split = self.split = W.QSplitter()
        scroll = W.QScrollArea()  # keeps the window's minimum height small
        scroll.setWidgetResizable(True)
        scroll.setWidget(side)
        scroll.setMinimumWidth(380)
        split.addWidget(scroll); split.addWidget(self.view.interactor)
        split.setSizes([400, 800])
        self.setCentralWidget(split)

        for e in (self.body, self.path):
            e.changed.connect(self.edited)
        self.worker, self.pending, self.busy = None, False, False
        self.poll = QtCore.QTimer(self, interval=50)
        self.poll.timeout.connect(self.check_job)
        self.progress = W.QProgressBar()
        self.progress.setMaximumWidth(320)
        self.progress.hide()
        self.statusBar().addPermanentWidget(self.progress)
        self.triangles, self.count = {}, W.QLabel()
        self.statusBar().addPermanentWidget(self.count)
        self.add_body()
        self.add_tube()
        self.add_layer()
        self.settings = QtCore.QSettings("LampDesigner", "LampDesigner")
        self.guard = WheelGuard(self)
        for kind in (W.QAbstractSpinBox, W.QComboBox, W.QSlider):
            for field in self.findChildren(kind):
                field.setFocusPolicy(QtCore.Qt.StrongFocus)  # the wheel gives no focus
                field.installEventFilter(self.guard)
        for key, field in (("edit", self.edit_detail), ("export", self.export_detail)):
            field.setValue(float(self.settings.value("detail/" + key, "") or field.value()))
            field.valueChanged.connect(lambda x, key=key: self.settings.setValue("detail/" + key, x))
        self.mark_saved()
        self.load_last()
        self.watch = QtCore.QTimer(self, interval=500)
        self.watch.timeout.connect(self.show_title)
        self.watch.start()

    def tube_page(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        top = spoiler(v, "Tubes, color and texture")
        self.tlist = W.QListWidget(); self.tlist.setMaximumHeight(90); top.addWidget(self.tlist)
        for items in ((("Add", lambda: self.add_tube()), ("Duplicate", self.copy_tube),
                       ("Remove", self.remove_tube)),
                      (("Color", self.tube_color), ("Texture", self.tube_texture),
                       ("No texture", lambda: self.set_tube(texture="")))):
            row = W.QHBoxLayout(); top.addLayout(row)
            for name, fn in items:
                b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        v.addWidget(self.path, 1)
        v.addWidget(W.QLabel("Shift+click a segment: straight/curved."))
        row = W.QHBoxLayout(); v.addLayout(row)
        for name, value in (("All straight", 0), ("All curved", 1)):
            b = W.QPushButton(name)
            b.clicked.connect(lambda _=False, value=value: self.tube_edges(value))
            row.addWidget(b)
        low = spoiler(v, "Shape and size")
        form = W.QFormLayout(); low.addLayout(form)
        self.shape = W.QComboBox()
        self.shape.addItem("Round", "round"); self.shape.addItem("Keyhole", "keyhole")
        self.shape.currentIndexChanged.connect(
            lambda _: self.set_shape(self.shape.currentData()))
        form.addRow("Cross-section", self.shape)
        self.tube_fields = {}
        for key, label, lo, hi in (("diam", "Diameter, mm", 2, 80), ("wall", "Wall, mm", 0.4, 20),
                                   ("stem_w", "Keyhole stem width, mm", 1, 70),
                                   ("stem_l", "Keyhole stem length, mm", 1, 100),
                                   ("rot", "Section rotation, °", -180, 180),
                                   ("bend", "Corner bend radius, mm", 0, 200),
                                   ("repeat", "Texture repeats", 1, 50),
                                   ("pitch", "Thread pitch, mm", 2, 8),
                                   ("tlen", "Thread length, mm", 4, 60),
                                   ("gap", "Clearance of holes, mm", 0, 5)):
            s = self.tube_fields[key] = spin(lo, hi, lo)
            s.valueChanged.connect(lambda x, key=key: self.set_tube(**{key: x}))
            form.addRow(label, s)
        self.thread = W.QComboBox()
        for text, value in (("No thread", "none"), ("At path start", "start"),
                            ("At path end", "end"), ("Both ends", "both")):
            self.thread.addItem(text, value)
        self.thread.currentIndexChanged.connect(
            lambda _: self.set_tube(thread=self.thread.currentData()))
        form.addRow("Screw thread", self.thread)
        self.holes = W.QCheckBox("Holes for other tubes")
        self.holes.toggled.connect(lambda on: self.set_tube(holes=on))
        form.addRow(self.holes)
        self.tlist.currentRowChanged.connect(self.show_tube)
        self.tlist.itemChanged.connect(self.toggle_tube)
        return w

    def current_tube(self):
        i = self.tlist.currentRow()
        return self.tubes[i] if 0 <= i < len(self.tubes) else None

    def add_tube(self, data=None):
        n = self.next_tube
        x = 30*len(self.tubes)
        T = dict(id=f"T{n}", name=f"Tube {n}", color="#b89050", texture="", repeat=1.0,
                 visible=True, shape="round", diam=14.0, wall=2.0, stem_w=7.0, stem_l=8.0, rot=180.0, bend=20.0, thread="none", pitch=3.0, tlen=10.0,
                 holes=False, gap=0.3,
                 pts=[[x, 195], [x, 240], [x+50, 260], [x+110, 235]])
        T.update(data or {})
        T["history"] = []
        T["pts"] = [list(p) if len(p) > 2 else [*p, 1] for p in T["pts"]]
        self.next_tube = max(n, int(T["id"][1:])) + 1
        self.tubes.append(T)
        item = W.QListWidgetItem(T["name"])
        item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
        item.setCheckState(QtCore.Qt.Checked if T["visible"] else QtCore.Qt.Unchecked)
        self.tlist.addItem(item)
        self.target.addItem(T["name"], T["id"])
        self.tlist.setCurrentRow(len(self.tubes)-1)
        self.timer.start()

    def copy_tube(self):
        src = self.current_tube()
        if src:
            n = self.next_tube
            data = {k: v for k, v in src.items() if k != "history"}
            data.update(id=f"T{n}", name=f"Tube {n}", pts=[[p[0]+30, *p[1:]] for p in src["pts"]])
            self.add_tube(data)
            for L in [L for L in self.layers if L["target"] == src["id"]]:
                self.add_layer({**{k: v for k, v in L.items() if not k.startswith("_")},
                                "target": data["id"]})

    def remove_tube(self):
        i = self.tlist.currentRow()
        if i < 0 or len(self.tubes) == 1:
            return
        gone = self.tubes.pop(i)["id"]
        self.target.removeItem(self.target.findData(gone))
        for k in reversed(range(len(self.layers))):
            if self.layers[k]["target"] == gone:
                del self.layers[k]
                self.list.takeItem(k)
        self.tlist.takeItem(i)
        self.show_tube()
        self.show_layer(self.list.currentRow())
        self.timer.start()

    def show_tube(self, *_):
        T = self.current_tube()
        if not T:
            return
        self.path.pts, self.path.history = T["pts"], T["history"]
        self.shape.blockSignals(True)
        self.shape.setCurrentIndex(self.shape.findData(T["shape"]))
        self.shape.blockSignals(False)
        for widget, setter, value in ((self.thread, self.thread.setCurrentIndex,
                                       self.thread.findData(T["thread"])),
                                      (self.holes, self.holes.setChecked, T["holes"])):
            widget.blockSignals(True); setter(value); widget.blockSignals(False)
        self.thread.setEnabled(T["shape"] == "round")
        for key, s in self.tube_fields.items():
            s.blockSignals(True); s.setValue(T[key]); s.blockSignals(False)
            if key.startswith("stem"):
                s.setEnabled(T["shape"] == "keyhole")
        self.timer.start()

    def set_tube(self, **change):
        if self.current_tube():
            self.current_tube().update(change)
            self.show_tube()

    def set_shape(self, shape):
        T = self.current_tube()
        if T:
            turned = shape == "keyhole" and T["rot"] == 0
            self.set_tube(shape=shape, **({"rot": 180.0} if turned else {}))

    def tube_edges(self, value):
        T = self.current_tube()
        if T and not Editor.locked:
            T["history"].append(([list(p) for p in T["pts"]], list(self.path.axis)))
            for p in T["pts"]:
                p[2] = value
            self.edited()

    def toggle_tube(self, item):
        self.tubes[self.tlist.row(item)]["visible"] = item.checkState() == QtCore.Qt.Checked
        self.timer.start()

    def tube_color(self):
        c = W.QColorDialog.getColor(QtGui.QColor(self.current_tube()["color"]), self)
        if c.isValid():
            self.set_tube(color=c.name(), texture="")

    def tube_texture(self):
        f, _ = W.QFileDialog.getOpenFileName(self, "Texture", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if f:
            self.set_tube(texture=f)

    def tube_spec(self, T):
        return {k: T[k] for k in TUBE_SHAPE_KEYS}

    def set_lock(self, on):
        Editor.locked = on
        for field in self.axis_fields:
            field.setEnabled(not on)
        for e in self.editors():
            e.update()

    def set_sizes(self, on):
        Editor.show_sizes = on
        for e in self.editors():
            e.update()

    def set_big(self, on):
        w = self.split.width()
        self.split.setSizes([int(w*0.75), int(w*0.25)] if on else [400, w-400])

    def editors(self):
        return self.body, self.path

    def fit_views(self):
        for e in self.editors():
            e.k = None
            e.update()

    def tool(self, name):
        if not Editor.bp:
            return
        for e in self.editors():
            e.tool = name
            e.update()

    def set_opacity(self, value):
        if Editor.bp:
            Editor.bp["opacity"] = value/100
            for e in self.editors():
                e.update()

    def load_blueprint(self, data):
        pm = QtGui.QPixmap(data["path"])
        if pm.isNull():
            W.QMessageBox.warning(self, "Blueprint", "Cannot read " + data["path"])
            return
        Editor.bp.clear()
        Editor.bp.update(data, pm=pm)

    def pick_blueprint(self):
        f, _ = W.QFileDialog.getOpenFileName(self, "Blueprint", "", "Images (*.png *.jpg *.jpeg *.bmp *.tif)")
        pm = QtGui.QPixmap(f) if f else QtGui.QPixmap()
        if pm.isNull():
            return
        h, ok = W.QInputDialog.getDouble(
            self, "Scale", "Height of the whole image in mm\n(Cancel to calibrate later)", 300, 1, 1e5, 1)
        s = (h if ok else 300)/pm.height()
        self.load_blueprint(dict(path=f, s=s, x=-pm.width()*s/2, z=pm.height()*s,
                                 opacity=self.opacity.value()/100))
        self.fit_views()

    def remove_blueprint(self):
        Editor.bp.clear()
        for e in self.editors():
            e.tool = None
            e.update()

    def body_page(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        self.blist = W.QListWidget(); self.blist.setMaximumHeight(90)
        def buttons(items, into=v):
            row = W.QHBoxLayout(); into.addLayout(row)
            for name, fn in items:
                b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        top = spoiler(v, "Bodies, color and texture")
        top.addWidget(self.blist)
        buttons((("Add", lambda: self.add_body()), ("Duplicate", self.copy_body),
                 ("Remove", self.remove_body)), top)
        buttons((("Color", self.pick_color), ("Texture", self.pick_texture),
                 ("No texture", lambda: self.set_body(texture=""))), top)
        self.move = W.QPushButton("Move body tool (drag anywhere)")
        self.move.setCheckable(True)
        self.move.toggled.connect(self.set_move)
        v.addWidget(self.move)
        v.addWidget(self.body, 1)
        v.addWidget(W.QLabel("Shift+click edge: straight/curved. Ctrl+drag: move body."))
        self.hole = W.QCheckBox("Holes for tubes")
        self.gap = spin(0, 5, 0.3, 0.1)
        row = W.QHBoxLayout(); top.addLayout(row)
        for widget in (self.hole, W.QLabel("Clearance, mm"), self.gap):
            row.addWidget(widget)
        self.hole.toggled.connect(lambda on: self.set_body(hole=on))
        self.gap.valueChanged.connect(lambda x: self.set_body(gap=x))
        low = spoiler(v, "Edges, axis and placement")
        buttons((("All straight", lambda: self.all_edges(0)), ("All curved", lambda: self.all_edges(1))), low)
        self.repeat = spin(1, 50, 1)
        form = W.QFormLayout(); low.addLayout(form)
        form.addRow("Texture repeats", self.repeat)
        self.axis_fields = []
        for label, limit in (("Axis X, mm", 5000), ("Axis Z, mm", 5000), ("Axis rotation, °", 180)):
            s = spin(-limit, limit, 0)
            s.valueChanged.connect(lambda value, k=len(self.axis_fields): self.set_axis(k, value))
            self.axis_fields.append(s)
            form.addRow(label, s)
        self.blist.itemChanged.connect(self.toggle_body)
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
                 axis=[0.0, 0.0, 0.0], hole=False, gap=0.3,
                 pts=[[r, h, 0] for r, h in ((60, z), (80, z+40), (77, z+40), (57, z))])
        B.update(data or {})
        B["history"] = []
        if len(B["axis"]) < 3:  # project from the previous version
            B["axis"] = [B["axis"][0], 0.0, 0.0]
        self.next_id = max(n, B["id"]) + 1
        self.bodies.append(B)
        item = W.QListWidgetItem(B["name"])
        item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
        item.setCheckState(QtCore.Qt.Checked if B["visible"] else QtCore.Qt.Unchecked)
        self.blist.addItem(item)
        self.target.addItem(B["name"], B["id"])
        self.blist.setCurrentRow(len(self.bodies)-1)
        self.timer.start()

    def copy_body(self):
        src = self.current()
        if src:
            n = self.next_id
            data = {k: v for k, v in src.items() if k != "history"}
            data.update(id=n, axis=[src["axis"][0], src["axis"][1]+20, src["axis"][2]], name=f"Body {n}", pts=[[r, z+20, c] for r, z, c in src["pts"]])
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
        self.body.pts, self.body.history, self.body.axis = B["pts"], B["history"], B["axis"]
        for widget, setter, key in ((self.repeat, self.repeat.setValue, "repeat"),
                                    (self.hole, self.hole.setChecked, "hole"),
                                    (self.gap, self.gap.setValue, "gap")):
            widget.blockSignals(True); setter(B[key]); widget.blockSignals(False)
        self.timer.start()

    def set_axis(self, index, value):
        B = self.current()
        if B:
            B["history"].append(([list(p) for p in B["pts"]], list(B["axis"])))
            B["axis"][index] = value
            self.edited()

    def toggle_body(self, item):
        """Checkbox in the body list: show or hide that body."""
        self.bodies[self.blist.row(item)]["visible"] = item.checkState() == QtCore.Qt.Checked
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
        if Editor.locked:
            return
        B["history"].append(([list(p) for p in B["pts"]], list(B["axis"])))
        for p in B["pts"]:
            p[2] = value
        self.edited()

    def decor_page(self):
        w = W.QWidget(); v = W.QVBoxLayout(w)
        self.list = W.QListWidget(); v.addWidget(self.list)
        row = W.QHBoxLayout(); v.addLayout(row)
        for name, fn in (("Add layer", self.add_layer), ("Remove", self.remove_layer),
                         ("Load image", self.pick_image)):
            b = W.QPushButton(name); b.clicked.connect(fn); row.addWidget(b)
        form = W.QFormLayout(); v.addLayout(form)
        self.target = W.QComboBox()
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
        if L["target"] == "tube":  # project from an earlier version
            L["target"] = self.tubes[0]["id"]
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

    def parts(self, nu, nv, per_tile, decorate=True, cache=False):
        """(name, geometry, color, texture, repeat, height) for everything visible."""
        def build(name, target, inputs, make):
            layers = [L for L in self.layers if decorate and L["target"] == target]
            if not cache:
                return make(layers)
            self.report(name)
            key = json.dumps([inputs, [({k: v for k, v in L.items() if not k.startswith("_")},
                                        id(L["_img"])) for L in layers]])
            if self.cache.get(name, (None,))[0] != key:  # only what changed is recalculated
                self.cache[name] = key, make(layers)
            return self.cache[name][1]

        out = []
        owners = thread_owners(self.bodies, self.tubes)
        for B in self.bodies:
            if B["visible"]:
                cols = self.around(B["id"], nu, per_tile)
                hole = self.hole_job(B, owners)
                def make(layers, B=B, cols=cols, hole=hole):
                    args, pose = body_job(B, layers, cols, nv)
                    verts = revolve(*args)
                    if not hole:
                        return place(verts, pose), verts[..., 2]
                    whole = closed_mesh(place(verts, pose))
                    mesh = drill(whole, *hole)
                    if mesh is whole:  # no tube passes through this body
                        return place(verts, pose), verts[..., 2]
                    mesh.field_data["corner_uv"] = corner_uv(mesh, pose, B["repeat"])
                    return mesh, None
                geo, height = build(B["name"], B["id"], [B["pts"], B["axis"], cols, nv, hole,
                                    B["repeat"] if hole else 0], make)
                out.append((B["name"], geo, B["color"], B["texture"], B["repeat"], height))
        for T in self.tubes:
            if T["visible"]:
                cols = max(self.around(T["id"], nu//3, per_tile), 32)
                spec = self.tube_spec(T)
                hole = self.tube_hole_job(T, owners)
                def make(layers, spec=spec, cols=cols, hole=hole):
                    verts, along = tube(spec, layers, cols, nv)
                    if not hole:
                        return verts, along
                    return drill(closed_mesh(verts), *hole), None
                geo, along = build(T["name"], T["id"], [spec, cols, nv, hole], make)
                tex = "" if hole else T["texture"]  # a cut tube shows its color only
                out.append((T["name"], geo, T["color"], tex, T["repeat"], along))
        return out

    def cutter(self, T, host, owners):
        """The tube as seen by one part: threaded only at the ends that part owns."""
        ends = [e for e in ("start", "end") if owners.get((T["id"], e)) == host]
        spec = self.tube_spec(T)
        spec["thread"] = "both" if len(ends) == 2 else ends[0] if ends else "none"
        return spec

    def hole_job(self, B, owners):
        if not B["hole"]:
            return None
        return ([(self.cutter(T, B["id"], owners), B["gap"]) for T in self.tubes],)

    def tube_hole_job(self, host, owners):
        others = [(self.cutter(T, host["id"], owners), host["gap"])
                  for T in self.tubes if T is not host]
        return (others,) if host["holes"] and others else None

    def export_size(self, *full):
        k = (self.export_detail.value()/100)**0.5
        return tuple(int(x*k) for x in full)

    def quality(self):
        """(around, along, per decoration tile) for the preview."""
        dragging = any(e.drag is not None or e.move_from is not None or e.axis_drag
                       for e in (self.body, self.path))
        percent = self.edit_detail.value()
        if dragging:
            percent = min(percent, 15)
        k = (percent/100)**0.5  # triangles grow with the square of the resolution
        if self.shape_only.isChecked():
            k = min(k, 1)
            return int(150*k), int(150*k), 0
        return int(480*k), int(300*k), int(80*k)

    def waiting_for_release(self):
        return not self.live.isChecked() and any(
            e.drag is not None or e.move_from is not None or e.axis_drag for e in (self.body, self.path))

    def outlines(self, B):
        """Front view of a body where it sits in the lamp: both halves."""
        args, pose = body_job(B, [], 0, 0)
        c = section(args[0], 200)[0]
        return [place(np.c_[side*c[:, 0], 0*c[:, 0], c[:, 1]], pose)[:, [0, 2]] for side in (1, -1)]

    def sync_editors(self):
        B = self.current()
        if not B:
            return
        for s, value in zip(self.axis_fields, B["axis"]):
            s.blockSignals(True); s.setValue(value); s.blockSignals(False)
        body, path = [], []
        for o in self.bodies:
            if not o["visible"]:
                continue
            shapes = self.outlines(o)
            path += [("#8a93a3", False, True, s) for s in shapes]
            d = axis_vectors(o["axis"][2])[0]
            path.append(("#a05050", True, False, [np.array(o["axis"][:2]) + k*d for k in (-20, 120)]))
            if o is not B:
                body += [("#707886", False, True, s) for s in shapes]
            else:  # both halves of the current solid
                body += [("#a05050", True, True, s) for s in shapes]
        for T in self.tubes:
            if not T["visible"]:
                continue
            c = spline(T["pts"], 200, T["bend"])
            n, across = normals(c), ring2d(T, 0, 96)[:, 0]
            sides = [c + n*across.max(), c + n*across.min()]
            body += [(T["color"], False, False, s) for s in sides]
            path += [(T["color"], T is self.current_tube(), False, s) for s in sides]
        self.body.overlays, self.path.overlays = body, path
        shapes = [s for o in self.bodies if o["visible"] for s in self.outlines(o)]
        for T in self.tubes:
            if T["visible"]:
                c = spline(T["pts"], 200, T["bend"])
                n, across = normals(c), ring2d(T, 0, 96)[:, 0]
                shapes += [c + n*across.max(), c + n*across.min()]
        everything = np.vstack(shapes) if shapes else None
        named = [(T["name"], [spline(T["pts"], 200, T["bend"])], T["diam"]/2)
                 for T in self.tubes if T["visible"]]
        named += [(o["name"], self.outlines(o), None) for o in self.bodies if o["visible"]]
        self.body.named = self.path.named = named
        self.path.bend = self.current_tube()["bend"] if self.current_tube() else 0
        self.body.lamp = self.path.lamp = (
            None if everything is None else (everything.min(0), everything.max(0)))
        self.body.bands = [(L["start"], L["end"]) for L in self.layers if L["target"] == B["id"]]
        for e in self.editors():
            e.update()

    def edited(self):
        """A polygon or path changed in an editor."""
        self.sync_editors()
        if self.manual.isChecked():
            self.apply.setEnabled(True)
        else:
            self.timer.start()

    def apply_now(self):
        self.timer.stop()
        self.rebuild()

    def rebuild(self):
        self.sync_editors()
        if self.waiting_for_release():
            return  # releasing the mouse triggers another rebuild
        if self.worker:  # one job at a time: stop it early and start again afterwards
            self.pending = self.worker.cancelled = True
            return
        shape = self.shape_only.isChecked()
        self.worker = PreviewJob(self, self.quality(), shape)
        self.apply.setEnabled(False)
        self.started = time.monotonic()
        self.worker.start()
        self.poll.start()
        if self.first:
            self.busy_message(True)

    def check_job(self):
        job = self.worker
        if job.is_alive():
            if time.monotonic() - self.started > 0.4:  # only for long operations
                self.progress.setRange(0, job.total if job.total > 1 else 0)
                self.progress.setValue(job.done)
                self.progress.setFormat(f"Calculating {job.current}…")
                self.progress.show()
                self.busy_message(True)
                self.statusBar().showMessage(f"Calculating {job.current}…")
            return
        self.poll.stop()
        self.worker = None
        self.progress.hide()
        self.statusBar().clearMessage()
        self.busy_message(False)
        if job.error:
            self.statusBar().showMessage("Preview failed: " + job.error)
            self.apply.setEnabled(True)
        elif not job.cancelled:
            self.show_result(job.result)
        if self.pending:
            self.pending = False
            self.rebuild()

    def busy_message(self, on):
        """Note in the 3D view while the lamp is being calculated."""
        if on == self.busy:
            return
        self.busy = on
        if on:
            self.view.add_text("Calculating the lamp, please wait…", name="busy",
                               position="upper_left", font_size=12, color="firebrick")
        else:
            self.view.remove_actor("busy")

    def show_result(self, result):
        for name, (sign, mesh, options) in result.items():
            if mesh is not None:
                self.view.add_mesh(mesh, name=name, reset_camera=False, **options)
        for name in set(self.shown) - set(result):
            self.view.remove_actor(name)
        self.shown = {name: item[0] for name, item in result.items()}
        for name, (_, mesh, _) in result.items():
            if mesh is not None:
                self.triangles[name] = mesh.n_cells
        total = sum(self.triangles[name] for name in result)
        self.count.setText(f"Preview: {total:,} triangles")
        if self.first:
            self.view.reset_camera(); self.view.view_isometric(); self.first = False

    def export(self):
        f, kind = W.QFileDialog.getSaveFileName(
            self, "Export", "lamp.stl", "STL, one file per part (*.stl);;OBJ with colors (*.obj)")
        if not f:
            return
        if kind.startswith("OBJ"):
            write_obj(Path(f).with_suffix(".obj"), self.parts(*self.export_size(480, 350, 96)))
            return
        tolerance, ok = W.QInputDialog.getDouble(
            self, "Simplify mesh", "Allowed surface deviation, mm (0 = full detail)",
            0.02, 0, 1, 3)
        if not ok:
            return
        owners = thread_owners(self.bodies, self.tubes)
        wide, long, tile = self.export_size(900, 600, 128)
        parts = [(B["name"], "body",
                  (*body_job(B, self.layers, self.around(B["id"], wide, tile), long), self.hole_job(B, owners)))
                 for B in self.bodies if B["visible"]]
        parts += [(T["name"], "tube", ((self.tube_spec(T), self.layers,
                                        max(self.around(T["id"], wide//3, tile), 32), long),
                                       self.tube_hole_job(T, owners)))
                  for T in self.tubes if T["visible"]]
        self.run_export(parts, str(Path(f).with_suffix("")), tolerance)

    def run_export(self, parts, base, tolerance):
        context = multiprocessing.get_context("spawn")
        messages = context.Queue()
        worker = context.Process(target=export_worker, args=(parts, base, tolerance, messages),
                                 daemon=True)
        bar = W.QProgressDialog("Starting…", "Cancel", 0, 100, self)
        bar.setWindowTitle("Export STL")
        bar.setWindowModality(QtCore.Qt.WindowModal)
        bar.setMinimumDuration(0)
        bar.setMinimumWidth(360)
        bar.setAutoClose(False)
        bar.setAutoReset(False)
        bar.show()
        worker.start()
        kind, text = "cancel", ""
        while not bar.wasCanceled():
            W.QApplication.processEvents()
            alive = worker.is_alive()  # check before reading, to not miss the last message
            try:
                kind, value, text = messages.get(timeout=0.05)
            except queue.Empty:
                if not alive:
                    kind, text = "error", "The export process stopped unexpectedly."
                    break
                continue
            if kind != "progress":
                break
            bar.setValue(value)
            bar.setLabelText(text)
        if bar.wasCanceled():
            kind = "cancel"
            worker.terminate()
        worker.join()
        bar.close()
        if kind == "done":
            W.QMessageBox.information(self, "Exported", text)
        elif kind == "error":
            W.QMessageBox.warning(self, "Export failed", text)

    def project_data(self):
        return dict(
            blueprint={k: v for k, v in Editor.bp.items() if k != "pm"},
            bodies=[{k: v for k, v in B.items() if k != "history"} for B in self.bodies],
            tubes=[{k: v for k, v in T.items() if k != "history"} for T in self.tubes],
            layers=[{k: v for k, v in L.items() if not k.startswith("_")} for L in self.layers])

    def mark_saved(self):
        self.saved = json.dumps(self.project_data())
        self.show_title()

    def changed(self):
        return json.dumps(self.project_data()) != self.saved

    def show_title(self):
        name = Path(self.file).name if self.file else "untitled"
        self.setWindowTitle(f"Lamp designer - {name}{' *' if self.changed() else ''}")

    def save(self):
        """Returns True if the project was written."""
        if not self.file:
            return self.save_as()
        try:
            with open(self.file, "w") as out:
                json.dump(self.project_data(), out, indent=1)
        except OSError as error:
            W.QMessageBox.warning(self, "Save failed", str(error))
            return False
        self.settings.setValue("last", self.file)
        self.mark_saved()
        return True

    def save_as(self):
        f, _ = W.QFileDialog.getSaveFileName(self, "Save", self.file or "lamp.json", "JSON (*.json)")
        if not f:
            return False
        previous, self.file = self.file, f
        if self.save():
            return True
        self.file = previous
        return False

    def may_discard(self):
        """Ask before unsaved changes are lost."""
        if not self.changed():
            return True
        box = W.QMessageBox
        answer = box.question(self, "Unsaved changes", "Save changes to the lamp?",
                              box.Save | box.Discard | box.Cancel, box.Save)
        if answer == box.Save:
            return self.save()
        return answer == box.Discard

    def closeEvent(self, event):
        if self.may_discard():
            event.accept()
        else:
            event.ignore()

    def open(self):
        if not self.may_discard():
            return
        f, _ = W.QFileDialog.getOpenFileName(self, "Load", "", "JSON (*.json)")
        if f:
            self.load_project(f)

    def load_project(self, f):
        try:
            if self.load(f):
                self.file = f
                self.mark_saved()
        except (OSError, ValueError, KeyError, TypeError) as error:
            W.QMessageBox.warning(self, "Cannot load project", f"{f}\n{error}")

    def load_last(self):
        last = self.settings.value("last", "")
        if last and Path(last).is_file():
            self.load_project(last)

    def load(self, f):
        with open(f) as src:
            d = json.load(src)
        if "bodies" not in d:
            W.QMessageBox.warning(self, "Old project", "This file is from an earlier version.")
            return
        self.layers.clear(); self.list.clear()
        self.bodies.clear(); self.blist.clear()
        self.target.clear()
        self.tubes.clear(); self.tlist.clear()
        if any(T.get("holed") for T in d.get("tubes", [])):
            for B in d["bodies"]:
                B.setdefault("hole", True)
        for B in d["bodies"]:
            self.add_body(B)
        for T in d.get("tubes") or [dict(id="T1", name="Tube 1", pts=d["path"],
                                         diam=d["diam"], wall=d["twall"])]:
            self.add_tube({k: v for k, v in T.items() if k != "holed"})
        for L in d["layers"]:
            self.add_layer(L)
        Editor.bp.clear()
        if d.get("blueprint"):
            self.opacity.setValue(round(d["blueprint"]["opacity"]*100))
            self.load_blueprint(d["blueprint"])
        self.fit_views()
        return True


if __name__ == "__main__":
    qt = W.QApplication(sys.argv)
    win = App(); win.resize(1100, 650); win.showMaximized()
    sys.exit(qt.exec())
