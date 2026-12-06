from __future__ import annotations

import html
import os
import shutil
import tempfile
from dataclasses import dataclass, field


class RenderError(Exception):
    pass


def graphviz_available() -> bool:
    if shutil.which("dot") is None:
        return False
    try:
        import graphviz  # noqa: F401
        return True
    except Exception:  # noqa: BLE001
        return False


def choose_engine(pref: str = "auto") -> str:
    if pref == "graphviz":
        if not graphviz_available():
            raise RenderError("Graphviz (program 'dot') tidak ditemukan. Pasang Graphviz atau pilih mesin 'Bawaan'.")
        return "graphviz"
    if pref == "native":
        return "native"
    return "graphviz" if graphviz_available() else "native"


# --------------------------------------------------------------------------
# Graphviz via PM4Py
# --------------------------------------------------------------------------
def render_graphviz(net, im, fm, path: str, fmt: str = "png", dpi: int = 130) -> str:
    """Tulis gambar ke `path` memakai visualizer Petri net PM4Py. fmt: png | svg."""
    from pm4py.visualization.petri_net import visualizer as pn_visualizer
    try:
        gviz = pn_visualizer.apply(net, im, fm, parameters={"format": fmt})
        if fmt == "png":
            gviz.graph_attr["dpi"] = str(dpi)
        pn_visualizer.save(gviz, path)
    except Exception as e:  # noqa: BLE001
        raise RenderError(f"Render Graphviz gagal: {type(e).__name__}: {e}") from e
    return path


# --------------------------------------------------------------------------
# Tata letak bawaan
# --------------------------------------------------------------------------
@dataclass
class Layout:
    prims: list = field(default_factory=list)
    width: float = 0.0
    height: float = 0.0


PLACE_R = 14
TRANS_H = 30
GAP_X = 84
GAP_Y = 40
PAD = 30


def _label(t) -> str | None:
    return None if t.label is None else str(t.label)


def _tw(t) -> float:
    lab = _label(t)
    return 16 if lab is None else max(54, 7.0 * len(lab) + 18)


def _border(kind, cx, cy, w, h, tx, ty):
    """Titik pada tepi node (lingkaran / persegi) searah menuju (tx, ty)."""
    dx, dy = tx - cx, ty - cy
    d = (dx * dx + dy * dy) ** 0.5 or 1.0
    if kind == "p":
        return cx + dx / d * PLACE_R, cy + dy / d * PLACE_R
    sx = (w / 2) / abs(dx) if dx else float("inf")
    sy = (h / 2) / abs(dy) if dy else float("inf")
    s = min(sx, sy)
    return cx + dx * s, cy + dy * s


def compute_layout(net, im, fm) -> Layout:
    nodes = list(net.places) + list(net.transitions)
    if not nodes:
        raise RenderError("Petri net kosong.")
    idx = {n: i for i, n in enumerate(nodes)}
    n = len(nodes)
    succ = [[] for _ in range(n)]
    pred = [[] for _ in range(n)]
    edges = []
    for a in net.arcs:
        u, v = idx[a.source], idx[a.target]
        succ[u].append(v)
        pred[v].append(u)
        edges.append((u, v))

    # --- pisahkan back edge (siklus) lewat DFS iteratif dari place awal ---
    starts = [idx[p] for p in im] or [i for i in range(n) if not pred[i]]
    state = [0] * n
    back = set()
    for s in starts + list(range(n)):
        if state[s]:
            continue
        stack = [(s, iter(succ[s]))]
        state[s] = 1
        while stack:
            u, it = stack[-1]
            for v in it:
                if state[v] == 1:
                    back.add((u, v))
                elif state[v] == 0:
                    state[v] = 1
                    stack.append((v, iter(succ[v])))
                    break
            else:
                state[u] = 2
                stack.pop()
    dag_succ = [[v for v in succ[u] if (u, v) not in back] for u in range(n)]
    dag_pred = [[] for _ in range(n)]
    for u in range(n):
        for v in dag_succ[u]:
            dag_pred[v].append(u)

    # --- layering: path terpanjang ---
    indeg = [len(dag_pred[i]) for i in range(n)]
    layer = [0] * n
    queue = [i for i in range(n) if indeg[i] == 0]
    while queue:
        u = queue.pop()
        for v in dag_succ[u]:
            layer[v] = max(layer[v], layer[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)
    nl = max(layer) + 1
    layers = [[] for _ in range(nl)]
    for i in sorted(range(n), key=lambda k: (layer[k], str(getattr(nodes[k], "label", None) or nodes[k].name))):
        layers[layer[i]].append(i)

    # --- urutan vertikal: sapuan barisentris ---
    pos = {}
    for L in layers:
        for r, i in enumerate(L):
            pos[i] = float(r)
    for it in range(8):
        rng = range(1, nl) if it % 2 == 0 else range(nl - 2, -1, -1)
        for li in rng:
            nb = dag_pred if it % 2 == 0 else dag_succ

            def bary(i, nb=nb):
                ns = nb[i]
                return sum(pos[j] for j in ns) / len(ns) if ns else pos[i]
            layers[li].sort(key=bary)
            for r, i in enumerate(layers[li]):
                pos[i] = float(r)

    # --- koordinat ---
    def nw(i):
        return 2 * PLACE_R if i < len(net.places) else _tw(nodes[i])

    def nh(i):
        return 2 * PLACE_R if i < len(net.places) else TRANS_H

    col_w = [max((nw(i) for i in L), default=0) for L in layers]
    col_h = [sum(nh(i) for i in L) + GAP_Y * (len(L) - 1) for L in layers]
    H = max(col_h) if col_h else 0
    cx, cy = {}, {}
    x = PAD
    for li, L in enumerate(layers):
        xc = x + col_w[li] / 2
        y = PAD + (H - col_h[li]) / 2
        for i in L:
            cx[i] = xc
            cy[i] = y + nh(i) / 2
            y += nh(i) + GAP_Y
        x += col_w[li] + GAP_X
    W = x - GAP_X + PAD
    Ht = H + 2 * PAD + 12

    # --- primitif ---
    lay = Layout(width=W, height=Ht)
    P = lay.prims
    for (u, v) in edges:
        ku = "p" if u < len(net.places) else "t"
        kv = "p" if v < len(net.places) else "t"
        p1 = _border(ku, cx[u], cy[u], nw(u), nh(u), cx[v], cy[v])
        p2 = _border(kv, cx[v], cy[v], nw(v), nh(v), cx[u], cy[u])
        P.append({"t": "line", "pts": [p1, p2], "arrow": True, "dash": (u, v) in back,
                  "color": "#c0392b" if (u, v) in back else "#555555"})
    init = set(im.keys())
    final = set(fm.keys())
    for i, pl in enumerate(net.places):
        is_i, is_f = pl in init, pl in final
        P.append({"t": "circle", "cx": cx[i], "cy": cy[i], "r": PLACE_R,
                  "fill": "#e8f4ea" if is_i else ("#fdecea" if is_f else "#ffffff"),
                  "outline": "#1e7e34" if is_i else ("#b02a37" if is_f else "#444444"),
                  "width": 2.5 if (is_i or is_f) else 1.4})
        if is_i:
            P.append({"t": "circle", "cx": cx[i], "cy": cy[i], "r": 5, "fill": "#000000", "outline": "#000000", "width": 1})
            P.append({"t": "text", "x": cx[i], "y": cy[i] + PLACE_R + 11, "text": "start", "size": 9, "color": "#1e7e34"})
        if is_f:
            P.append({"t": "rect", "x": cx[i] - 5, "y": cy[i] - 5, "w": 10, "h": 10, "fill": "#b02a37", "outline": "#b02a37"})
            P.append({"t": "text", "x": cx[i], "y": cy[i] + PLACE_R + 11, "text": "end", "size": 9, "color": "#b02a37"})
    off = len(net.places)
    for j, t in enumerate(net.transitions):
        i = off + j
        lab = _label(t)
        w = nw(i)
        if lab is None:
            P.append({"t": "rect", "x": cx[i] - w / 2, "y": cy[i] - TRANS_H / 2, "w": w, "h": TRANS_H,
                      "fill": "#222222", "outline": "#222222"})
        else:
            P.append({"t": "rect", "x": cx[i] - w / 2, "y": cy[i] - TRANS_H / 2, "w": w, "h": TRANS_H,
                      "fill": "#dbe9fb", "outline": "#2c5d9b"})
            P.append({"t": "text", "x": cx[i], "y": cy[i] + 4, "text": lab, "size": 10, "color": "#111111"})
    return lay


# --------------------------------------------------------------------------
# Backend: SVG & PNG (Pillow); Canvas digambar langsung oleh viewer Tk
# --------------------------------------------------------------------------
def layout_to_svg(lay: Layout) -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{lay.width:.0f}" height="{lay.height:.0f}" '
           f'viewBox="0 0 {lay.width:.0f} {lay.height:.0f}" font-family="Arial, sans-serif">',
           '<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">'
           '<path d="M0,0 L10,5 L0,10 z" fill="#555"/></marker></defs>',
           '<rect width="100%" height="100%" fill="white"/>']
    for p in lay.prims:
        t = p["t"]
        if t == "line":
            (x1, y1), (x2, y2) = p["pts"]
            dash = ' stroke-dasharray="5,3"' if p["dash"] else ""
            out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{p["color"]}" '
                       f'stroke-width="1.3"{dash} marker-end="url(#ar)"/>')
        elif t == "circle":
            out.append(f'<circle cx="{p["cx"]:.1f}" cy="{p["cy"]:.1f}" r="{p["r"]}" fill="{p["fill"]}" '
                       f'stroke="{p["outline"]}" stroke-width="{p["width"]}"/>')
        elif t == "rect":
            out.append(f'<rect x="{p["x"]:.1f}" y="{p["y"]:.1f}" width="{p["w"]:.1f}" height="{p["h"]:.1f}" '
                       f'fill="{p["fill"]}" stroke="{p["outline"]}"/>')
        elif t == "text":
            out.append(f'<text x="{p["x"]:.1f}" y="{p["y"]:.1f}" font-size="{p["size"]}" fill="{p["color"]}" '
                       f'text-anchor="middle">{html.escape(p["text"])}</text>')
    out.append("</svg>")
    return "\n".join(out)


def layout_to_png(lay: Layout, path: str, scale: float = 2.0):
    import math

    from PIL import Image, ImageDraw, ImageFont
    S = scale
    img = Image.new("RGB", (int(lay.width * S) + 1, int(lay.height * S) + 1), "white")
    dr = ImageDraw.Draw(img)
    fonts = {}

    def font(sz):
        if sz not in fonts:
            try:
                fonts[sz] = ImageFont.truetype("DejaVuSans.ttf", int(sz * S))
            except Exception:  # noqa: BLE001
                fonts[sz] = ImageFont.load_default()
        return fonts[sz]
    for p in lay.prims:
        t = p["t"]
        if t == "line":
            (x1, y1), (x2, y2) = p["pts"]
            x1, y1, x2, y2 = x1 * S, y1 * S, x2 * S, y2 * S
            if p["dash"]:
                L = math.hypot(x2 - x1, y2 - y1) or 1
                n = int(L // (8 * S)) + 1
                for k in range(n):
                    a, b = k / n, min((k + 0.6) / n, 1)
                    dr.line([(x1 + (x2 - x1) * a, y1 + (y2 - y1) * a), (x1 + (x2 - x1) * b, y1 + (y2 - y1) * b)],
                            fill=p["color"], width=max(1, int(1.3 * S)))
            else:
                dr.line([(x1, y1), (x2, y2)], fill=p["color"], width=max(1, int(1.3 * S)))
            ang = math.atan2(y2 - y1, x2 - x1)
            a = 9 * S
            dr.polygon([(x2, y2), (x2 - a * math.cos(ang - 0.4), y2 - a * math.sin(ang - 0.4)),
                        (x2 - a * math.cos(ang + 0.4), y2 - a * math.sin(ang + 0.4))], fill=p["color"])
        elif t == "circle":
            r = p["r"] * S
            dr.ellipse([p["cx"] * S - r, p["cy"] * S - r, p["cx"] * S + r, p["cy"] * S + r],
                       fill=p["fill"], outline=p["outline"], width=max(1, int(p["width"] * S / 1.5)))
        elif t == "rect":
            dr.rectangle([p["x"] * S, p["y"] * S, (p["x"] + p["w"]) * S, (p["y"] + p["h"]) * S],
                         fill=p["fill"], outline=p["outline"])
        elif t == "text":
            f = font(p["size"])
            try:
                dr.text((p["x"] * S, p["y"] * S), p["text"], fill=p["color"], font=f, anchor="ms")
            except Exception:  # noqa: BLE001
                dr.text((p["x"] * S - 3 * len(p["text"]) * S, p["y"] * S - 8 * S), p["text"], fill=p["color"], font=f)
    img.save(path)


# --------------------------------------------------------------------------
# API tingkat tinggi
# --------------------------------------------------------------------------
def export_image(net, im, fm, path: str, engine: str = "auto") -> str:
    """Ekspor model ke PNG/SVG (menurut ekstensi `path`). Kembalikan mesin yang dipakai."""
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    if ext not in ("png", "svg"):
        raise RenderError("Format ekspor harus .png atau .svg")
    eng = choose_engine(engine)
    if eng == "graphviz":
        try:
            render_graphviz(net, im, fm, path, ext)
            return "graphviz"
        except RenderError:
            if engine == "graphviz":
                raise
            eng = "native"
    lay = compute_layout(net, im, fm)
    if ext == "svg":
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(layout_to_svg(lay))
    else:
        layout_to_png(lay, path)
    return "native"


def prepare_view(net, im, fm, engine: str = "auto") -> dict:
    """Siapkan tampilan untuk viewer: {'engine': 'graphviz', 'png': path} atau {'engine':'native','layout': Layout}."""
    eng = choose_engine(engine)
    note = ""
    if eng == "graphviz":
        try:
            fd, path = tempfile.mkstemp(suffix=".png", prefix="pmtool_net_")
            os.close(fd)
            render_graphviz(net, im, fm, path, "png")
            return {"engine": "graphviz", "png": path, "note": note}
        except RenderError as e:
            if engine == "graphviz":
                raise
            note = f"{e} — memakai renderer bawaan."
    return {"engine": "native", "layout": compute_layout(net, im, fm), "note": note}
