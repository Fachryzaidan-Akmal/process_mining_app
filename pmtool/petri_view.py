from __future__ import annotations

import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from . import petri_render as pr


class PetriViewer(ttk.Frame):
    MIN_Z, MAX_Z = 0.05, 4.0

    def __init__(self, master):
        super().__init__(master)
        self.model = None            # (net, im, fm)
        self.view = None
        self.engine_pref = "auto"
        self.zoom = 1.0
        self._pil = None
        self._photo = None
        self._cache = {}
        self._autofit = True
        self._sr = (0, 0, 1, 1)

        bar = ttk.Frame(self)
        bar.pack(fill="x")
        for text, cmd in (("＋", self.zoom_in), ("－", self.zoom_out), ("Fit", self.fit), ("100%", self.reset_zoom)):
            ttk.Button(bar, text=text, width=5 if len(text) > 1 else 3, command=cmd).pack(side="left", padx=1)
        ttk.Button(bar, text="Simpan PNG…", command=lambda: self.export("png")).pack(side="left", padx=(10, 1))
        ttk.Button(bar, text="Simpan SVG…", command=lambda: self.export("svg")).pack(side="left", padx=1)
        self.lbl = ttk.Label(bar, text="", foreground="#555")
        self.lbl.pack(side="left", padx=10)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True)
        self.cv = tk.Canvas(body, bg="white", highlightthickness=1, highlightbackground="#bbb")
        vs = ttk.Scrollbar(body, orient="vertical", command=self.cv.yview)
        hs = ttk.Scrollbar(body, orient="horizontal", command=self.cv.xview)
        self.cv.configure(xscrollcommand=hs.set, yscrollcommand=vs.set)
        self.cv.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.cv.bind("<ButtonPress-1>", lambda e: self.cv.scan_mark(e.x, e.y))
        self.cv.bind("<B1-Motion>", lambda e: self.cv.scan_dragto(e.x, e.y, gain=1))
        self.cv.bind("<MouseWheel>", self._wheel)
        self.cv.bind("<Button-4>", lambda e: self._zoom_at(1.15, e.x, e.y))
        self.cv.bind("<Button-5>", lambda e: self._zoom_at(1 / 1.15, e.x, e.y))
        self.cv.bind("<Configure>", self._on_configure)
        self._message = "Belum ada model. Jalankan discovery."
        self._center_message()

    # ---------------------------------------------------------------- publik
    def clear(self, message: str = "Belum ada model. Jalankan discovery."):
        self.model = self.view = self._pil = self._photo = None
        self._cache = {}
        self._message = message
        self.lbl.config(text="")
        self.cv.delete("all")
        self._center_message()

    def show(self, view: dict, model: tuple, engine_pref: str = "auto"):
        self.model, self.view, self.engine_pref = model, view, engine_pref
        self._cache = {}
        self._pil = None
        self._autofit = True
        if view["engine"] == "graphviz":
            from PIL import Image
            self._pil = Image.open(view["png"])
            self._pil.load()
        txt = "Mesin render: " + ("Graphviz (PM4Py)" if view["engine"] == "graphviz" else "bawaan (tanpa Graphviz)")
        if view.get("note"):
            txt += " · " + view["note"]
        self.lbl.config(text=txt)
        self.after(50, lambda: self.fit(auto=True))

    def zoom_in(self):
        self._zoom_at(1.25)

    def zoom_out(self):
        self._zoom_at(0.8)

    def reset_zoom(self):
        self._autofit = False
        self.zoom = 1.0
        self._redraw()

    def fit(self, auto=False):
        self._autofit = auto
        w, h = self._content_size()
        if not w:
            return
        cw, ch = max(self.cv.winfo_width(), 50), max(self.cv.winfo_height(), 50)
        self.zoom = max(self.MIN_Z, min(self.MAX_Z, min((cw - 10) / w, (ch - 10) / h, 1.5)))
        self._redraw()

    def export(self, fmt: str):
        if not self.model:
            messagebox.showinfo("Belum ada model", "Jalankan discovery terlebih dahulu.")
            return
        path = filedialog.asksaveasfilename(title=f"Simpan model sebagai {fmt.upper()}", defaultextension=f".{fmt}",
                                            filetypes=[(fmt.upper(), f"*.{fmt}")])
        if not path:
            return
        try:
            used = pr.export_image(*self.model, path, self.engine_pref)
            self.lbl.config(text=f"Tersimpan ({used}): {path}")
        except Exception as e:  # noqa: BLE001
            messagebox.showerror("Gagal menyimpan gambar", str(e))

    # ---------------------------------------------------------------- internal
    def _on_configure(self, _=None):
        self._center_message()
        if self._autofit and self.view is not None:
            self.fit(auto=True)

    def _content_size(self):
        if self.view is None:
            return 0, 0
        if self.view["engine"] == "graphviz":
            return self._pil.size
        lay = self.view["layout"]
        return lay.width, lay.height

    def _center_message(self):
        if self.view is None:
            self.cv.delete("msg")
            self.cv.create_text(self.cv.winfo_width() / 2 or 200, self.cv.winfo_height() / 2 or 100,
                                text=self._message, fill="#777", tags="msg", width=max(200, self.cv.winfo_width() - 40),
                                justify="center")

    def _wheel(self, e):
        self._zoom_at(1.15 if e.delta > 0 else 1 / 1.15, e.x, e.y)

    def _zoom_at(self, factor, x=None, y=None):
        if self.view is None:
            return
        old = self.zoom
        self._autofit = False
        self.zoom = max(self.MIN_Z, min(self.MAX_Z, self.zoom * factor))
        if self.zoom == old:
            return
        if x is None:
            x, y = self.cv.winfo_width() / 2, self.cv.winfo_height() / 2
        cx, cy = self.cv.canvasx(x), self.cv.canvasy(y)
        self._redraw()
        r = self.zoom / old
        self.cv.xview_moveto(max(0, (cx * r - x)) / max(1, self._sr[2]))
        self.cv.yview_moveto(max(0, (cy * r - y)) / max(1, self._sr[3]))

    def _redraw(self):
        if self.view is None:
            return
        cv = self.cv
        cv.delete("all")
        z = self.zoom
        if self.view["engine"] == "graphviz":
            from PIL import Image, ImageTk
            w, h = self._pil.size
            nw, nh = max(1, int(w * z)), max(1, int(h * z))
            key = (nw, nh)
            if key not in self._cache:
                if len(self._cache) > 6:
                    self._cache.clear()
                im = self._pil.resize((nw, nh), Image.LANCZOS if z < 1 else Image.BICUBIC)
                self._cache[key] = ImageTk.PhotoImage(im)
            self._photo = self._cache[key]
            cv.create_image(0, 0, image=self._photo, anchor="nw")
            self._sr = (0, 0, nw, nh)
        else:
            lay = self.view["layout"]
            for p in lay.prims:
                t = p["t"]
                if t == "line":
                    (x1, y1), (x2, y2) = p["pts"]
                    cv.create_line(x1 * z, y1 * z, x2 * z, y2 * z, fill=p["color"], arrow=tk.LAST,
                                   arrowshape=(9 * z + 2, 11 * z + 2, 4 * z + 1), dash=(5, 3) if p["dash"] else None,
                                   width=max(1, 1.3 * z))
                elif t == "circle":
                    cv.create_oval((p["cx"] - p["r"]) * z, (p["cy"] - p["r"]) * z, (p["cx"] + p["r"]) * z,
                                   (p["cy"] + p["r"]) * z, fill=p["fill"], outline=p["outline"], width=max(1, p["width"] * z))
                elif t == "rect":
                    cv.create_rectangle(p["x"] * z, p["y"] * z, (p["x"] + p["w"]) * z, (p["y"] + p["h"]) * z,
                                        fill=p["fill"], outline=p["outline"])
                elif t == "text":
                    cv.create_text(p["x"] * z, p["y"] * z, text=p["text"], fill=p["color"],
                                   font=("TkDefaultFont", max(7, int(round(p["size"] * z)))), anchor="s")
            self._sr = (0, 0, lay.width * z, lay.height * z)
        cv.configure(scrollregion=self._sr)
