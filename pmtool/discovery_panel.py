from __future__ import annotations

import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

from . import discovery as dv
from . import export as exp
from . import petri_render as pr
from .eventlog import fmt_int, fmt_num
from .petri_view import PetriViewer

RENDER_CHOICES = {"Otomatis": "auto", "Graphviz (PM4Py)": "graphviz", "Bawaan (tanpa Graphviz)": "native"}
LIFECYCLE_CHOICES = {"Semua event": "all", "Hanya lifecycle = complete": "complete"}


class DiscoveryPanel:
    def __init__(self, app, parent: ttk.Frame):
        self.app = app
        self.current: dv.DiscoveryResult | None = None
        self.metrics: list | None = None
        self.history: list = []
        self._hist_idx: dict = {}
        self.btns: list = []

        pw = ttk.PanedWindow(parent, orient="vertical")
        pw.pack(fill="both", expand=True)
        top = ttk.PanedWindow(pw, orient="horizontal")
        pw.add(top, weight=3)
        self._build_controls(top)
        self.viewer = PetriViewer(top)
        top.add(self.viewer, weight=4)
        self._build_bottom(pw)

    # ------------------------------------------------------------------ UI
    def _build_controls(self, top):
        c = ttk.LabelFrame(top, text="Discovery (satu model pada satu waktu)", padding=8)
        top.add(c, weight=0)
        r = 0

        def row(label, widget):
            nonlocal r
            ttk.Label(c, text=label).grid(row=r, column=0, sticky="w", pady=2)
            widget.grid(row=r, column=1, sticky="ew", pady=2, padx=(6, 0))
            r += 1

        self.v_algo = tk.StringVar(value=dv.ALGORITHMS["alpha"]["label"])
        cb = ttk.Combobox(c, textvariable=self.v_algo, state="readonly", width=20,
                          values=[v["label"] for v in dv.ALGORITHMS.values()])
        cb.bind("<<ComboboxSelected>>", lambda e: self._algo_changed())
        row("Algoritma:", cb)
        self.v_noise = tk.StringVar(value="0.0")
        self.e_noise = ttk.Entry(c, textvariable=self.v_noise, width=8)
        row("noise_threshold:", self.e_noise)
        ttk.Separator(c).grid(row=r, column=0, columnspan=2, sticky="ew", pady=4)
        r += 1
        ttk.Label(c, text="Preprocessing (sama utk semua algoritma)", font=("TkDefaultFont", 9, "bold")).grid(
            row=r, column=0, columnspan=2, sticky="w")
        r += 1
        self.v_life = tk.StringVar(value="Semua event")
        row("Event yang dipakai:", ttk.Combobox(c, textvariable=self.v_life, state="readonly",
                                                values=list(LIFECYCLE_CHOICES), width=24))
        self.v_sub = tk.StringVar(value="")
        row("Subset: maks. case\n(kosong = seluruh log):", ttk.Entry(c, textvariable=self.v_sub, width=10))
        ttk.Separator(c).grid(row=r, column=0, columnspan=2, sticky="ew", pady=4)
        r += 1
        self.v_timeout = tk.StringVar(value=str(dv.DEFAULT_SOUNDNESS_TIMEOUT))
        row("Batas waktu soundness\n(detik; 0 = tanpa batas):", ttk.Spinbox(c, from_=0, to=7200, increment=30,
                                                                              textvariable=self.v_timeout, width=8))
        self.v_render = tk.StringVar(value="Otomatis")
        row("Mesin render:", ttk.Combobox(c, textvariable=self.v_render, state="readonly",
                                          values=list(RENDER_CHOICES), width=24))
        for text, cmd, style in (("▶ Discovery", lambda: self.run_discovery(False), "Accent.TButton"),
                                 ("▶ Evaluasi model (soundness + 4 metrik)", self.run_evaluate, "Accent.TButton"),
                                 ("▶ Discovery + Evaluasi", lambda: self.run_discovery(True), "TButton"),
                                 ("Reset tampilan model", self.reset_model, "TButton")):
            b = ttk.Button(c, text=text, command=cmd, style=style)
            b.grid(row=r, column=0, columnspan=2, sticky="ew", pady=2)
            self.btns.append(b)
            r += 1
        self.lbl_prep = ttk.Label(c, text="", wraplength=250, justify="left", foreground="#333")
        self.lbl_prep.grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.lbl_gv = ttk.Label(c, wraplength=250, justify="left", foreground="#555",
                                text="Graphviz: " + ("terdeteksi ✔" if pr.graphviz_available() else "tidak ditemukan — memakai renderer bawaan"))
        self.lbl_gv.grid(row=r + 1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        c.columnconfigure(1, weight=1)
        self._algo_changed()

    def _build_bottom(self, pw):
        nb = ttk.Notebook(pw)
        pw.add(nb, weight=2)
        # --- metrik ---
        f1 = ttk.Frame(nb, padding=4)
        nb.add(f1, text="Soundness & kualitas model")
        self.lbl_model = ttk.Label(f1, text="Belum ada model.", font=("TkDefaultFont", 10, "bold"), wraplength=1000, justify="left")
        self.lbl_model.pack(anchor="w")
        cols = ("dimensi", "hasil", "status", "waktu", "keterangan", "fungsi")
        self.tv = ttk.Treeview(f1, columns=cols, show="headings", height=6)
        for c, h, w in (("dimensi", "Dimensi", 185), ("hasil", "Hasil", 90), ("status", "Status", 60), ("waktu", "Waktu (dtk)", 80),
                        ("keterangan", "Keterangan / diagnostik / penyebab N/A", 560), ("fungsi", "Fungsi PM4Py", 440)):
            self.tv.heading(c, text=h)
            self.tv.column(c, width=w, anchor="w", stretch=(c == "keterangan"))
        self.tv.tag_configure("na", foreground="#b45309")
        self.tv.tag_configure("ok", foreground="#14532d")
        self.tv.pack(fill="both", expand=True, pady=4)
        self.tv.bind("<<TreeviewSelect>>", self._row_selected)
        self.lbl_detail = ttk.Label(f1, text="", wraplength=1100, justify="left", foreground="#333")
        self.lbl_detail.pack(anchor="w")
        row = ttk.Frame(f1)
        row.pack(fill="x")
        b = ttk.Button(row, text="Ekspor hasil model (CSV)…", command=self.export_model)
        b.pack(side="left")
        self.btns.append(b)
        # --- penjelasan ---
        f2 = ttk.Frame(nb, padding=4)
        nb.add(f2, text="Penjelasan hasil")
        self.txt = tk.Text(f2, wrap="word", height=10, font=("TkDefaultFont", 10), padx=8, pady=6)
        sb = ttk.Scrollbar(f2, command=self.txt.yview)
        self.txt.config(yscrollcommand=sb.set, state="disabled")
        self.txt.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self._set_text(self._definitions_text())
        # --- riwayat ---
        f3 = ttk.Frame(nb, padding=4)
        nb.add(f3, text="Catatan eksekusi")
        from .gui import DataTable  # impor tertunda agar tidak sirkular
        self.hist = DataTable(f3, height=6, searchable=False)
        self.hist.pack(fill="both", expand=True)
        row = ttk.Frame(f3)
        row.pack(fill="x", pady=3)
        for t, cmd in (("Ekspor CSV…", lambda: self.export_history("csv")), ("Ekspor JSON…", lambda: self.export_history("json")),
                       ("Hapus catatan", self.clear_history)):
            ttk.Button(row, text=t, command=cmd).pack(side="left", padx=(0, 6))
        ttk.Label(row, text="Tiap eksekusi mencatat versi PM4Py, parameter, jumlah case/event yang dievaluasi, "
                            "dan waktu discovery (tanpa impor & render).", foreground="#555").pack(side="left")

    # ------------------------------------------------------------------ util
    def _algo_key(self) -> str:
        lab = self.v_algo.get()
        return next(k for k, v in dv.ALGORITHMS.items() if v["label"] == lab)

    def _algo_changed(self):
        self.e_noise.config(state="normal" if self._algo_key() == "inductive" else "disabled")

    def _set_text(self, s: str):
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", s)
        self.txt.config(state="disabled")

    @staticmethod
    def _definitions_text() -> str:
        return ("MAKNA SOUNDNESS DAN EMPAT DIMENSI KUALITAS (dihitung oleh fungsi bawaan PM4Py)\n\n"
                + "\n\n".join(dv.METRIC_MEANING[k] for k in dv.METRIC_ORDER)
                + "\n\nCatatan: nilai fitness/precision/generalization dari PM4Py memakai token-based replay, sehingga dapat berbeda "
                  "dari nilai alignment-based di tool lain (mis. ProM). Setelah model dievaluasi, interpretasi otomatis untuk model "
                  "tersebut ditampilkan di atas definisi ini.")

    def _parse_opts(self) -> dv.PrepOptions:
        sub = self.v_sub.get().strip()
        mc = None
        if sub:
            try:
                mc = int(sub)
            except ValueError:
                raise dv.DiscoveryError("Subset case harus berupa bilangan bulat (atau dikosongkan).")
        return dv.PrepOptions(LIFECYCLE_CHOICES[self.v_life.get()], mc)

    def _parse_timeout(self):
        try:
            t = float(self.v_timeout.get())
        except ValueError:
            raise dv.DiscoveryError("Batas waktu soundness harus berupa angka (detik).")
        if t < 0:
            raise dv.DiscoveryError("Batas waktu soundness tidak boleh negatif.")
        return None if t == 0 else t

    def _params(self) -> dict:
        return {"noise_threshold": self.v_noise.get()} if self._algo_key() == "inductive" else {}

    # ------------------------------------------------------------------ reset
    def reset(self):
        """Dipanggil saat log baru dimuat: bersihkan model & hasil lama agar tidak tampak sebagai hasil baru."""
        self.reset_model()
        self.lbl_prep.config(text="")

    def reset_model(self, message="Belum ada model. Jalankan discovery."):
        self.current = None
        self.metrics = None
        self.viewer.clear(message)
        self.tv.delete(*self.tv.get_children())
        self.lbl_detail.config(text="")
        self.lbl_model.config(text="Belum ada model.")
        self._set_text(self._definitions_text())

    # ------------------------------------------------------------------ aksi
    def run_discovery(self, evaluate: bool):
        app = self.app
        if not app._need_log():
            return
        try:
            opts = self._parse_opts()
            algo = self._algo_key()
            params = dv.validate_params(algo, self._params())
            timeout = self._parse_timeout() if evaluate else None
        except dv.DiscoveryError as e:
            messagebox.showwarning("Parameter tidak valid", str(e))
            return
        pref = RENDER_CHOICES[self.v_render.get()]
        log = app.log
        label = dv.ALGORITHMS[algo]["label"]
        self.reset_model(f"Sedang menjalankan {label}…")        # hasil lama dihapus lebih dulu

        def work():
            prep = dv.prepare_log(log, opts, app.progress)
            dres = dv.discover(prep, algo, params, app.progress)
            try:
                view = pr.prepare_view(dres.net, dres.im, dres.fm, pref)
            except Exception as e:  # noqa: BLE001
                view = {"error": str(e)}
            metrics = dv.evaluate_all(dres, timeout, app.progress) if evaluate else None
            return dres, view, metrics

        def done(out):
            dres, view, metrics = out
            self.current, self.metrics = dres, metrics
            self._show_model(dres, view, pref)
            self._add_history(dres)
            if metrics:
                self._show_metrics(metrics)
                self._update_history(dres, metrics)
            app.set_status(f"{dres.label} selesai ({fmt_num(dres.seconds, 3)} dtk, discovery saja).")

        def failed(e):
            self.reset_model(f"Discovery gagal: {e}")
            self.lbl_model.config(text=f"GAGAL — {e}")
            self._add_failed(label, params, opts, e)

        app.run_async(work, done, f"Discovery {label}…", on_error=failed)

    def run_evaluate(self):
        app = self.app
        if self.current is None:
            messagebox.showinfo("Belum ada model", "Jalankan discovery terlebih dahulu (satu model pada satu waktu).")
            return
        try:
            timeout = self._parse_timeout()
        except dv.DiscoveryError as e:
            messagebox.showwarning("Parameter tidak valid", str(e))
            return
        dres = self.current
        self.metrics = None
        self.tv.delete(*self.tv.get_children())
        self.lbl_detail.config(text="Sedang menghitung metrik…")

        def done(metrics):
            if self.current is not dres:           # model berganti saat menghitung → jangan tampilkan hasil usang
                return
            self.metrics = metrics
            self._show_metrics(metrics)
            self._update_history(dres, metrics)
            app.set_status("Evaluasi model selesai.")

        app.run_async(lambda: dv.evaluate_all(dres, timeout, app.progress), done, "Mengevaluasi model…")

    # ------------------------------------------------------------------ tampilan hasil
    def _show_model(self, dres, view, pref):
        s = dres.stats
        self.lbl_prep.config(text=f"Log diproses: {fmt_int(dres.prep.n_cases)} case, {fmt_int(dres.prep.n_events)} event, "
                                  f"{dres.prep.n_activities} aktivitas — {dres.prep.label}.")
        self.lbl_model.config(
            text=(f"{dres.label} ({dres.params_text}) · {s['places']} place, {s['transitions']} transition "
                  f"({s['silent_transitions']} silent), {s['arcs']} arc · waktu discovery {fmt_num(dres.seconds, 3)} dtk · "
                  f"PM4Py {dres.pm4py_version}" + (" · SUBSET (eksperimen pengganti)" if dres.prep.is_subset else "")))
        if "error" in view:
            self.viewer.clear("Model berhasil dibuat tetapi gagal digambar: " + view["error"])
            self.viewer.model = (dres.net, dres.im, dres.fm)
            self.viewer.engine_pref = "native"
        else:
            self.viewer.show(view, (dres.net, dres.im, dres.fm), pref)

    def _show_metrics(self, metrics):
        self.tv.delete(*self.tv.get_children())
        for m in metrics:
            self.tv.insert("", "end", iid=m.key, tags=("ok" if m.status == "OK" else "na",),
                           values=(m.dimension, m.display_value, m.status, fmt_num(m.seconds, 2),
                                   m.message.replace("\n", " "), m.function))
        self.lbl_detail.config(text="Pilih sebuah baris untuk membaca keterangan lengkap.")
        if self.current:
            self._set_text("\n".join(dv.interpret(self.current, metrics)) + "\n\n" + "—" * 60 + "\n\n" + self._definitions_text())

    def _row_selected(self, _=None):
        sel = self.tv.selection()
        if sel and self.metrics:
            m = next((x for x in self.metrics if x.key == sel[0]), None)
            if m:
                self.lbl_detail.config(text=f"{m.dimension}: {m.display_value}\n{m.function}\n{m.message}")

    # ------------------------------------------------------------------ riwayat
    def _file_name(self):
        return os.path.basename(self.app.log.path) if self.app.log and self.app.log.path else ""

    def _add_history(self, dres):
        rec = dv.run_record(dres)
        rec["file"] = self._file_name()
        rec["status"] = "Discovery OK"
        self.history.append(rec)
        self._hist_idx[dres.run_id] = len(self.history) - 1
        self._refresh_history()

    def _update_history(self, dres, metrics):
        i = self._hist_idx.get(dres.run_id)
        if i is None:
            return
        rec = dv.run_record(dres, metrics)
        rec["file"], rec["status"] = self.history[i].get("file", ""), "Discovery + evaluasi OK"
        self.history[i] = rec
        self._refresh_history()

    def _add_failed(self, label, params, opts, err):
        self.history.append({"run_id": len(self.history) + 1000, "waktu": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                             "algoritma": label, "parameter": ", ".join(f"{k}={v}" for k, v in params.items()) or "default PM4Py",
                             "log": opts.label(), "versi_pm4py": dv.pm4py_version(), "file": self._file_name(),
                             "status": f"GAGAL: {err}"})
        self._refresh_history()

    def _refresh_history(self):
        df = pd.DataFrame(self.history)
        lead = [c for c in ("run_id", "waktu", "file", "algoritma", "parameter", "status", "log", "case_dievaluasi",
                            "event_dievaluasi", "versi_pm4py", "waktu_discovery_detik", "soundness", "fitness",
                            "precision", "generalization", "simplicity") if c in df.columns]
        self.hist.set_data(df[lead + [c for c in df.columns if c not in lead]])

    def clear_history(self):
        self.history.clear()
        self._hist_idx.clear()
        self._refresh_history()

    def export_history(self, fmt):
        if not self.history:
            messagebox.showinfo("Belum ada catatan", "Belum ada eksekusi yang tercatat.")
            return
        p = filedialog.asksaveasfilename(defaultextension=f".{fmt}", initialfile=f"catatan_eksekusi.{fmt}",
                                         filetypes=[(fmt.upper(), f"*.{fmt}")])
        if p:
            (exp.export_runs_csv if fmt == "csv" else exp.export_runs_json)(self.history, p)
            self.app.set_status(f"Tersimpan: {p}")

    def export_model(self):
        if self.current is None or not self.metrics:
            messagebox.showinfo("Belum ada hasil", "Jalankan discovery dan evaluasi model terlebih dahulu.")
            return
        p = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="hasil_model.csv", filetypes=[("CSV", "*.csv")])
        if p:
            exp.export_model_result_csv(self.current, self.metrics, p)
            self.app.set_status(f"Tersimpan: {p}")
