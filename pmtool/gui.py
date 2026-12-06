from __future__ import annotations

import datetime as _dt
import math
import os
import queue
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
import pandas as pd

from . import export as exp
from .engine import (AnalysisConfig, AnalysisError, Chapter11Log, EventLog, LogImportError, compare_with_reference,
                     fmt_int, fmt_num)

APP_TITLE = "Process Mining Desktop Tool — Event Log XES (Python + PM4Py)"

DEFINISI = """\
DEFINISI OPERASIONAL YANG DIPAKAI APLIKASI

Case / trace  : satu instance proses, dikelompokkan menurut case ID (case:concept:name).
Event         : catatan kejadian (aktivitas, timestamp, lifecycle, resource).
Activity      : atribut concept:name. Pencocokan nama TIDAK peka huruf besar/kecil
                (soal menulis "W_Assess Potential Fraud", log BPIC17 memakai "W_Assess potential fraud").
Urutan event  : diurutkan menurut timestamp; bila waktu sama, urutan baris di file dipertahankan.
Cycle time    : timestamp event terakhir − timestamp event pertama dalam satu case; mean ditampilkan dalam HARI.
Contains      : case dipilih bila ≥ 1 event dengan aktivitas itu (lifecycle apa pun); case dihitung sekali.
Endpoint      : case dipilih bila event TERAKHIR pada trace adalah aktivitas itu.
Complete      : event dengan lifecycle:transition = "complete" (tanpa membedakan huruf besar/kecil).
                Event tanpa nilai lifecycle (atau log tanpa atribut lifecycle) dianggap complete.
Same resource : ≥ 2 complete occurrence aktivitas target dalam satu case dengan org:resource identik.
                Resource kosong TIDAK dianggap resource yang sama.
Eventually follows : ada posisi i < j pada trace dengan event i = aktivitas pertama dan event j = aktivitas kedua
                (tidak harus bertetangga).
Persentase 11.22 : case yang memenuhi pola / seluruh case pada log aktif × 100%.

Catatan: kelompok successful (O_Accepted) dan unsuccessful (O_Refused) pada 11.7 tidak saling eksklusif.
"""


# ============================================================================
# Widget tabel generik (Treeview + cari + urut + batas baris)
# ============================================================================
class DataTable(ttk.Frame):
    def __init__(self, master, height=8, max_rows=5000, searchable=True, on_select=None, on_open=None,
                 title=None):
        super().__init__(master)
        self.max_rows = max_rows
        self.on_select = on_select
        self.on_open = on_open
        self._df = pd.DataFrame()
        self._view = pd.DataFrame()
        self._blob = None
        self._sort = (None, True)
        self._after = None
        self._rows: dict = {}

        top = ttk.Frame(self)
        top.pack(fill="x")
        if title:
            ttk.Label(top, text=title, font=("TkDefaultFont", 9, "bold")).pack(side="left", padx=(0, 10))
        self.q = tk.StringVar()
        if searchable:
            ttk.Label(top, text="Cari:").pack(side="left")
            e = ttk.Entry(top, textvariable=self.q, width=28)
            e.pack(side="left", padx=4)
            self.q.trace_add("write", self._debounce)
        self.info = ttk.Label(top, foreground="#555")
        self.info.pack(side="left", padx=8)

        body = ttk.Frame(self)
        body.pack(fill="both", expand=True, pady=(3, 0))
        self.tree = ttk.Treeview(body, show="headings", height=height, selectmode="browse")
        vs = ttk.Scrollbar(body, orient="vertical", command=self.tree.yview)
        hs = ttk.Scrollbar(body, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vs.set, xscrollcommand=hs.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vs.grid(row=0, column=1, sticky="ns")
        hs.grid(row=1, column=0, sticky="ew")
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1)
        self.tree.bind("<<TreeviewSelect>>", self._selected)
        self.tree.bind("<Double-1>", self._double)
        self.tree.tag_configure("hi", background="#fff1c2")
        self.tree.tag_configure("odd", background="#f6f8fb")

    # ---- data ----
    def set_data(self, df: pd.DataFrame | None, highlight_col=None, highlight_in=None):
        self._df = (df if df is not None else pd.DataFrame()).reset_index(drop=True)
        self._blob = None
        self._sort = (None, True)
        self._hl = (highlight_col, highlight_in)
        cols = list(self._df.columns)
        self.tree["columns"] = cols
        for c in cols:
            self.tree.heading(c, text=str(c).replace("_", " "), command=lambda c=c: self._sort_by(c))
            w = self._width(c)
            self.tree.column(c, width=w, minwidth=50, anchor="w", stretch=False)
        self._refresh()

    def _width(self, c):
        s = self._df[c].head(200).map(lambda v: len(self._fmt(v)))
        n = max(len(str(c)) + 2, int(s.max()) if len(s) else 4)
        return int(min(max(n * 8 + 18, 70), 440))

    def clear(self):
        self.q.set("")
        self.set_data(pd.DataFrame())

    def selected(self):
        sel = self.tree.selection()
        return self._rows.get(sel[0]) if sel else None

    # ---- internal ----
    @staticmethod
    def _fmt(v):
        if v is None:
            return ""
        if isinstance(v, (float, np.floating)):
            return "" if math.isnan(v) else fmt_num(float(v), 3)
        if isinstance(v, pd.Timestamp):
            return v.strftime("%Y-%m-%d %H:%M:%S")
        try:
            if pd.isna(v):
                return ""
        except (TypeError, ValueError):
            pass
        return str(v)

    def _debounce(self, *_):
        if self._after:
            self.after_cancel(self._after)
        self._after = self.after(250, self._refresh)

    def _sort_by(self, col):
        c, asc = self._sort
        self._sort = (col, not asc if c == col else True)
        self._refresh()

    def _refresh(self):
        df = self._df
        q = self.q.get().strip().lower()
        if q and len(df):
            if self._blob is None:
                s = df[df.columns[0]].astype(str)
                for c in df.columns[1:]:
                    s = s + "|" + df[c].astype(str)
                self._blob = s.str.lower()
            df = df[self._blob.str.contains(q, regex=False)]
        col, asc = self._sort
        if col is not None and len(df):
            df = df.sort_values(col, ascending=asc, kind="mergesort", na_position="last")
        self._view = df
        self.tree.delete(*self.tree.get_children())
        self._rows = {}
        hcol, hin = getattr(self, "_hl", (None, None))
        shown = df.head(self.max_rows)
        cols = list(shown.columns)
        for i, rec in enumerate(shown.itertuples(index=False)):
            iid = str(i)
            tags = []
            if hcol is not None and hcol in cols and rec[cols.index(hcol)] in hin:
                tags.append("hi")
            elif i % 2:
                tags.append("odd")
            self.tree.insert("", "end", iid=iid, values=[self._fmt(v) for v in rec], tags=tags)
            self._rows[iid] = dict(zip(cols, rec))
        total, n = len(self._df), len(df)
        if n > self.max_rows:
            self.info.config(text=f"Menampilkan {fmt_int(self.max_rows)} dari {fmt_int(n)} baris "
                                  f"(gunakan pencarian/urutan; ekspor CSV memuat semua)")
        else:
            extra = f" (difilter dari {fmt_int(total)})" if n != total else ""
            self.info.config(text=f"{fmt_int(n)} baris{extra}")

    def _selected(self, _=None):
        if self.on_select:
            r = self.selected()
            if r is not None:
                self.on_select(r)

    def _double(self, _=None):
        if self.on_open:
            r = self.selected()
            if r is not None:
                self.on_open(r)


# ============================================================================
# Jendela rincian case
# ============================================================================
class CaseDetail(tk.Toplevel):
    def __init__(self, app: "App", case_id: str, evidence_nos=None, source=None):
        super().__init__(app.root)
        self.title(f"Rincian case — {case_id}")
        self.geometry("980x620")
        log = app.log
        ev = log.case_events(case_id)
        cs = log.cases.loc[log._cid(case_id)]
        head = (f"Case ID: {case_id}    ·    {fmt_int(len(ev))} event    ·    "
                f"mulai {cs['start']:%Y-%m-%d %H:%M}    ·    selesai {cs['end']:%Y-%m-%d %H:%M}    ·    "
                f"cycle time {fmt_num(cs['duration_days'], 4)} hari")
        ttk.Label(self, text=head, font=("TkDefaultFont", 10, "bold"), padding=8).pack(fill="x")
        pw = ttk.PanedWindow(self, orient="vertical")
        pw.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        prof = log.case_profile(case_id, app.cfg_safe())
        f1 = ttk.LabelFrame(pw, text="Validitas kategori (sesuai aturan filter aplikasi)")
        t = ttk.Treeview(f1, columns=("ok", "kriteria", "ket"), show="headings", height=len(prof))
        for c, h, w in (("ok", "Lolos?", 70), ("kriteria", "Kriteria", 430), ("ket", "Keterangan", 420)):
            t.heading(c, text=h)
            t.column(c, width=w, anchor="w")
        t.tag_configure("y", foreground="#1b7f3b")
        t.tag_configure("n", foreground="#8a8a8a")
        for k, ok, note in prof:
            t.insert("", "end", values=("✔ ya" if ok else "✘ tidak", k, note), tags=("y" if ok else "n",))
        t.pack(fill="x", padx=4, pady=4)
        pw.add(f1, weight=0)

        f2 = ttk.LabelFrame(pw, text="Urutan event (baris kuning = bukti analisis)")
        tbl = DataTable(f2, height=14, max_rows=5000, searchable=True)
        tbl.pack(fill="both", expand=True, padx=4, pady=4)
        tbl.set_data(ev, highlight_col="no", highlight_in=set(evidence_nos or []))
        pw.add(f2, weight=1)


# ============================================================================
# Aplikasi utama
# ============================================================================
class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title(APP_TITLE)
        root.geometry("1240x800")
        root.minsize(980, 640)
        self.log: Chapter11Log | None = None
        self.results: dict = {}
        self.crosscheck: pd.DataFrame | None = None
        self.busy = False
        self.q: queue.Queue = queue.Queue()
        self.buttons_need_log: list = []

        self.v_acc = tk.StringVar(value="O_Accepted")
        self.v_ref = tk.StringVar(value="O_Refused")
        self.v_can = tk.StringVar(value="O_Cancelled")
        self.v_fraud = tk.StringVar(value="W_Assess Potential Fraud")
        self.v_min = tk.StringVar(value="2")

        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", rowheight=22)
        style.configure("Big.TLabel", font=("TkDefaultFont", 11, "bold"))
        style.configure("Answer.TLabel", font=("TkDefaultFont", 12, "bold"), foreground="#0b4f8a")
        style.configure("Accent.TButton", font=("TkDefaultFont", 9, "bold"))

        self._build_menu()
        self._build_header()
        self._build_statusbar()
        self.nb = ttk.Notebook(root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=(0, 4))
        self.tabs = {}
        self._build_tab_dataset()
        self._build_tab_overview()
        self._build_tab_discovery()
        self._build_tab_117()
        self._build_tab_1115()
        self._build_tab_1122()
        self._build_tab_explorer()
        self._build_tab_export()
        self._update_buttons()
        root.after(100, self._poll)

    # ------------------------------------------------------------------ util
    def cfg(self) -> AnalysisConfig:
        names = {"O_Accepted": self.v_acc, "O_Refused": self.v_ref, "O_Cancelled": self.v_can,
                 "W_Assess Potential Fraud": self.v_fraud}
        vals = {}
        for lbl, v in names.items():
            s = v.get().strip()
            if not s:
                raise ValueError(f"Nama aktivitas untuk '{lbl}' tidak boleh kosong.")
            vals[lbl] = s
        try:
            mn = int(self.v_min.get())
            if mn < 1:
                raise ValueError
        except ValueError:
            raise ValueError("Minimal occurrence harus bilangan bulat ≥ 1.")
        return AnalysisConfig(vals["O_Accepted"], vals["O_Refused"], vals["O_Cancelled"],
                              vals["W_Assess Potential Fraud"], mn)

    def cfg_safe(self) -> AnalysisConfig:
        try:
            return self.cfg()
        except ValueError:
            return AnalysisConfig()

    def set_status(self, msg: str, log=True):
        self.status.set(msg)
        if log:
            self._log(msg)

    def _log(self, msg: str):
        if hasattr(self, "txt_log"):
            self.txt_log.config(state="normal")
            self.txt_log.insert("end", f"[{_dt.datetime.now():%H:%M:%S}] {msg}\n")
            self.txt_log.see("end")
            self.txt_log.config(state="disabled")

    def progress(self, msg: str):          # aman dipanggil dari thread worker
        self.q.put(("status", msg))

    def run_async(self, fn, on_done, msg, on_error=None):
        if self.busy:
            messagebox.showinfo("Sedang bekerja", "Mohon tunggu hingga proses sebelumnya selesai.")
            return
        self.busy = True
        self.pb.start(12)
        self.set_status(msg)
        self._update_buttons()

        def target():
            try:
                self.q.put(("done", on_done, fn()))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", e, traceback.format_exc(), on_error))

        threading.Thread(target=target, daemon=True).start()

    def _poll(self):
        try:
            while True:
                item = self.q.get_nowait()
                kind = item[0]
                if kind == "status":
                    self.set_status(item[1])
                elif kind in ("done", "error"):
                    self.busy = False
                    self.pb.stop()
                    if kind == "done":
                        try:
                            item[1](item[2])
                        except Exception as e:  # noqa: BLE001
                            self._show_error(e, traceback.format_exc())
                    else:
                        if item[3]:
                            try:
                                item[3](item[1])
                            except Exception:  # noqa: BLE001
                                pass
                        self._show_error(item[1], item[2])
                    self._update_buttons()      # SETELAH callback (self.log sudah terisi)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _show_error(self, e, tb):
        self.set_status(f"GAGAL: {e}")
        self._log(tb)
        title = {LogImportError: "Gagal mengimpor log", AnalysisError: "Analisis tidak dapat dijalankan"}.get(
            type(e), "Terjadi kesalahan")
        messagebox.showerror(title, str(e))

    def _update_buttons(self):
        for b in self.buttons_need_log:
            b.config(state="normal" if (self.log is not None and not self.busy) else "disabled")
        self.btn_open.config(state="disabled" if self.busy else "normal")

    def _need_log(self) -> bool:
        if self.log is None:
            messagebox.showinfo("Belum ada log", "Impor file XES BPIC17 terlebih dahulu (tombol 'Buka XES…').")
            return False
        return True

    def open_case(self, case_id, source_code=None):
        if self.log is None:
            return
        nos = set()
        if source_code and source_code in self.results:
            ev = self.results[source_code].evidence
            nos = set(ev.loc[ev["case_id"] == case_id, "no"])
        try:
            CaseDetail(self, str(case_id), nos, source_code)
        except KeyError as e:
            messagebox.showerror("Case tidak ditemukan", str(e))

    # ------------------------------------------------------------------ menu/header/status
    def _build_menu(self):
        m = tk.Menu(self.root)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Buka file XES…", command=self.choose_file)
        f.add_separator()
        f.add_command(label="Keluar", command=self.root.destroy)
        m.add_cascade(label="Berkas", menu=f)
        h = tk.Menu(m, tearoff=0)
        h.add_command(label="Definisi operasional", command=self.show_definitions)
        m.add_cascade(label="Bantuan", menu=h)
        self.root.config(menu=m)

    def show_definitions(self):
        w = tk.Toplevel(self.root)
        w.title("Definisi operasional")
        w.geometry("820x520")
        t = tk.Text(w, wrap="word", padx=10, pady=10, font=("TkFixedFont", 10))
        t.insert("1.0", DEFINISI)
        t.config(state="disabled")
        t.pack(fill="both", expand=True)

    def _build_header(self):
        f = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        f.pack(fill="x")
        self.btn_open = ttk.Button(f, text="📂  Buka XES…", style="Accent.TButton", command=self.choose_file)
        self.btn_open.pack(side="left")
        self.btn_reload = ttk.Button(f, text="⟳ Muat ulang file", command=self.reload_file)
        self.btn_reload.pack(side="left", padx=6)
        self.buttons_need_log.append(self.btn_reload)
        self.btn_all = ttk.Button(f, text="▶ Jalankan semua analisis", style="Accent.TButton", command=self.run_all)
        self.btn_all.pack(side="left", padx=6)
        self.buttons_need_log.append(self.btn_all)
        self.lbl_file = ttk.Label(f, text="Belum ada file dimuat", foreground="#555")
        self.lbl_file.pack(side="left", padx=12)

    def _build_statusbar(self):
        f = ttk.Frame(self.root, padding=(8, 0, 8, 6))
        f.pack(fill="x", side="bottom")
        self.status = tk.StringVar(value='Siap. Klik "Buka XES…" untuk memilih file BPIC17 (.xes).')
        self.pb = ttk.Progressbar(f, mode="indeterminate", length=160)
        self.pb.pack(side="right")
        ttk.Label(f, textvariable=self.status).pack(side="left", fill="x", expand=True)

    # ------------------------------------------------------------------ tab: dataset
    def _build_tab_dataset(self):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text="1 Dataset")
        self.tabs["dataset"] = f
        g = ttk.LabelFrame(f, text="Event log aktif", padding=8)
        g.pack(fill="x")
        self.info_vars = {}
        rows = [("File", "file"), ("Status", "status"), ("Jumlah case", "cases"), ("Jumlah event", "events"),
                ("Rentang waktu", "range"), ("Atribut tersedia", "attrs"), ("Validasi atribut penting", "valid"),
                ("Pemetaan yang dipakai", "map"), ("Ringkasan atribut kunci", "keys")]
        for i, (lbl, key) in enumerate(rows):
            ttk.Label(g, text=lbl + ":", font=("TkDefaultFont", 9, "bold")).grid(row=i, column=0, sticky="nw", pady=1)
            v = tk.StringVar(value="—")
            ttk.Label(g, textvariable=v, wraplength=900, justify="left").grid(row=i, column=1, sticky="w", padx=10)
            self.info_vars[key] = v
        ttk.Label(f, text="Pesan proses & peringatan:", font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(10, 2))
        fr = ttk.Frame(f)
        fr.pack(fill="both", expand=True)
        self.txt_log = tk.Text(fr, height=10, state="disabled", wrap="word", font=("TkFixedFont", 9))
        sb = ttk.Scrollbar(fr, command=self.txt_log.yview)
        self.txt_log.config(yscrollcommand=sb.set)
        self.txt_log.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")

    # ------------------------------------------------------------------ tab: overview
    def _build_tab_overview(self):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text="2 Overview")
        self.tabs["overview"] = f
        top = ttk.Frame(f)
        top.pack(fill="x")
        self.ov_vars = {}
        items = [("Total case", "n_cases"), ("Total event", "n_events"), ("Jumlah aktivitas", "n_activities"),
                 ("Event pertama", "t_min"), ("Event terakhir", "t_max"),
                 ("Mean cycle time (hari)", "mean"), ("Median (hari)", "median"),
                 ("Min (hari)", "min"), ("Maks (hari)", "max"), ("Std. deviasi (hari)", "std")]
        for i, (lbl, key) in enumerate(items):
            r, c = divmod(i, 5)
            cell = ttk.Frame(top, padding=(0, 0, 18, 6))
            cell.grid(row=r, column=c, sticky="w")
            ttk.Label(cell, text=lbl, foreground="#555").pack(anchor="w")
            v = tk.StringVar(value="—")
            ttk.Label(cell, textvariable=v, style="Big.TLabel").pack(anchor="w")
            self.ov_vars[key] = v
        self.lbl_se = ttk.Label(f, text="", wraplength=1100, justify="left", foreground="#333")
        self.lbl_se.pack(anchor="w", pady=(2, 6))
        ttk.Label(f, text="Cycle time = timestamp event terakhir − event pertama per case, dalam hari "
                          "(presisi detik; ditampilkan 2–4 desimal).", foreground="#555").pack(anchor="w")
        self.tbl_act = DataTable(f, height=14, title="Frekuensi aktivitas")
        self.tbl_act.pack(fill="both", expand=True, pady=6)
        b = ttk.Button(f, text="Lihat daftar case & durasi per case →", command=self.goto_explorer_all)
        b.pack(anchor="e")
        self.buttons_need_log.append(b)

    # ------------------------------------------------------------------ tab: process discovery (Tahap 2)
    def _build_tab_discovery(self):
        from .discovery_panel import DiscoveryPanel
        f = ttk.Frame(self.nb, padding=6)
        self.nb.add(f, text="3 Process Discovery")
        self.tabs["discovery"] = f
        self.disc = DiscoveryPanel(self, f)
        self.buttons_need_log += self.disc.btns

    # ------------------------------------------------------------------ tab: 11.7
    def _param_row(self, parent, fields):
        fr = ttk.LabelFrame(parent, text="Parameter aktivitas (dapat diubah; nama tidak peka huruf besar/kecil)", padding=6)
        for i, (lbl, var, w) in enumerate(fields):
            ttk.Label(fr, text=lbl).grid(row=0, column=2 * i, sticky="e", padx=(8 if i else 0, 3))
            ttk.Entry(fr, textvariable=var, width=w).grid(row=0, column=2 * i + 1)
        return fr

    def _build_tab_117(self):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text="4 BPIC17: 11.7")
        self.tabs["117"] = f
        ttk.Label(f, text="Exercise 11.7 (A–E) — jumlah case, cycle time, successful / unsuccessful / canceled",
                  style="Big.TLabel").pack(anchor="w")
        ttk.Label(f, text="Latihan Tahap 1 (khusus BPIC17). Nama aktivitas pada kolom parameter bersifat default yang dapat diubah; "
                          "fitur umum ada pada tab 'Process Discovery'.", foreground="#555").pack(anchor="w")
        p = self._param_row(f, [("Accepted:", self.v_acc, 16), ("Refused:", self.v_ref, 16), ("Cancelled:", self.v_can, 16)])
        p.pack(fill="x", pady=6)
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        b1 = ttk.Button(bar, text="▶ Jalankan 11.7 (A–E)", style="Accent.TButton", command=self.run_117)
        b1.pack(side="left")
        b2 = ttk.Button(bar, text="Reset", command=lambda: self.reset_codes(["11.7 A", "11.7 B", "11.7 C", "11.7 D", "11.7 E"]))
        b2.pack(side="left", padx=6)
        self.buttons_need_log += [b1, b2]
        pw = ttk.PanedWindow(f, orient="vertical")
        pw.pack(fill="both", expand=True, pady=6)
        self.tbl_117 = DataTable(pw, height=6, searchable=False, on_select=self._on_117_select)
        pw.add(self.tbl_117, weight=0)
        low = ttk.Frame(pw)
        pw.add(low, weight=1)
        self.lbl_117_rule = ttk.Label(low, text="Pilih salah satu baris jawaban di atas untuk melihat aturan filter, "
                                                "catatan, dan daftar case terpilih.", wraplength=1150, justify="left",
                                      foreground="#333")
        self.lbl_117_rule.pack(anchor="w", pady=(0, 4))
        self.tbl_117_cases = DataTable(low, height=10, on_open=lambda r: self.open_case(r["case_id"], self._sel_117))
        self.tbl_117_cases.pack(fill="both", expand=True)
        row = ttk.Frame(low)
        row.pack(fill="x", pady=(4, 0))
        b3 = ttk.Button(row, text="Buka rincian case terpilih", command=lambda: self._open_sel(self.tbl_117_cases, self._sel_117))
        b3.pack(side="left")
        self.buttons_need_log.append(b3)
        ttk.Label(row, text="  (atau klik ganda pada baris)", foreground="#555").pack(side="left")
        self._sel_117 = None

    def _open_sel(self, table: DataTable, code):
        r = table.selected()
        if r is None:
            messagebox.showinfo("Pilih case", "Pilih satu baris case terlebih dahulu.")
            return
        self.open_case(r["case_id"], code)

    def _on_117_select(self, row):
        code = row["kode"]
        self._sel_117 = code
        r = self.results.get(code)
        if not r:
            return
        txt = f"Aturan: {r.rule}"
        if r.notes:
            txt += "\nCatatan: " + " | ".join(r.notes)
        self.lbl_117_rule.config(text=txt)
        self.tbl_117_cases.set_data(self._cases_with_evidence_cols(r))

    @staticmethod
    def _cases_with_evidence_cols(r):
        return r.per_case

    # ------------------------------------------------------------------ tab: 11.15 / 11.18
    def _build_tab_1115(self):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text="5 BPIC17: 11.15/11.18")
        self.tabs["1115"] = f
        ttk.Label(f, text="Exercise 11.15 & 11.18 — pengulangan penyelesaian W_Assess potential fraud",
                  style="Big.TLabel").pack(anchor="w")
        p = self._param_row(f, [("Aktivitas:", self.v_fraud, 28), ("Minimal occurrence:", self.v_min, 4)])
        p.pack(fill="x", pady=6)
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        bs = [ttk.Button(bar, text="▶ Jalankan 11.15", command=self.run_1115),
              ttk.Button(bar, text="▶ Jalankan 11.18", command=self.run_1118),
              ttk.Button(bar, text="▶ Jalankan keduanya", style="Accent.TButton", command=self.run_both),
              ttk.Button(bar, text="Reset", command=lambda: self.reset_codes(["11.15", "11.18"]))]
        for b in bs:
            b.pack(side="left", padx=(0, 6))
            self.buttons_need_log.append(b)
        self.v_1115 = tk.StringVar(value="11.15: belum dijalankan")
        self.v_1118 = tk.StringVar(value="11.18: belum dijalankan")
        ttk.Label(f, textvariable=self.v_1115, style="Answer.TLabel").pack(anchor="w", pady=(8, 0))
        self.lbl_1115_note = ttk.Label(f, text="", wraplength=1150, justify="left", foreground="#333")
        self.lbl_1115_note.pack(anchor="w")
        ttk.Label(f, textvariable=self.v_1118, style="Answer.TLabel").pack(anchor="w", pady=(6, 0))
        self.lbl_1118_note = ttk.Label(f, text="", wraplength=1150, justify="left", foreground="#333")
        self.lbl_1118_note.pack(anchor="w")
        nb = ttk.Notebook(f)
        nb.pack(fill="both", expand=True, pady=8)
        self.tbl_1115 = DataTable(nb, height=8, on_open=lambda r: self.open_case(r["case_id"], "11.15"))
        self.tbl_1115_ev = DataTable(nb, height=8, on_open=lambda r: self.open_case(r["case_id"], "11.15"))
        self.tbl_1118 = DataTable(nb, height=8, on_open=lambda r: self.open_case(r["case_id"], "11.18"))
        self.tbl_1118_res = DataTable(nb, height=8, on_open=lambda r: self.open_case(r["case_id"], "11.18"))
        self.tbl_1118_ev = DataTable(nb, height=8, on_open=lambda r: self.open_case(r["case_id"], "11.18"))
        nb.add(self.tbl_1115, text="11.15 · case terpilih")
        nb.add(self.tbl_1115_ev, text="11.15 · bukti event (complete)")
        nb.add(self.tbl_1118, text="11.18 · case terpilih")
        nb.add(self.tbl_1118_res, text="11.18 · resource & jumlah penyelesaian")
        nb.add(self.tbl_1118_ev, text="11.18 · bukti event")
        row = ttk.Frame(f)
        row.pack(fill="x")
        ttk.Label(row, text="Klik ganda pada baris untuk membuka rincian case (event bukti disorot kuning).",
                  foreground="#555").pack(side="left")

    # ------------------------------------------------------------------ tab: 11.22
    def _build_tab_1122(self):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text="6 BPIC17: 11.22")
        self.tabs["1122"] = f
        ttk.Label(f, text="Exercise 11.22 — apakah O_Cancelled kemudian diikuti O_Accepted?", style="Big.TLabel").pack(anchor="w")
        p = self._param_row(f, [("Cancelled:", self.v_can, 16), ("Accepted:", self.v_acc, 16)])
        p.pack(fill="x", pady=6)
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        b1 = ttk.Button(bar, text="▶ Jalankan 11.22", style="Accent.TButton", command=self.run_1122)
        b2 = ttk.Button(bar, text="Reset", command=lambda: self.reset_codes(["11.22"]))
        b1.pack(side="left")
        b2.pack(side="left", padx=6)
        self.buttons_need_log += [b1, b2]
        self.v_1122 = tk.StringVar(value="11.22: belum dijalankan")
        ttk.Label(f, textvariable=self.v_1122, style="Answer.TLabel").pack(anchor="w", pady=(8, 0))
        self.lbl_1122_note = ttk.Label(f, text="", wraplength=1150, justify="left", foreground="#333")
        self.lbl_1122_note.pack(anchor="w")
        self.tbl_1122 = DataTable(f, height=9, title="Pasangan bukti (O_Cancelled pertama → O_Accepted pertama sesudahnya)",
                                  on_select=self._on_1122_select,
                                  on_open=lambda r: self.open_case(r["case_id"], "11.22"))
        self.tbl_1122.pack(fill="both", expand=True, pady=6)
        ttk.Label(f, text="Timeline case terpilih (merah = O_Cancelled, hijau = O_Accepted, abu-abu = event lain; "
                          "angka = urutan event)", foreground="#555").pack(anchor="w")
        cf = ttk.Frame(f)
        cf.pack(fill="x")
        self.cv = tk.Canvas(cf, height=120, bg="white", highlightthickness=1, highlightbackground="#ccc")
        hs = ttk.Scrollbar(cf, orient="horizontal", command=self.cv.xview)
        self.cv.configure(xscrollcommand=hs.set)
        self.cv.pack(fill="x")
        hs.pack(fill="x")
        b3 = ttk.Button(f, text="Buka rincian case terpilih", command=lambda: self._open_sel(self.tbl_1122, "11.22"))
        b3.pack(anchor="w", pady=(4, 0))
        self.buttons_need_log.append(b3)

    def _on_1122_select(self, row):
        if self.log is None:
            return
        self.draw_timeline(row["case_id"], row["cancelled_no"], row["accepted_no"])

    def draw_timeline(self, case_id, c_no, a_no):
        cv = self.cv
        cv.delete("all")
        ev = self.log.case_events(case_id)
        cfg = self.cfg_safe()
        kc, ka = cfg.act_cancelled.strip().casefold(), cfg.act_accepted.strip().casefold()
        step, x0, y = 34, 24, 55
        n = len(ev)
        cv.create_line(x0, y, x0 + step * (n - 1), y, fill="#bbb", width=2)
        for i, row in enumerate(ev.itertuples(index=False)):
            x = x0 + i * step
            k = str(row.activity).strip().casefold()
            col, r = "#9aa0a6", 7
            if k == kc:
                col, r = "#d93025", 10 if row.no == c_no else 8
            elif k == ka:
                col, r = "#188038", 10 if row.no == a_no else 8
            cv.create_oval(x - r, y - r, x + r, y + r, fill=col, outline="")
            cv.create_text(x, y + 22, text=str(row.no), fill="#555", font=("TkDefaultFont", 8))
            if k in (kc, ka):
                cv.create_text(x, y - 22, text=str(row.activity), fill=col, font=("TkDefaultFont", 8, "bold"), anchor="s")
                cv.create_text(x, y + 36, text=str(row.timestamp)[:16], fill=col, font=("TkDefaultFont", 7))
        if c_no and a_no:
            xa, xb = x0 + (c_no - 1) * step, x0 + (a_no - 1) * step
            cv.create_line(xa, y - 36, xb, y - 36, fill="#1a73e8", arrow="last", width=2)
        cv.configure(scrollregion=(0, 0, x0 * 2 + step * max(n - 1, 1), 120))

    # ------------------------------------------------------------------ tab: explorer
    def _build_tab_explorer(self):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text="7 Case Explorer")
        self.tabs["explorer"] = f
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        ttk.Label(bar, text="Sumber daftar case:").pack(side="left")
        self.v_src = tk.StringVar(value="Semua case")
        self.cmb_src = ttk.Combobox(bar, textvariable=self.v_src, state="readonly", width=38, values=["Semua case"])
        self.cmb_src.pack(side="left", padx=6)
        self.cmb_src.bind("<<ComboboxSelected>>", lambda e: self.load_explorer())
        b = ttk.Button(bar, text="Buka rincian (jendela terpisah)", command=lambda: self._open_sel(self.tbl_exp, self._exp_code()))
        b.pack(side="right")
        self.buttons_need_log.append(b)
        pw = ttk.PanedWindow(f, orient="vertical")
        pw.pack(fill="both", expand=True, pady=6)
        self.tbl_exp = DataTable(pw, height=9, on_select=self._on_exp_select,
                                 on_open=lambda r: self.open_case(r["case_id"], self._exp_code()))
        pw.add(self.tbl_exp, weight=1)
        low = ttk.Frame(pw)
        pw.add(low, weight=1)
        self.lbl_exp = ttk.Label(low, text="Pilih sebuah case untuk melihat urutan event dan validitas kategori.",
                                 foreground="#333", justify="left", wraplength=1150)
        self.lbl_exp.pack(anchor="w")
        self.tbl_exp_ev = DataTable(low, height=9, searchable=True)
        self.tbl_exp_ev.pack(fill="both", expand=True)

    def _exp_code(self):
        s = self.v_src.get()
        return None if s == "Semua case" else s.split(" — ")[0]

    def load_explorer(self):
        if self.log is None:
            return
        code = self._exp_code()
        if code is None:
            self.tbl_exp.set_data(self.log.case_table())
        else:
            r = self.results[code]
            df = r.per_case.copy()
            for c in ("start", "end"):
                if c in df.columns:
                    df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d %H:%M:%S")
            self.tbl_exp.set_data(df)
        self.tbl_exp_ev.set_data(pd.DataFrame())

    def _on_exp_select(self, row):
        cid = row["case_id"]
        ev = self.log.case_events(cid)
        code = self._exp_code()
        nos = set()
        if code in self.results:
            e = self.results[code].evidence
            nos = set(e.loc[e["case_id"] == cid, "no"])
        prof = self.log.case_profile(cid, self.cfg_safe())
        yes = [k.split("  ")[0] for k, ok, _ in prof if ok]
        self.lbl_exp.config(text=f"Case {cid} — {len(ev)} event. Memenuhi kriteria: {', '.join(yes) if yes else '(tidak ada)'}")
        self.tbl_exp_ev.set_data(ev, highlight_col="no", highlight_in=nos)

    def goto_explorer_all(self):
        self.v_src.set("Semua case")
        self.load_explorer()
        self.nb.select(self.tabs["explorer"])

    def _refresh_sources(self):
        vals = ["Semua case"] + [f"{c} — {r.n_cases} case" for c, r in self.results.items()]
        cur = self.v_src.get()
        self.cmb_src.config(values=vals)
        if cur not in vals:
            self.v_src.set("Semua case")

    # ------------------------------------------------------------------ tab: export
    def _build_tab_export(self):
        f = ttk.Frame(self.nb, padding=10)
        self.nb.add(f, text="8 Ekspor & Validasi")
        self.tabs["export"] = f
        bar = ttk.Frame(f)
        bar.pack(fill="x")
        defs = [("Ekspor ringkasan jawaban (CSV)", self.export_summary),
                ("Ekspor daftar case terpilih (CSV)…", self.export_cases),
                ("Ekspor bukti event (CSV)…", self.export_evidence),
                ("Ekspor semua ke folder…", self.export_folder),
                ("Laporan HTML…", self.export_html)]
        for i, (t, c) in enumerate(defs):
            b = ttk.Button(bar, text=t, command=c)
            b.grid(row=0, column=i, padx=(0, 6), pady=2, sticky="w")
            self.buttons_need_log.append(b)
        self.v_exp_sel = tk.StringVar()
        row2 = ttk.Frame(f)
        row2.pack(fill="x", pady=4)
        ttk.Label(row2, text="Analisis untuk ekspor per-case/bukti:").pack(side="left")
        self.cmb_exp = ttk.Combobox(row2, textvariable=self.v_exp_sel, state="readonly", width=16, values=[])
        self.cmb_exp.pack(side="left", padx=6)
        ttk.Label(f, text="Perbandingan dengan materi latihan (kunci jawaban hanya dipakai untuk pembanding, bukan sebagai jawaban)",
                  style="Big.TLabel").pack(anchor="w", pady=(10, 2))
        b = ttk.Button(f, text="Bandingkan dengan materi latihan", command=self.run_compare)
        b.pack(anchor="w")
        self.buttons_need_log.append(b)
        self.tbl_cmp = DataTable(f, height=8, searchable=False)
        self.tbl_cmp.pack(fill="both", expand=True, pady=4)
        ttk.Label(f, text="Verifikasi silang dengan filter bawaan PM4Py (bukti independen; pada BPIC17 penuh bisa beberapa menit)",
                  style="Big.TLabel").pack(anchor="w", pady=(8, 2))
        b = ttk.Button(f, text="Jalankan verifikasi silang PM4Py", command=self.run_crosscheck)
        b.pack(anchor="w")
        self.buttons_need_log.append(b)
        self.tbl_cc = DataTable(f, height=6, searchable=False)
        self.tbl_cc.pack(fill="both", expand=True, pady=4)

    def _refresh_export_choices(self):
        vals = list(self.results.keys())
        self.cmb_exp.config(values=vals)
        if self.v_exp_sel.get() not in vals:
            self.v_exp_sel.set(vals[0] if vals else "")

    # ------------------------------------------------------------------ aksi: impor
    def choose_file(self):
        path = filedialog.askopenfilename(title="Pilih event log XES",
                                          filetypes=[("Event log XES", "*.xes *.xes.gz"), ("Semua file", "*.*")])
        if path:
            self.load_file(path)

    def reload_file(self):
        if self.log and self.log.path:
            self.load_file(self.log.path)

    def load_file(self, path: str):
        if not os.path.isfile(path):
            messagebox.showerror("File tidak ditemukan", path)
            return
        size = os.path.getsize(path) / 1e6
        self.info_vars["file"].set(f"{os.path.basename(path)}  ({size:,.1f} MB)\n{path}")
        self.info_vars["status"].set("Sedang membaca…")
        self.lbl_file.config(text=os.path.basename(path))

        def done(log):
            self.log = log
            self.results = {}
            self.crosscheck = None
            self._show_log_info()
            self.reset_ui_results()
            self.set_status(f"Impor selesai: {fmt_int(log.n_cases)} case, {fmt_int(log.n_events)} event.")
            self.nb.select(self.tabs["overview"])

        self.run_async(lambda: Chapter11Log.from_xes(path, progress=self.progress), done, f"Mengimpor {os.path.basename(path)}…")

    def _show_log_info(self):
        log = self.log
        ov = log.overview()
        self._ov = ov
        iv = self.info_vars
        iv["status"].set("Berhasil dibaca" + (" (dengan peringatan)" if log.info["warnings"] else ""))
        iv["cases"].set(fmt_int(log.n_cases))
        iv["events"].set(f"{fmt_int(log.n_events)} (dibaca dari file: {fmt_int(log.info['n_raw_events'])})")
        iv["range"].set(f"{ov['t_min']:%Y-%m-%d %H:%M} s.d. {ov['t_max']:%Y-%m-%d %H:%M} (UTC)")
        cols = log.info["columns"]
        iv["attrs"].set(f"{len(cols)} kolom: " + ", ".join(cols[:14]) + (" …" if len(cols) > 14 else ""))
        ok = lambda b: "✔ ada" if b else "✘ tidak ada"  # noqa: E731
        iv["valid"].set(f"case:concept:name ✔ · concept:name ✔ · time:timestamp ✔ · "
                        f"lifecycle:transition {ok(log.info['has_lifecycle'])} · org:resource {ok(log.info['has_resource'])}")
        iv["map"].set("Case ID ← case:concept:name · Aktivitas ← concept:name · Timestamp ← time:timestamp "
                      "(diurutkan menurut waktu per case; seri: urutan baris di file)")
        d = log.df
        lifes = sorted(map(str, d["life"].dropna().unique())) if log.info["has_lifecycle"] else []
        keys = [f"{fmt_int(log.n_cases)} case", f"{fmt_int(log.n_events)} event",
                f"{fmt_int(d['act'].nunique())} aktivitas unik"]
        if lifes:
            keys.append("lifecycle: " + ", ".join(lifes[:8]) + (" …" if len(lifes) > 8 else ""))
        if log.info["has_resource"]:
            keys.append(f"{fmt_int(d['res'].nunique())} resource unik")
        iv["keys"].set(" · ".join(keys))
        for w in log.info["warnings"]:
            self._log("PERINGATAN: " + w)
        v = self.ov_vars
        v["n_cases"].set(fmt_int(ov["n_cases"]))
        v["n_events"].set(fmt_int(ov["n_events"]))
        v["n_activities"].set(fmt_int(ov["n_activities"]))
        v["t_min"].set(f"{ov['t_min']:%Y-%m-%d}")
        v["t_max"].set(f"{ov['t_max']:%Y-%m-%d}")
        v["mean"].set(fmt_num(ov["mean_days"], 4))
        v["median"].set(fmt_num(ov["median_days"], 4))
        v["min"].set(fmt_num(ov["min_days"], 4))
        v["max"].set(fmt_num(ov["max_days"], 2))
        v["std"].set(fmt_num(ov["std_days"], 2))
        sa = ", ".join(f"{a} ({fmt_int(n)})" for a, n in sorted(ov["start_activities"].items(), key=lambda x: -x[1])[:6])
        ea = ", ".join(f"{a} ({fmt_int(n)})" for a, n in sorted(ov["end_activities"].items(), key=lambda x: -x[1])[:8])
        self.lbl_se.config(text=f"Start activity (PM4Py): {sa or '—'}\nEnd activity (PM4Py): {ea or '—'}")
        self.tbl_act.set_data(ov["activities"])
        self.load_explorer()

    # ------------------------------------------------------------------ aksi: analisis
    def reset_ui_results(self):
        self.disc.reset()
        self.tbl_117.clear()
        self.tbl_117_cases.clear()
        self.lbl_117_rule.config(text="Pilih salah satu baris jawaban di atas untuk melihat aturan filter, catatan, dan daftar case.")
        self.v_1115.set("11.15: belum dijalankan")
        self.v_1118.set("11.18: belum dijalankan")
        self.lbl_1115_note.config(text="")
        self.lbl_1118_note.config(text="")
        for t in (self.tbl_1115, self.tbl_1115_ev, self.tbl_1118, self.tbl_1118_res, self.tbl_1118_ev, self.tbl_1122,
                  self.tbl_cmp, self.tbl_cc):
            t.clear()
        self.v_1122.set("11.22: belum dijalankan")
        self.lbl_1122_note.config(text="")
        self.cv.delete("all")
        self._refresh_sources()
        self._refresh_export_choices()

    def reset_codes(self, codes):
        for c in codes:
            self.results.pop(c, None)
        if set(codes) & {"11.7 A", "11.7 B", "11.7 C", "11.7 D", "11.7 E"}:
            self.tbl_117.clear()
            self.tbl_117_cases.clear()
            self.lbl_117_rule.config(text="Hasil direset. Jalankan kembali 11.7 (tanpa perlu membuka file lagi).")
        if "11.15" in codes:
            self.v_1115.set("11.15: belum dijalankan")
            self.lbl_1115_note.config(text="")
            self.tbl_1115.clear()
            self.tbl_1115_ev.clear()
        if "11.18" in codes:
            self.v_1118.set("11.18: belum dijalankan")
            self.lbl_1118_note.config(text="")
            for t in (self.tbl_1118, self.tbl_1118_res, self.tbl_1118_ev):
                t.clear()
        if "11.22" in codes:
            self.v_1122.set("11.22: belum dijalankan")
            self.lbl_1122_note.config(text="")
            self.tbl_1122.clear()
            self.cv.delete("all")
        self._refresh_sources()
        self._refresh_export_choices()
        self.load_explorer()
        self.set_status("Hasil direset: " + ", ".join(codes) if len(codes) < 3 else "Hasil analisis 11.7 direset.")

    def _cfg_or_alert(self):
        try:
            return self.cfg()
        except ValueError as e:
            messagebox.showwarning("Parameter tidak valid", str(e))
            return None

    def run_117(self):
        if not self._need_log():
            return
        cfg = self._cfg_or_alert()
        if not cfg:
            return

        def done(rs):
            for r in rs:
                self.results[r.code] = r
            self._show_117()
            self.set_status("Exercise 11.7 selesai.")

        self.run_async(lambda: self.log.run_11_7(cfg), done, "Menghitung Exercise 11.7 (A–E)…")

    def _show_117(self):
        rows = []
        for c in ("11.7 A", "11.7 B", "11.7 C", "11.7 D", "11.7 E"):
            r = self.results.get(c)
            if r:
                rows.append({"kode": r.code, "pertanyaan": r.question, "jawaban": r.answer,
                             "jumlah_case": r.n_cases,
                             "mean_cycle_time_hari": None if math.isnan(r.mean_days) else round(r.mean_days, 4),
                             "denominator": r.denominator})
        self.tbl_117.set_data(pd.DataFrame(rows))
        self.tbl_117.tree.column("pertanyaan", width=520)
        self.tbl_117.tree.column("jawaban", width=300)
        self._refresh_sources()
        self._refresh_export_choices()
        self.load_explorer()

    def run_1115(self):
        self._run_pair(do_1115=True, do_1118=False)

    def run_1118(self):
        self._run_pair(do_1115=False, do_1118=True)

    def run_both(self):
        self._run_pair(True, True)

    def _run_pair(self, do_1115, do_1118):
        if not self._need_log():
            return
        cfg = self._cfg_or_alert()
        if not cfg:
            return

        def work():
            out = {}
            if do_1115:
                out["11.15"] = self.log.run_11_15(cfg)
            if do_1118:
                out["11.18"] = self.log.run_11_18(cfg)
            return out

        def done(out):
            self.results.update(out)
            self._show_1115()
            self.set_status("Analisis pengulangan aktivitas selesai.")

        self.run_async(work, done, "Menghitung 11.15 / 11.18…")

    def _show_1115(self):
        r = self.results.get("11.15")
        if r:
            self.v_1115.set(f"11.15 → {r.answer}  ·  '{self.v_fraud.get()}' complete ≥{self.v_min.get()}× dalam satu case "
                            f"(dari {fmt_int(r.denominator)} case)")
            self.lbl_1115_note.config(text="Aturan: " + r.rule + "\n" + "\n".join("• " + n for n in r.notes))
            self.tbl_1115.set_data(r.per_case)
            self.tbl_1115_ev.set_data(r.evidence)
        r = self.results.get("11.18")
        if r:
            self.v_1118.set(f"11.18 → {r.answer}  ·  complete ≥{self.v_min.get()}× oleh resource yang sama")
            self.lbl_1118_note.config(text="Aturan: " + r.rule + "\n" + "\n".join("• " + n for n in r.notes))
            self.tbl_1118.set_data(r.per_case)
            self.tbl_1118_res.set_data(r.extra["resource_table"])
            self.tbl_1118_ev.set_data(r.evidence)
        self._refresh_sources()
        self._refresh_export_choices()
        self.load_explorer()

    def run_1122(self):
        if not self._need_log():
            return
        cfg = self._cfg_or_alert()
        if not cfg:
            return

        def done(r):
            self.results["11.22"] = r
            self.v_1122.set(f"11.22 → {r.answer}")
            self.lbl_1122_note.config(text="Aturan: " + r.rule + "\n" + "\n".join("• " + n for n in r.notes))
            self.tbl_1122.set_data(r.extra["pairs"])
            self.cv.delete("all")
            self._refresh_sources()
            self._refresh_export_choices()
            self.load_explorer()
            self.set_status("Exercise 11.22 selesai.")

        self.run_async(lambda: self.log.run_11_22(cfg), done, "Menghitung Exercise 11.22…")

    def run_all(self):
        if not self._need_log():
            return
        cfg = self._cfg_or_alert()
        if not cfg:
            return

        def done(rs):
            self.results = rs
            self._show_117()
            self._show_1115()
            r = rs["11.22"]
            self.v_1122.set(f"11.22 → {r.answer}")
            self.lbl_1122_note.config(text="Aturan: " + r.rule + "\n" + "\n".join("• " + n for n in r.notes))
            self.tbl_1122.set_data(r.extra["pairs"])
            self._refresh_sources()
            self._refresh_export_choices()
            self.load_explorer()
            self.run_compare()
            self.set_status("Semua analisis selesai.")
            self.nb.select(self.tabs["117"])

        self.run_async(lambda: self.log.run_all(cfg, progress=self.progress), done, "Menjalankan semua analisis…")

    # ------------------------------------------------------------------ aksi: validasi & ekspor
    def run_compare(self):
        if not self.results:
            messagebox.showinfo("Belum ada hasil", "Jalankan analisis terlebih dahulu (mis. 'Jalankan semua analisis').")
            return
        self.tbl_cmp.set_data(compare_with_reference(self.results))
        for c, w in (("jawaban", 300), ("hasil aplikasi", 300), ("keterangan", 520)):
            if c in self.tbl_cmp._df.columns:
                self.tbl_cmp.tree.column(c, width=w)

    def run_crosscheck(self):
        if not self._need_log():
            return
        if not all(k in self.results for k in ("11.7 C", "11.7 D", "11.7 E", "11.15", "11.22")):
            messagebox.showinfo("Lengkapi analisis", "Jalankan semua analisis terlebih dahulu.")
            return
        cfg = self._cfg_or_alert()
        if not cfg:
            return

        def done(df):
            self.crosscheck = df
            self.tbl_cc.set_data(df)
            self.tbl_cc.tree.column("pembanding_pm4py", width=520)
            bad = int((df["status"] != "Cocok").sum())
            self.set_status("Verifikasi silang PM4Py: semua cocok." if bad == 0 else f"Verifikasi silang: {bad} baris BERBEDA.")

        self.run_async(lambda: self.log.crosscheck_with_pm4py(cfg, self.results, progress=self.progress), done,
                       "Verifikasi silang dengan PM4Py…")

    def _need_results(self):
        if not self.results:
            messagebox.showinfo("Belum ada hasil", "Jalankan analisis terlebih dahulu.")
            return False
        return True

    def _save(self, title, default, ext="csv"):
        return filedialog.asksaveasfilename(title=title, defaultextension=f".{ext}", initialfile=default,
                                            filetypes=[(ext.upper(), f"*.{ext}")])

    def export_summary(self):
        if not self._need_results():
            return
        p = self._save("Simpan ringkasan jawaban", "ringkasan_jawaban.csv")
        if p:
            exp.export_summary_csv(self.results, p)
            self.set_status(f"Tersimpan: {p}")

    def _pick_code(self):
        c = self.v_exp_sel.get()
        if not c or c not in self.results:
            messagebox.showinfo("Pilih analisis", "Pilih analisis pada daftar 'Analisis untuk ekspor'.")
            return None
        return c

    def export_cases(self):
        if not self._need_results():
            return
        c = self._pick_code()
        if c:
            p = self._save("Simpan daftar case terpilih", f"case_terpilih_{c.replace(' ', '_').replace('.', '_')}.csv")
            if p:
                exp.export_cases_csv(self.results[c], p)
                self.set_status(f"Tersimpan: {p}")

    def export_evidence(self):
        if not self._need_results():
            return
        c = self._pick_code()
        if c:
            if not len(self.results[c].evidence):
                messagebox.showinfo("Tidak ada bukti", f"{c} tidak memiliki tabel bukti event.")
                return
            p = self._save("Simpan bukti event", f"bukti_event_{c.replace(' ', '_').replace('.', '_')}.csv")
            if p:
                exp.export_evidence_csv(self.results[c], p)
                self.set_status(f"Tersimpan: {p}")

    def export_folder(self):
        if not self._need_results():
            return
        d = filedialog.askdirectory(title="Pilih folder tujuan ekspor")
        if d:
            made = exp.export_all_to_folder(self.results, d)
            self.set_status(f"{len(made)} file CSV tersimpan di {d}")
            messagebox.showinfo("Ekspor selesai", f"{len(made)} file CSV tersimpan di:\n{d}")

    def export_html(self):
        if not self._need_results():
            return
        p = self._save("Simpan laporan HTML", "laporan_latihan_bab11.html", "html")
        if p:
            html = exp.build_html_report(self.results, self.log.info, os.path.basename(self.log.path or ""),
                                         self.cfg_safe(), self.crosscheck)
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(html)
            self.set_status(f"Tersimpan: {p}")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
