import os, sys, time, pathlib, tempfile, tkinter as tk
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from tkinter import filedialog, messagebox
from pmtool.gui import App

xes = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/shots2"
os.makedirs(out, exist_ok=True)
tmp = tempfile.mkdtemp()
root = tk.Tk(); root.geometry("1280x820")
app = App(root)
msgs = []
messagebox.showinfo = lambda *a, **k: msgs.append(("info", a))
messagebox.showerror = lambda *a, **k: msgs.append(("error", a))
messagebox.showwarning = lambda *a, **k: msgs.append(("warn", a))
saved = []
def fake_save(**kw):
    p = os.path.join(tmp, kw.get("initialfile") or ("out" + kw.get("defaultextension", ".png")))
    saved.append(p); return p
filedialog.asksaveasfilename = fake_save
filedialog.askdirectory = lambda **k: tmp

def pump(timeout=900):
    t = time.time(); root.update()
    while app.busy and time.time() - t < timeout:
        root.update(); time.sleep(0.05)
    for _ in range(15):
        root.update(); time.sleep(0.02)

def shot(name):
    from PIL import ImageGrab
    root.update(); time.sleep(0.3); root.update()
    x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
    ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=os.environ.get("DISPLAY")).save(f"{out}/{name}.png")

def enabled(b): return str(b["state"]) == "normal"
assert not any(enabled(b) for b in app.buttons_need_log), "sebelum impor: tombol analisis harus nonaktif"
app.load_file(xes); pump()
assert app.log is not None
assert all(enabled(b) for b in app.buttons_need_log), "setelah impor: semua tombol analisis harus aktif"
print("BUTTONS enabled after load:", len(app.buttons_need_log))
app.nb.select(app.tabs["dataset"]); shot("1_dataset")
d = app.disc
app.nb.select(app.tabs["discovery"])

# --- Alpha Miner via Graphviz (PM4Py) ---
d.v_algo.set("Alpha Miner"); d._algo_changed(); d.v_timeout.set("15"); d.v_render.set("Graphviz (PM4Py)")
d.run_discovery(True); pump()
assert d.current.algorithm == "alpha" and d.metrics
print("ALPHA", [(m.key, m.display_value, m.status) for m in d.metrics])
shot("2_alpha_graphviz")

# --- Inductive Miner, renderer bawaan; discovery dulu lalu evaluasi ---
d.v_algo.set("Inductive Miner"); d._algo_changed(); d.v_noise.set("0.0"); d.v_render.set("Bawaan (tanpa Graphviz)")
d.run_discovery(False); pump()
assert d.current.algorithm == "inductive" and d.metrics is None and not d.tv.get_children(), "hasil lama harus bersih"
d.run_evaluate(); pump()
print("INDUCTIVE", [(m.key, m.display_value, m.status) for m in d.metrics])
shot("3_inductive_native")

# --- parameter tidak valid: peringatan, tidak ada hasil usang ---
d.v_noise.set("1.7"); n0 = len(d.history); d.run_discovery(False); pump()
assert msgs[-1][0] == "warn" and len(d.history) == n0
d.v_noise.set("0.0")

# --- ekspor Tahap 2 lewat GUI ---
d.run_discovery(True); pump()
d.viewer.export("png"); d.viewer.export("svg"); d.export_model(); d.export_history("csv"); d.export_history("json")

# --- Tahap 1 tetap berfungsi + ekspor Tahap 1 lewat GUI ---
app.run_all(); pump(); assert len(app.results) >= 7, list(app.results)
app.v_exp_sel.set(list(app.results)[2])
app.export_summary(); app.export_cases(); app.export_evidence(); app.export_folder(); app.export_html()
app.run_compare(); app.nb.select(app.tabs["export"]); shot("4_export_stage1")
for p in saved:
    assert os.path.getsize(p) > 0, p
print("EXPORT", sorted({os.path.basename(p) for p in saved}))
print("FOLDER", sorted(os.listdir(tmp))[:6], "...")
errs = [m for m in msgs if m[0] == "error"]
assert not errs, errs
print("OK")
