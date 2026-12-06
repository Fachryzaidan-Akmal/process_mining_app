import os, sys, time, pathlib, tkinter as tk
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pmtool.gui import App

xes = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "/tmp/shots"
os.makedirs(out, exist_ok=True)
root = tk.Tk()
app = App(root)

def pump(timeout=600):
    t = time.time()
    root.update()
    while app.busy and time.time() - t < timeout:
        root.update(); time.sleep(0.05)
    for _ in range(10):
        root.update(); time.sleep(0.02)

def shot(name):
    from PIL import ImageGrab
    root.update(); time.sleep(0.2); root.update()
    x, y, w, h = root.winfo_rootx(), root.winfo_rooty(), root.winfo_width(), root.winfo_height()
    ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=os.environ.get("DISPLAY")).save(f"{out}/{name}.png")

app.load_file(xes); pump()
assert app.log is not None, "impor gagal"
shot("1_dataset")
app.nb.select(app.tabs["overview"]); shot("2_overview")
app.run_all(); pump()
assert len(app.results) == 8, list(app.results)
app.nb.select(app.tabs["117"])
app.tbl_117.tree.selection_set("4"); app.tbl_117.tree.event_generate("<<TreeviewSelect>>"); root.update()
shot("3_ex117")
app.nb.select(app.tabs["1115"]); shot("4_ex1115")
app.nb.select(app.tabs["1122"])
app.tbl_1122.tree.selection_set("0"); app.tbl_1122.tree.event_generate("<<TreeviewSelect>>"); root.update()
shot("5_ex1122")
app.nb.select(app.tabs["explorer"])
app.tbl_exp.tree.selection_set("0"); app.tbl_exp.tree.event_generate("<<TreeviewSelect>>"); root.update()
shot("6_explorer")
app.run_crosscheck(); pump()
app.nb.select(app.tabs["export"]); shot("7_export")
cid = app.results["11.22"].case_ids[0]
app.open_case(cid, "11.22"); root.update(); time.sleep(0.3); root.update()
top = [w for w in root.winfo_children() if isinstance(w, tk.Toplevel)][-1]
x, y, w, h = top.winfo_rootx(), top.winfo_rooty(), top.winfo_width(), top.winfo_height()
from PIL import ImageGrab
ImageGrab.grab(bbox=(x, y, x + w, y + h), xdisplay=os.environ.get("DISPLAY")).save(f"{out}/8_detail.png")
print("OK")
