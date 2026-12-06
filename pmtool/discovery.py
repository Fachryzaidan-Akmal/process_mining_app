from __future__ import annotations

import datetime as _dt
import math
import os
import pickle
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .eventlog import COL_ACT, COL_CASE, COL_TS, EventLog, fmt_num

Progress = Optional[Callable[[str], None]]

DEFAULT_SOUNDNESS_TIMEOUT = 120  # detik


class DiscoveryError(Exception):
    """Discovery/penyiapan log gagal (pesan ditampilkan apa adanya ke pengguna)."""


def pm4py_version() -> str:
    try:
        import pm4py
        return str(pm4py.__version__)
    except Exception:  # pragma: no cover
        return "tidak terpasang"


# --------------------------------------------------------------------------
# 1. Penyiapan log (SAMA untuk semua algoritma)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PrepOptions:
    lifecycle: str = "all"           # "all" = semua event; "complete" = hanya lifecycle complete
    max_cases: Optional[int] = None  # None = seluruh log; N = N case pertama menurut urutan di file

    def label(self) -> str:
        lc = "semua event" if self.lifecycle == "all" else "hanya event lifecycle=complete"
        sub = "seluruh log" if self.max_cases is None else f"SUBSET {self.max_cases} case pertama (urutan file)"
        return f"{sub}; {lc}"


@dataclass
class PreparedLog:
    elog: object                 # pm4py EventLog (dipakai ulang oleh discovery & semua metrik)
    n_cases: int
    n_events: int
    n_activities: int
    options: PrepOptions
    seconds: float = 0.0
    is_subset: bool = False
    source_n_cases: int = 0
    source_n_events: int = 0

    @property
    def label(self) -> str:
        return self.options.label()


def prepare_log(log: EventLog, options: PrepOptions | None = None, progress: Progress = None) -> PreparedLog:
    """Bangun log PM4Py dari EventLog umum. Urutan event: timestamp (seri: urutan file) — konsisten."""
    import pm4py
    options = options or PrepOptions()
    progress = progress or (lambda m: None)
    if options.lifecycle not in ("all", "complete"):
        raise DiscoveryError(f"Opsi lifecycle tidak dikenal: {options.lifecycle}")
    if options.max_cases is not None and int(options.max_cases) < 1:
        raise DiscoveryError("Jumlah case subset harus ≥ 1 (atau kosong untuk seluruh log).")
    t0 = time.perf_counter()
    d = log.df
    mask = np.ones(len(d), dtype=bool)
    if options.lifecycle == "complete":
        mask &= d["complete"].to_numpy()
    if options.max_cases is not None:
        mask &= (d["cid"].to_numpy() < int(options.max_cases))   # cid = urutan kemunculan case di file
    sub = d.loc[mask]
    if len(sub) == 0:
        raise DiscoveryError("Tidak ada event tersisa setelah preprocessing; longgarkan filter lifecycle/subset.")
    progress("Menyiapkan log untuk PM4Py…")
    pm = pd.DataFrame({
        COL_CASE: np.asarray(log.labels)[sub["cid"].to_numpy()],
        COL_ACT: sub["act"].astype(object).to_numpy(),
        COL_TS: sub["ts"].to_numpy(),
    })
    pm[COL_TS] = pd.to_datetime(pm[COL_TS], utc=True)
    try:
        elog = pm4py.convert_to_event_log(pm)
    except Exception as e:  # noqa: BLE001
        raise DiscoveryError(f"Konversi log ke format PM4Py gagal: {type(e).__name__}: {e}") from e
    return PreparedLog(
        elog=elog, n_cases=int(pm[COL_CASE].nunique()), n_events=int(len(pm)),
        n_activities=int(pm[COL_ACT].nunique()), options=options,
        seconds=time.perf_counter() - t0,
        is_subset=options.max_cases is not None and options.max_cases < log.n_cases,
        source_n_cases=log.n_cases, source_n_events=log.n_events,
    )


# --------------------------------------------------------------------------
# 2. Discovery
# --------------------------------------------------------------------------
ALGORITHMS = {
    "alpha": {"label": "Alpha Miner", "function": "pm4py.discover_petri_net_alpha(log)",
              "default_params": {}},
    "inductive": {"label": "Inductive Miner", "function": "pm4py.discover_petri_net_inductive(log, noise_threshold)",
                  "default_params": {"noise_threshold": 0.0}},
}


@dataclass
class DiscoveryResult:
    run_id: int
    started_at: str
    algorithm: str
    label: str
    params: dict
    pm4py_version: str
    prep: PreparedLog
    net: object
    im: object
    fm: object
    seconds: float
    stats: dict

    @property
    def params_text(self) -> str:
        return ", ".join(f"{k}={v}" for k, v in self.params.items()) if self.params else "default PM4Py"


_RUN_COUNTER = [0]


def net_stats(net, im, fm) -> dict:
    trans = list(net.transitions)
    silent = sum(1 for t in trans if t.label is None)
    return {
        "places": len(net.places), "transitions": len(trans), "visible_transitions": len(trans) - silent,
        "silent_transitions": silent, "arcs": len(net.arcs),
        "initial_marking": {str(p.name): int(n) for p, n in im.items()},
        "final_marking": {str(p.name): int(n) for p, n in fm.items()},
    }


def validate_params(algorithm: str, params: dict | None) -> dict:
    if algorithm not in ALGORITHMS:
        raise DiscoveryError(f"Algoritma tidak dikenal: {algorithm}")
    p = dict(ALGORITHMS[algorithm]["default_params"])
    p.update(params or {})
    if algorithm == "inductive":
        try:
            nt = float(p["noise_threshold"])
        except (TypeError, ValueError):
            raise DiscoveryError("noise_threshold harus berupa bilangan antara 0.0 dan 1.0.")
        if not (0.0 <= nt <= 1.0) or math.isnan(nt):
            raise DiscoveryError("noise_threshold harus berada dalam rentang 0.0 – 1.0.")
        p["noise_threshold"] = nt
    return p


def discover(prep: PreparedLog, algorithm: str, params: dict | None = None, progress: Progress = None) -> DiscoveryResult:
    """Jalankan satu algoritma discovery pada log yang telah disiapkan. Waktu = hanya pemanggilan PM4Py."""
    import pm4py
    progress = progress or (lambda m: None)
    p = validate_params(algorithm, params)
    spec = ALGORITHMS[algorithm]
    progress(f"Menjalankan {spec['label']}…")
    t0 = time.perf_counter()
    try:
        if algorithm == "alpha":
            net, im, fm = pm4py.discover_petri_net_alpha(prep.elog)
        else:
            net, im, fm = pm4py.discover_petri_net_inductive(prep.elog, noise_threshold=p["noise_threshold"])
    except Exception as e:  # noqa: BLE001
        raise DiscoveryError(f"{spec['label']} gagal: {type(e).__name__}: {e}") from e
    secs = time.perf_counter() - t0
    if net is None or im is None or fm is None:
        raise DiscoveryError(f"{spec['label']} tidak menghasilkan Petri net/marking yang valid.")
    _RUN_COUNTER[0] += 1
    return DiscoveryResult(
        run_id=_RUN_COUNTER[0], started_at=_dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        algorithm=algorithm, label=spec["label"], params=p, pm4py_version=pm4py_version(),
        prep=prep, net=net, im=im, fm=fm, seconds=secs, stats=net_stats(net, im, fm))


# --------------------------------------------------------------------------
# 3. Evaluasi: soundness + empat dimensi kualitas
# --------------------------------------------------------------------------
@dataclass
class MetricResult:
    key: str
    dimension: str
    function: str
    status: str                   # "OK" | "N/A"
    value: object = None          # float (metrik) atau "Sound"/"Not Sound"/"N/A" (soundness)
    message: str = ""
    seconds: float = 0.0
    extra: dict = field(default_factory=dict)

    @property
    def display_value(self) -> str:
        if self.key == "soundness":
            return str(self.value if self.value is not None else "N/A")
        if self.value is None:
            return "N/A"
        return fmt_num(float(self.value), 4)


METRIC_ORDER = ["soundness", "fitness", "precision", "generalization", "simplicity"]
METRIC_INFO = {
    "soundness": ("Correctness · Soundness", "pm4py.check_soundness(net, im, fm)"),
    "fitness": ("Fitness", "pm4py.fitness_token_based_replay(log, net, im, fm)  → log_fitness"),
    "precision": ("Precision", "pm4py.precision_token_based_replay(log, net, im, fm)"),
    "generalization": ("Generalization", "pm4py.generalization_tbr(log, net, im, fm)"),
    "simplicity": ("Simplicity", "pm4py.simplicity_petri_net(net, im, fm)"),
}


def parse_soundness_result(res):
    """Kembalikan (status_bool_atau_None, diagnostik_dict).

    Pada banyak versi PM4Py hasilnya TUPLE (bool, dict). Tuple TIDAK boleh dibaca sebagai truthy:
    status adalah elemen pertama.
    """
    if isinstance(res, tuple):
        status = res[0] if len(res) > 0 else None
        diag = res[1] if len(res) > 1 and isinstance(res[1], dict) else {}
    else:
        status, diag = res, {}
    if isinstance(status, (bool, np.bool_)):
        return bool(status), diag
    return None, diag


def compact_diagnostics(diag: dict) -> dict:
    """Ringkas diagnostik Woflan menjadi struktur kecil yang aman (picklable, mudah dibaca)."""
    out = {"messages": [], "dead_tasks": None, "uncovered_places": None}
    for k, v in (diag or {}).items():
        name = str(getattr(k, "value", k)).lower()
        try:
            if "diagnostic" in name and isinstance(v, (list, tuple)):
                out["messages"] = [str(m) for m in v]
            elif name == "dead_tasks":
                out["dead_tasks"] = [str(getattr(t, "label", None) or getattr(t, "name", t)) for t in v]
            elif name == "uncovered_places_s_component":
                out["uncovered_places"] = len(v)
        except Exception:  # noqa: BLE001
            continue
    return out


def _structural_note(net) -> str:
    try:
        from pm4py.analysis import check_is_workflow_net
        return ("Struktur: model " + ("ADALAH" if check_is_workflow_net(net) else "BUKAN")
                + " workflow net (pm4py.analysis.check_is_workflow_net).")
    except Exception:  # noqa: BLE001
        return ""


def _run_worker(net, im, fm, timeout: float):
    """Jalankan pmtool.soundness_worker sebagai subprocess. Kembalikan (status, diag, err, timed_out)."""
    if getattr(sys, "frozen", False):          # aplikasi ter-bundle: tidak bisa `-m`; jalankan langsung
        try:
            import pm4py
            st, dg = parse_soundness_result(pm4py.check_soundness(net, im, fm))
            return st, compact_diagnostics(dg), None, False
        except Exception as e:  # noqa: BLE001
            return None, None, f"{type(e).__name__}: {e}", False
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with tempfile.TemporaryDirectory(prefix="pmtool_sound_") as tmp:
        fin, fout = os.path.join(tmp, "in.pkl"), os.path.join(tmp, "out.pkl")
        try:
            with open(fin, "wb") as fh:
                pickle.dump((net, im, fm), fh)
            proc = subprocess.Popen([sys.executable, "-m", "pmtool.soundness_worker", fin, fout], env=env,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=root)
        except Exception as e:  # noqa: BLE001
            return None, None, f"Tidak dapat menjalankan pemeriksaan: {type(e).__name__}: {e}", False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            return None, None, None, True
        if not os.path.exists(fout):
            return None, None, f"proses pemeriksaan berhenti tanpa hasil (kode keluar {proc.returncode})", False
        with open(fout, "rb") as fh:
            msg = pickle.load(fh)
    if msg[0] == "ok":
        return msg[1], msg[2], None, False
    return None, None, msg[1], False


def check_soundness_isolated(net, im, fm, timeout: Optional[float] = DEFAULT_SOUNDNESS_TIMEOUT) -> MetricResult:
    """pm4py.check_soundness dalam proses terpisah agar bisa dihentikan bila terlalu lama.

    timeout=None → dijalankan langsung di proses ini.
    Hasil: Sound / Not Sound / N/A (+ alasan). Kegagalan TIDAK pernah diubah menjadi nilai lain.
    """
    key = "soundness"
    dim, fn = METRIC_INFO[key]
    t0 = time.perf_counter()
    status = diag = err = None
    timed_out = False
    if timeout is None:
        try:
            import pm4py
            status, diag = parse_soundness_result(pm4py.check_soundness(net, im, fm))
            diag = compact_diagnostics(diag)
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
    else:
        status, diag, err, timed_out = _run_worker(net, im, fm, float(timeout))
    secs = time.perf_counter() - t0
    note = _structural_note(net)

    if timed_out:
        msg = (f"Pemeriksaan dihentikan setelah {timeout:g} detik (ruang keadaan model terlalu besar untuk Woflan). "
               f"Soundness tidak dapat ditentukan — ini BUKAN berarti Sound maupun Not Sound. {note}")
        return MetricResult(key, dim, fn, "N/A", "N/A", msg.strip(), secs, {"timeout": True})
    if err is not None:
        return MetricResult(key, dim, fn, "N/A", "N/A", f"Pemeriksaan gagal: {err}. {note}".strip(), secs)
    if status is None:
        return MetricResult(key, dim, fn, "N/A", "N/A",
                            "Format hasil check_soundness tidak dikenali (status bukan Boolean). " + note, secs)
    msgs = (diag or {}).get("messages") or []
    parts = [m for m in msgs if m]
    if diag and diag.get("dead_tasks"):
        parts.append("Dead transition: " + ", ".join(diag["dead_tasks"][:8]))
    if diag and diag.get("uncovered_places"):
        parts.append(f"{diag['uncovered_places']} place tidak tercakup S-component")
    if note and not status:
        parts.append(note)
    return MetricResult(key, dim, fn, "OK", "Sound" if status else "Not Sound",
                        " ".join(parts) if parts else ("Tidak ada diagnostik tambahan."), secs,
                        {"diagnostics": diag})


def _finite(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _quality_call(key: str, dres: DiscoveryResult):
    import pm4py
    log, net, im, fm = dres.prep.elog, dres.net, dres.im, dres.fm
    extra = {}
    if key == "fitness":
        r = pm4py.fitness_token_based_replay(log, net, im, fm)
        if not isinstance(r, dict) or "log_fitness" not in r:
            raise ValueError("hasil tidak memuat 'log_fitness'")
        val = r["log_fitness"]
        for k in ("perc_fit_traces", "average_trace_fitness"):
            if k in r:
                extra[k] = _finite(r[k])
    elif key == "precision":
        val = pm4py.precision_token_based_replay(log, net, im, fm)
    elif key == "generalization":
        val = pm4py.generalization_tbr(log, net, im, fm)
    elif key == "simplicity":
        val = pm4py.simplicity_petri_net(net, im, fm)
    else:
        raise KeyError(key)
    return val, extra


def evaluate_metric(key: str, dres: DiscoveryResult, soundness_timeout: Optional[float] = DEFAULT_SOUNDNESS_TIMEOUT) -> MetricResult:
    """Hitung SATU dimensi untuk model `dres`. Gagal → N/A + penyebab (tidak pernah 0)."""
    if key == "soundness":
        return check_soundness_isolated(dres.net, dres.im, dres.fm, soundness_timeout)
    dim, fn = METRIC_INFO[key]
    t0 = time.perf_counter()
    try:
        val, extra = _quality_call(key, dres)
    except Exception as e:  # noqa: BLE001
        return MetricResult(key, dim, fn, "N/A", None, f"{type(e).__name__}: {e}", time.perf_counter() - t0)
    secs = time.perf_counter() - t0
    v = _finite(val)
    if v is None:
        return MetricResult(key, dim, fn, "N/A", None, f"PM4Py mengembalikan nilai tidak valid: {val!r}", secs)
    msg = ""
    if extra.get("perc_fit_traces") is not None:
        msg = f"perc_fit_traces = {fmt_num(extra['perc_fit_traces'], 2)}% (info tambahan dari hasil PM4Py)"
    return MetricResult(key, dim, fn, "OK", v, msg, secs, extra)


def evaluate_all(dres: DiscoveryResult, soundness_timeout: Optional[float] = DEFAULT_SOUNDNESS_TIMEOUT,
                 progress: Progress = None) -> list:
    progress = progress or (lambda m: None)
    out = []
    for key in METRIC_ORDER:
        progress(f"Menghitung {METRIC_INFO[key][0]}…")
        out.append(evaluate_metric(key, dres, soundness_timeout))
    return out


# --------------------------------------------------------------------------
# 4. Catatan eksekusi & interpretasi
# --------------------------------------------------------------------------
def run_record(dres: DiscoveryResult, metrics: list | None = None) -> dict:
    """Satu baris catatan eksekusi (versi PM4Py, parameter, jumlah case/event, waktu discovery, hasil)."""
    rec = {
        "run_id": dres.run_id, "waktu": dres.started_at, "algoritma": dres.label,
        "parameter": dres.params_text, "log": dres.prep.label,
        "case_dievaluasi": dres.prep.n_cases, "event_dievaluasi": dres.prep.n_events,
        "aktivitas": dres.prep.n_activities, "log_subset": "YA (eksperimen pengganti)" if dres.prep.is_subset else "tidak",
        "versi_pm4py": dres.pm4py_version, "waktu_discovery_detik": round(dres.seconds, 4),
        "places": dres.stats["places"], "transitions": dres.stats["transitions"], "arcs": dres.stats["arcs"],
        "soundness": "", "fitness": "", "precision": "", "generalization": "", "simplicity": "", "catatan_metrik": "",
    }
    if metrics:
        notes = []
        for m in metrics:
            rec[m.key] = m.display_value if m.status == "OK" else "N/A"
            if m.status != "OK":
                notes.append(f"{m.key}: {m.message}")
            elif m.key != "soundness":
                rec[m.key] = round(float(m.value), 6)
        rec["catatan_metrik"] = " | ".join(notes)
    return rec


METRIC_MEANING = {
    "soundness": ("Soundness (correctness): model sound bila (1) setiap kasus yang dimulai dapat selesai (option to complete), "
                  "(2) saat selesai tidak ada token tersisa selain di final marking (proper completion), dan (3) tidak ada "
                  "transisi yang mustahil dijalankan (no dead transitions). Model not sound dapat menjebak kasus (deadlock) "
                  "atau menyisakan token."),
    "fitness": ("Fitness: seberapa banyak perilaku yang tercatat di log dapat DIPUTAR ULANG oleh model. Nilai 1 = semua trace "
                "cocok sepenuhnya; makin rendah = makin banyak token hilang/sisa saat replay (model tidak mampu meniru log)."),
    "precision": ("Precision: seberapa kecil model membolehkan perilaku yang TIDAK pernah muncul di log. Nilai 1 = model hanya "
                  "membolehkan apa yang teramati; rendah = model terlalu longgar (mis. pola 'flower' yang membolehkan hampir "
                  "semua urutan)."),
    "generalization": ("Generalization: kemampuan model menerima perilaku sah yang belum teramati di log (tidak hanya menghafal log). "
                       "Mendekati 1 = bagian model sering dilalui sehingga cenderung general; rendah = banyak bagian yang jarang "
                       "dilalui (indikasi overfitting)."),
    "simplicity": ("Simplicity: seberapa sederhana struktur model (di PM4Py: berbasis derajat arc rata-rata, variant arc_degree). "
                   "Mendekati 1 = model ringkas dan mudah dibaca; rendah = banyak arc per node (rumit)."),
}


def interpret(dres: DiscoveryResult, metrics: list) -> list:
    """Interpretasi otomatis (heuristik) berdasarkan nilai yang dihitung. Kalimat definisi ada di METRIC_MEANING."""
    by = {m.key: m for m in metrics}
    lines = [f"Model: {dres.label} ({dres.params_text}) pada {dres.prep.n_cases} case / {dres.prep.n_events} event"
             + (" — SUBSET (eksperimen pengganti)" if dres.prep.is_subset else " — seluruh log")
             + f"; {dres.stats['places']} place, {dres.stats['transitions']} transition "
               f"({dres.stats['silent_transitions']} silent), {dres.stats['arcs']} arc."]
    s = by.get("soundness")
    if s:
        if s.value == "Sound":
            lines.append("• Soundness: SOUND — pemeriksaan PM4Py tidak menemukan deadlock, token sisa, maupun transisi mati.")
        elif s.value == "Not Sound":
            lines.append("• Soundness: NOT SOUND — " + (s.message or "lihat diagnostik") +
                         " Akibatnya model tidak menjamin setiap kasus dapat diselesaikan dengan benar; metrik kualitas "
                         "tetap dihitung tetapi sebaiknya dibaca dengan hati-hati.")
        else:
            lines.append("• Soundness: N/A — " + s.message)

    def val(k):
        m = by.get(k)
        return m.value if (m and m.status == "OK") else None

    for k, name in (("fitness", "Fitness"), ("precision", "Precision"), ("generalization", "Generalization"),
                    ("simplicity", "Simplicity")):
        m = by.get(k)
        if not m:
            continue
        if m.status == "OK":
            lines.append(f"• {name} = {fmt_num(m.value, 4)}  (skala 0–1; makin tinggi makin baik)")
        else:
            lines.append(f"• {name}: N/A — {m.message}")
    f, p = val("fitness"), val("precision")
    if f is not None and p is not None:
        if f >= 0.9 and p < 0.6:
            lines.append("• Pola (heuristik): fitness tinggi tetapi precision rendah — ciri model yang terlalu longgar "
                         "(overgeneralization), mirip pola 'flower'.")
        elif f < 0.8 and p >= 0.8:
            lines.append("• Pola (heuristik): precision tinggi tetapi fitness rendah — model terlalu ketat sehingga "
                         "banyak perilaku di log tidak dapat diputar ulang.")
        elif f >= 0.9 and p >= 0.8:
            lines.append("• Pola (heuristik): fitness dan precision sama-sama tinggi — model cukup seimbang.")
        else:
            lines.append("• Pola (heuristik): fitness dan precision keduanya belum tinggi — model belum menangkap log dengan baik.")
    return lines
