from __future__ import annotations

import datetime as _dt
import html
import os

import pandas as pd

from .engine import AnalysisResult, compare_with_reference


def _csv(df: pd.DataFrame, path: str):
    df.to_csv(path, index=False, encoding="utf-8-sig")   # utf-8-sig: terbaca benar di Excel


def summary_frame(results: dict) -> pd.DataFrame:
    return pd.DataFrame([r.summary_row() for r in results.values()])


def export_summary_csv(results: dict, path: str):
    _csv(summary_frame(results), path)


def export_cases_csv(result: AnalysisResult, path: str):
    """Daftar case terpilih + metrik per case + aturan filter (kolom pertama)."""
    df = result.per_case.copy()
    for c in ("start", "end"):
        if c in df.columns:
            df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d %H:%M:%S")
    df.insert(0, "kode", result.code)
    _csv(df, path)


def export_evidence_csv(result: AnalysisResult, path: str):
    ev = result.evidence.copy()
    ev.insert(0, "kode", result.code)
    _csv(ev, path)


def export_all_to_folder(results: dict, folder: str, log_name: str = "") -> list:
    """Ekspor ringkasan + daftar case + bukti untuk semua analisis; kembalikan daftar file."""
    os.makedirs(folder, exist_ok=True)
    made = []
    p = os.path.join(folder, "ringkasan_jawaban.csv")
    export_summary_csv(results, p)
    made.append(p)
    for code, r in results.items():
        safe = code.replace(" ", "_").replace(".", "_")
        p1 = os.path.join(folder, f"case_terpilih_{safe}.csv")
        export_cases_csv(r, p1)
        made.append(p1)
        if len(r.evidence):
            p2 = os.path.join(folder, f"bukti_event_{safe}.csv")
            export_evidence_csv(r, p2)
            made.append(p2)
    p = os.path.join(folder, "validasi_vs_materi.csv")
    _csv(compare_with_reference(results), p)
    made.append(p)
    return made


def build_html_report(results: dict, log_info: dict, file_name: str, cfg, crosscheck: pd.DataFrame | None = None) -> str:
    esc = html.escape
    cmp_ = compare_with_reference(results)
    sm = summary_frame(results)[["kode", "pertanyaan", "jawaban", "jumlah_case", "denominator_case",
                                 "persentase", "mean_cycle_time_hari"]]
    rules = "".join(f"<li><b>{esc(r.code)}</b>: {esc(r.rule)}</li>" for r in results.values())
    notes = "".join(f"<li><b>{esc(r.code)}</b>: {esc(n)}</li>" for r in results.values() for n in r.notes)
    cc = ""
    if crosscheck is not None and len(crosscheck):
        cc = "<h2>Verifikasi silang dengan filter PM4Py</h2>" + crosscheck.to_html(index=False, border=0)
    return f"""<!doctype html><html lang="id"><head><meta charset="utf-8">
<title>Laporan Analisis BPIC17</title>
<style>body{{font-family:Segoe UI,Arial,sans-serif;margin:2rem auto;max-width:1100px;color:#222}}
table{{border-collapse:collapse;width:100%;margin:.6rem 0}}th,td{{border:1px solid #ccc;padding:5px 8px;font-size:.9rem;text-align:left}}
th{{background:#eef2f7}}h1{{font-size:1.5rem}}h2{{font-size:1.15rem;margin-top:1.6rem}}.m{{color:#666;font-size:.85rem}}</style></head><body>
<h1>Laporan Analisis Event Log BPIC17 – Latihan Bab 11</h1>
<p class="m">Dibuat: {_dt.datetime.now():%Y-%m-%d %H:%M} · File: {esc(file_name)} ·
Event dibaca: {log_info.get('n_raw_events', '?')}</p>
<h2>Ringkasan jawaban</h2>{sm.to_html(index=False, border=0)}
<h2>Aturan / filter yang digunakan</h2><ul>{rules}</ul>
<h2>Perbandingan dengan materi latihan</h2>{cmp_.to_html(index=False, border=0)}
{cc}
<h2>Catatan</h2><ul>{notes}</ul>
<p class="m">Parameter aktivitas: Accepted={esc(cfg.act_accepted)}, Refused={esc(cfg.act_refused)},
Cancelled={esc(cfg.act_cancelled)}, Fraud={esc(cfg.act_fraud)}, min. occurrence={cfg.min_occurrences}.
Pencocokan nama aktivitas tidak peka huruf besar/kecil.</p>
</body></html>"""


# ---------------------------------------------------------------- Tahap 2: catatan eksekusi & hasil model
def export_runs_csv(history: list, path: str):
    """Catatan eksekusi (versi PM4Py, parameter, jumlah case/event, waktu discovery, hasil metrik)."""
    _csv(pd.DataFrame(history), path)


def export_runs_json(history: list, path: str):
    import json
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(history, fh, ensure_ascii=False, indent=2, default=str)


def export_model_result_csv(dres, metrics: list, path: str):
    """Hasil satu model: tiap dimensi dengan fungsi PM4Py, nilai, status, penyebab N/A, waktu."""
    rows = [{
        "algoritma": dres.label, "parameter": dres.params_text, "versi_pm4py": dres.pm4py_version,
        "case_dievaluasi": dres.prep.n_cases, "event_dievaluasi": dres.prep.n_events,
        "log": dres.prep.label, "waktu_discovery_detik": round(dres.seconds, 4),
        "dimensi": m.dimension, "fungsi_pm4py": m.function,
        "hasil": m.display_value if m.status == "OK" else "N/A",
        "status": m.status, "keterangan": m.message, "waktu_hitung_detik": round(m.seconds, 4),
    } for m in metrics]
    _csv(pd.DataFrame(rows), path)
