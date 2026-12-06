import pathlib
import re

import pandas as pd
import pytest

from pmtool import discovery as dv
from pmtool import petri_render as pr
from pmtool.eventlog import COL_ACT, COL_CASE, COL_LIFE, COL_TS, EventLog

T0 = pd.Timestamp("2020-01-01", tz="UTC")


def make_log(traces, lifecycle=None):
    rows = []
    for i, tr in enumerate(traces):
        for k, a in enumerate(tr):
            r = {COL_CASE: f"c{i}", COL_ACT: a, COL_TS: T0 + pd.Timedelta(minutes=10 * i + k)}
            if lifecycle:
                r[COL_LIFE] = lifecycle[i][k]
            rows.append(r)
    return EventLog.from_dataframe(pd.DataFrame(rows))


# proses sederhana dengan pilihan XOR: a -> (b | c) -> d
SIMPLE = [["a", "b", "d"], ["a", "c", "d"]] * 20 + [["a", "b", "d"]] * 5


@pytest.fixture(scope="module")
def prep():
    return dv.prepare_log(make_log(SIMPLE))


# ------------------------------------------------------------ penyiapan log
def test_prepare_log_ringkasan(prep):
    assert (prep.n_cases, prep.n_events, prep.n_activities) == (45, 135, 4)
    assert not prep.is_subset and "seluruh log" in prep.label


def test_subset_label_dan_identik_untuk_kedua_algoritma():
    log = make_log(SIMPLE)
    p1 = dv.prepare_log(log, dv.PrepOptions(max_cases=10))
    assert p1.n_cases == 10 and p1.is_subset and "SUBSET" in p1.label
    a = dv.discover(p1, "alpha")
    i = dv.discover(p1, "inductive")
    assert a.prep is i.prep and a.prep.n_events == i.prep.n_events      # log sama untuk keduanya


def test_filter_lifecycle_complete():
    log = make_log([["a", "a", "b"]], lifecycle=[["start", "complete", "complete"]])
    assert dv.prepare_log(log, dv.PrepOptions("all")).n_events == 3
    assert dv.prepare_log(log, dv.PrepOptions("complete")).n_events == 2


def test_prepare_opsi_tidak_valid():
    log = make_log(SIMPLE)
    with pytest.raises(dv.DiscoveryError):
        dv.prepare_log(log, dv.PrepOptions(max_cases=0))
    with pytest.raises(dv.DiscoveryError):
        dv.prepare_log(log, dv.PrepOptions(lifecycle="aneh"))


# ------------------------------------------------------------ discovery
def test_alpha_default_dan_inductive_noise_nol(prep):
    a = dv.discover(prep, "alpha")
    i = dv.discover(prep, "inductive")
    assert a.params == {} and a.params_text == "default PM4Py"
    assert i.params == {"noise_threshold": 0.0}
    for d in (a, i):
        assert len(d.im) == 1 and len(d.fm) == 1 and d.stats["places"] > 0
        assert d.seconds >= 0 and d.pm4py_version == dv.pm4py_version()
    assert {t.label for t in a.net.transitions} == {"a", "b", "c", "d"}


@pytest.mark.parametrize("bad", ["1.5", "-0.1", "abc", "nan"])
def test_noise_threshold_tidak_valid(bad):
    with pytest.raises(dv.DiscoveryError):
        dv.validate_params("inductive", {"noise_threshold": bad})


def test_algoritma_tidak_dikenal(prep):
    with pytest.raises(dv.DiscoveryError):
        dv.discover(prep, "heuristic")


def test_kegagalan_pm4py_dilaporkan(prep, monkeypatch):
    import pm4py
    monkeypatch.setattr(pm4py, "discover_petri_net_alpha", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(dv.DiscoveryError, match="boom"):
        dv.discover(prep, "alpha")


# ------------------------------------------------------------ soundness & metrik
def test_parse_soundness_tuple_bukan_truthy():
    assert dv.parse_soundness_result((False, {"x": 1}))[0] is False       # tuple tidak boleh dibaca True
    assert dv.parse_soundness_result((True, {}))[0] is True
    assert dv.parse_soundness_result(True)[0] is True
    assert dv.parse_soundness_result(("sound?", {}))[0] is None
    assert dv.parse_soundness_result(None)[0] is None


def test_soundness_sound_dan_not_sound(prep):
    i = dv.discover(prep, "inductive")
    m = dv.evaluate_metric("soundness", i, soundness_timeout=None)
    assert m.status == "OK" and m.value == "Sound"
    bad = dv.discover(dv.prepare_log(make_log([["a", "b"], ["b", "c"], ["c", "a"]])), "alpha")
    m2 = dv.evaluate_metric("soundness", bad, soundness_timeout=None)
    assert m2.value in ("Not Sound", "N/A") and m2.status in ("OK", "N/A")


def test_soundness_subprocess_dengan_timeout(prep):
    i = dv.discover(prep, "inductive")
    m = dv.evaluate_metric("soundness", i, soundness_timeout=120)
    assert m.value == "Sound"
    t = dv.check_soundness_isolated(i.net, i.im, i.fm, timeout=0.001)     # sengaja terlalu singkat
    assert t.status == "N/A" and t.value == "N/A" and "dihentikan" in t.message


def test_empat_metrik_dalam_rentang_dan_deterministik(prep):
    d = dv.discover(prep, "inductive")
    ms = {m.key: m for m in dv.evaluate_all(d, None)}
    for k in ("fitness", "precision", "generalization", "simplicity"):
        assert ms[k].status == "OK" and 0.0 <= ms[k].value <= 1.0, k
    assert ms["fitness"].value == pytest.approx(1.0)            # inductive noise 0 -> memutar ulang seluruh log
    again = {m.key: m for m in dv.evaluate_all(d, None)}
    assert all(ms[k].value == again[k].value for k in ms)


def test_metrik_dihitung_lewat_fungsi_pm4py(prep, monkeypatch):
    """Nilai harus berasal dari fungsi PM4Py: ganti fungsi -> nilai ikut berubah."""
    import pm4py
    d = dv.discover(prep, "inductive")
    monkeypatch.setattr(pm4py, "fitness_token_based_replay", lambda *a, **k: {"log_fitness": 0.1234})
    monkeypatch.setattr(pm4py, "precision_token_based_replay", lambda *a, **k: 0.2345)
    monkeypatch.setattr(pm4py, "generalization_tbr", lambda *a, **k: 0.3456)
    monkeypatch.setattr(pm4py, "simplicity_petri_net", lambda *a, **k: 0.4567)
    got = {k: dv.evaluate_metric(k, d).value for k in ("fitness", "precision", "generalization", "simplicity")}
    assert got == {"fitness": 0.1234, "precision": 0.2345, "generalization": 0.3456, "simplicity": 0.4567}


def test_metrik_gagal_menjadi_na_bukan_nol(prep, monkeypatch):
    import pm4py
    d = dv.discover(prep, "inductive")
    monkeypatch.setattr(pm4py, "precision_token_based_replay", lambda *a, **k: (_ for _ in ()).throw(ValueError("tidak bisa")))
    monkeypatch.setattr(pm4py, "generalization_tbr", lambda *a, **k: float("nan"))
    monkeypatch.setattr(pm4py, "fitness_token_based_replay", lambda *a, **k: {"tanpa_kunci": 1})
    p = dv.evaluate_metric("precision", d)
    g = dv.evaluate_metric("generalization", d)
    f = dv.evaluate_metric("fitness", d)
    for m in (p, g, f):
        assert m.status == "N/A" and m.value is None and m.display_value == "N/A" and m.message
    assert "tidak bisa" in p.message


def test_catatan_eksekusi_dan_interpretasi(prep):
    d = dv.discover(prep, "inductive")
    ms = dv.evaluate_all(d, None)
    rec = dv.run_record(d, ms)
    for k in ("versi_pm4py", "parameter", "case_dievaluasi", "event_dievaluasi", "waktu_discovery_detik", "fitness"):
        assert rec[k] not in ("", None), k
    assert rec["case_dievaluasi"] == 45 and rec["log_subset"] == "tidak"
    txt = "\n".join(dv.interpret(d, ms))
    assert "Fitness" in txt and "SOUND" in txt.upper()


# ------------------------------------------------------------ render
def test_render_native_svg_png(prep, tmp_path):
    d = dv.discover(prep, "inductive")
    lay = pr.compute_layout(d.net, d.im, d.fm)
    kinds = {p["t"] for p in lay.prims}
    assert {"circle", "rect", "line", "text"} <= kinds
    svg = tmp_path / "m.svg"
    png = tmp_path / "m.png"
    assert pr.export_image(d.net, d.im, d.fm, str(svg), "native") == "native"
    assert pr.export_image(d.net, d.im, d.fm, str(png), "native") == "native"
    assert svg.read_text().startswith("<svg") and "</svg>" in svg.read_text() and "marker-end" in svg.read_text()
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    labels = {p["text"] for p in lay.prims if p["t"] == "text"}
    assert {"a", "b", "c", "d"} <= labels and "start" in labels and "end" in labels   # marking terbaca


@pytest.mark.skipif(not pr.graphviz_available(), reason="Graphviz tidak terpasang")
def test_render_graphviz_via_pm4py(prep, tmp_path):
    d = dv.discover(prep, "alpha")
    for ext in ("png", "svg"):
        p = tmp_path / f"g.{ext}"
        assert pr.export_image(d.net, d.im, d.fm, str(p), "graphviz") == "graphviz"
        assert p.stat().st_size > 500


def test_render_ekstensi_salah(prep, tmp_path):
    d = dv.discover(prep, "alpha")
    with pytest.raises(pr.RenderError):
        pr.export_image(d.net, d.im, d.fm, str(tmp_path / "x.jpg"))


# ------------------------------------------------------------ general-purpose: tanpa hard-code
def test_komponen_umum_tanpa_nama_aktivitas_berkas_atau_hasil_tertanam():
    root = pathlib.Path(__file__).resolve().parents[1] / "pmtool"
    forbidden = [r"O_Accepted", r"O_Refused", r"O_Cancelled", r"Assess", r"Sepsis", r"BPIC", r"ER Registration",
                 r"\.xes[\"']", r"Release [A-E]"]
    for fn in ("eventlog.py", "discovery.py", "petri_render.py", "petri_view.py", "discovery_panel.py", "soundness_worker.py"):
        src = (root / fn).read_text(encoding="utf-8")
        for pat in forbidden:
            assert not re.search(pat, src), f"{fn} memuat '{pat}'"


def test_log_dengan_aktivitas_lain_juga_berjalan():
    log = make_log([["mulai", "proses", "selesai"], ["mulai", "periksa", "proses", "selesai"]] * 10)
    p = dv.prepare_log(log)
    for algo in ("alpha", "inductive"):
        d = dv.discover(p, algo)
        ms = dv.evaluate_all(d, None)
        assert {m.key for m in ms} == set(dv.METRIC_ORDER)
