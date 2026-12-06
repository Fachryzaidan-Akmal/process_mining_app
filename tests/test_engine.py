import math

import pandas as pd
import pytest

from pmtool.engine import (
    AnalysisConfig, AnalysisError, Chapter11Log, EventLog, LogImportError,
    COL_ACT, COL_CASE, COL_LIFE, COL_RES, COL_TS, compare_with_reference,
)

T0 = pd.Timestamp("2016-01-01 00:00:00", tz="UTC")
CFG = AnalysisConfig()
FR = "W_Assess potential fraud"   # ejaan seperti di BPIC17 (p kecil)


def make_log(traces: dict, lifecycle=True, resource=True) -> Chapter11Log:
    """traces: {case_id: [(activity, lifecycle, resource, menit_sejak_awal), ...]}"""
    rows = []
    for cid, evs in traces.items():
        for act, life, res, minute in evs:
            r = {COL_CASE: cid, COL_ACT: act, COL_TS: T0 + pd.Timedelta(minutes=minute)}
            if lifecycle:
                r[COL_LIFE] = life
            if resource:
                r[COL_RES] = res
            rows.append(r)
    return Chapter11Log.from_dataframe(pd.DataFrame(rows))


def ids(res):
    return set(res.case_ids)


# ---------------------------------------------------------------- 11.7
def test_accepted_dua_kali_dihitung_satu_kali():
    log = make_log({"c1": [("A_x", "complete", "u", 0), ("O_Accepted", "complete", "u", 10),
                           ("O_Accepted", "complete", "u", 20)],
                    "c2": [("A_x", "complete", "u", 0)]})
    c = log.run_11_7(CFG)[2]
    assert c.n_cases == 1 and ids(c) == {"c1"}


def test_cancelled_di_tengah_bukan_canceled():
    log = make_log({"mid": [("O_Cancelled", "complete", "u", 0), ("A_x", "complete", "u", 5)],
                    "end": [("A_x", "complete", "u", 0), ("O_Cancelled", "complete", "u", 5)]})
    e = log.run_11_7(CFG)[4]
    assert ids(e) == {"end"}
    assert e.extra["contains_cancelled"] == 2 and e.extra["contains_but_continued"] == 1


def test_refused_dan_accepted_lolos_keduanya():
    log = make_log({"both": [("O_Refused", "complete", "u", 0), ("O_Accepted", "complete", "u", 5)],
                    "only_r": [("O_Refused", "complete", "u", 0)]})
    r = log.run_11_7(CFG)
    assert ids(r[2]) == {"both"} and ids(r[3]) == {"both", "only_r"}
    assert r[2].extra["overlap_with_D"] == 1


def test_jumlah_case_dan_mean_cycle_time():
    log = make_log({"a": [("X", "complete", "u", 0), ("Y", "complete", "u", 1440)],      # 1 hari
                    "b": [("X", "complete", "u", 0), ("Y", "complete", "u", 4320)],      # 3 hari
                    "c": [("X", "complete", "u", 100)]})                                  # 0 hari
    A, B = log.run_11_7(CFG)[:2]
    assert A.n_cases == 3
    assert B.mean_days == pytest.approx((1 + 3 + 0) / 3)


def test_mean_cycle_time_kelompok_hanya_case_terpilih():
    log = make_log({"a": [("X", "complete", "u", 0), ("O_Accepted", "complete", "u", 1440)],
                    "b": [("X", "complete", "u", 0), ("Y", "complete", "u", 10 * 1440)]})
    c = log.run_11_7(CFG)[2]
    assert c.n_cases == 1 and c.mean_days == pytest.approx(1.0)


def test_nama_aktivitas_tidak_peka_huruf_besar_kecil():
    log = make_log({"a": [(FR, "complete", "u1", 0), (FR, "complete", "u1", 5)]})
    assert log.run_11_15(CFG).n_cases == 1   # cfg: "W_Assess Potential Fraud"


def test_urutan_event_mengikuti_timestamp_bukan_urutan_baris():
    # baris di file terbalik: Cancelled (menit 5) tertulis lebih dulu dari Accepted (menit 1)
    log = make_log({"c": [("O_Cancelled", "complete", "u", 5), ("O_Accepted", "complete", "u", 1)]})
    assert log.run_11_22(CFG).n_cases == 0       # Accepted lebih awal secara waktu
    assert ids(log.run_11_7(CFG)[4]) == {"c"}    # event terakhir = Cancelled


# ---------------------------------------------------------------- 11.15
def test_dijadwalkan_dua_kali_complete_sekali_tidak_lolos():
    log = make_log({"c": [(FR, "schedule", None, 0), (FR, "schedule", None, 1),
                          (FR, "complete", "u1", 5)]})
    r = log.run_11_15(CFG)
    assert r.n_cases == 0
    assert r.extra["n_any_lifecycle"] == 1       # dihitung Disco-style bila semua lifecycle ikut


def test_dua_complete_resource_beda_lolos_1115_tidak_1118():
    log = make_log({"c": [(FR, "complete", "u1", 0), (FR, "complete", "u2", 5)]})
    assert log.run_11_15(CFG).n_cases == 1
    r18 = log.run_11_18(CFG)
    assert r18.n_cases == 0 and r18.extra["n_diff_resource"] == 1


def test_dua_complete_resource_sama_lolos_keduanya():
    log = make_log({"c": [(FR, "start", "u1", 0), (FR, "complete", "u1", 5), (FR, "complete", "u1", 9)]})
    assert log.run_11_15(CFG).n_cases == 1
    r18 = log.run_11_18(CFG)
    assert r18.n_cases == 1
    assert r18.extra["resource_table"].iloc[0].to_dict() == {
        "case_id": "c", "resource": "u1", "n_complete_oleh_resource": 2}
    assert len(r18.evidence) == 2


def test_resource_kosong_tidak_dianggap_sama():
    log = make_log({"c": [(FR, "complete", None, 0), (FR, "complete", None, 5)],
                    "d": [(FR, "complete", "  ", 0), (FR, "complete", "", 5)]})
    assert log.run_11_15(CFG).n_cases == 2
    r18 = log.run_11_18(CFG)
    assert r18.n_cases == 0 and r18.extra["n_complete_tanpa_resource"] == 4


def test_tiga_complete_dua_resource_sama_satu_beda():
    log = make_log({"c": [(FR, "complete", "u1", 0), (FR, "complete", "u2", 5), (FR, "complete", "u1", 9)]})
    r18 = log.run_11_18(CFG)
    assert r18.n_cases == 1
    assert len(r18.evidence) == 2 and set(r18.evidence["resource"]) == {"u1"}


def test_kemunculan_di_case_berbeda_tidak_dijumlahkan():
    log = make_log({"a": [(FR, "complete", "u1", 0)], "b": [(FR, "complete", "u1", 0)]})
    assert log.run_11_15(CFG).n_cases == 0


# ---------------------------------------------------------------- 11.22
def test_cancelled_lalu_aktivitas_lain_lalu_accepted_lolos():
    log = make_log({"c": [("O_Cancelled", "complete", "u", 0), ("A_x", "complete", "u", 5),
                          ("O_Accepted", "complete", "u", 9)],
                    "d": [("O_Accepted", "complete", "u", 0), ("O_Cancelled", "complete", "u", 5)],
                    "e": [("O_Cancelled", "complete", "u", 0)]})
    r = log.run_11_22(CFG)
    assert ids(r) == {"c"}
    assert r.percent == pytest.approx(100 / 3)
    assert r.denominator == 3
    p = r.extra["pairs"].iloc[0]
    assert (p["cancelled_no"], p["accepted_no"], p["event_di_antaranya"]) == (1, 3, 1)
    assert r.extra["both_not_after"] == 1       # kasus 'd'


def test_accepted_mendahului_cancelled_tanpa_accepted_sesudahnya_tidak_lolos():
    log = make_log({"d": [("O_Accepted", "complete", "u", 0), ("O_Cancelled", "complete", "u", 5)]})
    r = log.run_11_22(CFG)
    assert r.n_cases == 0 and not r.extra["exists"] and "Tidak ada" in r.answer


def test_accepted_sebelum_dan_sesudah_cancelled_lolos():
    log = make_log({"c": [("O_Accepted", "complete", "u", 0), ("O_Cancelled", "complete", "u", 5),
                          ("O_Accepted", "complete", "u", 9)]})
    r = log.run_11_22(CFG)
    assert r.n_cases == 1
    assert r.extra["pairs"].iloc[0]["accepted_no"] == 3      # accepted pertama SESUDAH cancelled


def test_1122_tidak_sama_dengan_11_7E():
    log = make_log({"x": [("O_Cancelled", "complete", "u", 0), ("O_Accepted", "complete", "u", 5)],
                    "y": [("A", "complete", "u", 0), ("O_Cancelled", "complete", "u", 5)]})
    assert ids(log.run_11_22(CFG)) == {"x"}
    assert ids(log.run_11_7(CFG)[4]) == {"y"}


# ---------------------------------------------------------------- validasi & lain-lain
def test_atribut_wajib_hilang_pesan_jelas():
    df = pd.DataFrame({COL_CASE: ["a"], COL_ACT: ["x"]})
    with pytest.raises(LogImportError) as e:
        Chapter11Log.from_dataframe(df)
    assert COL_TS in str(e.value)


def test_event_log_kosong():
    with pytest.raises(LogImportError):
        Chapter11Log.from_dataframe(pd.DataFrame())


def test_tanpa_lifecycle_semua_dianggap_complete():
    log = make_log({"c": [(FR, None, "u1", 0), (FR, None, "u1", 5)]}, lifecycle=False)
    assert log.info["has_lifecycle"] is False
    assert log.run_11_15(CFG).n_cases == 1


def test_tanpa_resource_1118_error_jelas():
    log = make_log({"c": [(FR, "complete", None, 0), (FR, "complete", None, 5)]}, resource=False)
    with pytest.raises(AnalysisError):
        log.run_11_18(CFG)


def test_aktivitas_tidak_ada_memberi_saran():
    log = make_log({"c": [("O_Accepted", "complete", "u", 0)]})
    r = log.run_11_7(CFG)[3]     # O_Refused tidak ada
    assert r.n_cases == 0 and any("tidak ditemukan" in n for n in r.notes)
    assert "O_Accepted" in log.suggest_activity("O_Acepted")


def test_event_tanpa_timestamp_dibuang_dengan_peringatan():
    df = pd.DataFrame({COL_CASE: ["a", "a", "b"], COL_ACT: ["x", "y", "z"],
                       COL_TS: [T0, pd.NaT, T0]})
    log = Chapter11Log.from_dataframe(df)
    assert log.n_events == 2 and any("dibuang" in w for w in log.info["warnings"])


def test_case_profile_dan_case_events():
    log = make_log({"c": [("O_Cancelled", "complete", "u", 0), (FR, "complete", "u1", 3),
                          (FR, "complete", "u1", 4), ("O_Accepted", "complete", "u", 9)]})
    prof = {k.split()[0] + " " + k.split()[1]: v for k, v, _ in log.case_profile("c", CFG)}
    assert prof["11.7 C"] and not prof["11.7 D"] and not prof["11.7 E"]
    assert prof["11.15 W_Assess"] and prof["11.18 ≥2×"] and prof["11.22 O_Cancelled"]
    ev = log.case_events("c")
    assert list(ev["no"]) == [1, 2, 3, 4] and ev["activity"].iloc[0] == "O_Cancelled"
    with pytest.raises(KeyError):
        log.case_events("zzz")


def test_compare_with_reference_status():
    log = make_log({"c": [("X", "complete", "u", 0)]})
    cmp_ = compare_with_reference(log.run_all(CFG))
    assert set(cmp_["status"]) <= {"Sesuai", "Berbeda", "Tidak ada acuan"}
    assert cmp_.loc[cmp_["kode"] == "11.22", "status"].iloc[0] == "Tidak ada acuan"
    assert cmp_.loc[cmp_["kode"] == "11.7 A", "status"].iloc[0] == "Berbeda"   # 1 case != 31.509


# ---------------------------------------------------------------- verifikasi silang PM4Py
def test_crosscheck_pm4py_cocok_pada_log_campuran():
    log = make_log({
        "1": [("O_Accepted", "complete", "u", 0), ("O_Accepted", "complete", "u", 3)],
        "2": [("O_Refused", "complete", "u", 0), ("O_Accepted", "complete", "u", 3)],
        "3": [("O_Cancelled", "complete", "u", 0), ("A", "complete", "u", 2), ("O_Accepted", "complete", "u", 3)],
        "4": [("A", "complete", "u", 0), ("O_Cancelled", "complete", "u", 3)],
        "5": [("O_Accepted", "complete", "u", 0), ("O_Cancelled", "complete", "u", 3)],
        "6": [(FR, "schedule", None, 0), (FR, "schedule", None, 1), (FR, "complete", "u1", 5)],
        "7": [(FR, "complete", "u1", 0), (FR, "complete", "u2", 5)],
        "8": [(FR, "complete", "u1", 0), (FR, "complete", "u1", 5)],
    })
    res = log.run_all(CFG)
    cc = log.crosscheck_with_pm4py(CFG, res)
    assert (cc["status"] == "Cocok").all(), cc.to_string()


# ---------------------------------------------------------------- overview, ekspor, XES nyata
def test_overview_dan_statistik_pm4py():
    log = make_log({"a": [("X", "complete", "u", 0), ("Y", "complete", "u", 1440)],
                    "b": [("X", "complete", "u", 0), ("Z", "complete", "u", 2880)]})
    ov = log.overview()
    assert ov["n_cases"] == 2 and ov["n_events"] == 4 and ov["n_activities"] == 3
    assert ov["mean_days"] == pytest.approx(1.5)
    assert ov["start_activities"] == {"X": 2}
    assert ov["end_activities"] == {"Y": 1, "Z": 1}


def test_ekspor_csv_dan_html(tmp_path):
    from pmtool import export as ex
    log = make_log({"c": [("O_Cancelled", "complete", "u", 0), (FR, "complete", "u1", 3),
                          (FR, "complete", "u1", 4), ("O_Accepted", "complete", "u", 9)]})
    res = log.run_all(CFG)
    files = ex.export_all_to_folder(res, str(tmp_path))
    names = {p.split("/")[-1] for p in files}
    assert {"ringkasan_jawaban.csv", "validasi_vs_materi.csv", "case_terpilih_11_22.csv", "bukti_event_11_18.csv"} <= names
    summ = pd.read_csv(tmp_path / "ringkasan_jawaban.csv", encoding="utf-8-sig")
    assert len(summ) == 8 and summ.loc[summ["kode"] == "11.22", "jumlah_case"].iloc[0] == 1
    assert summ.loc[summ["kode"] == "11.22", "denominator_case"].iloc[0] == 1
    html = ex.build_html_report(res, log.info, "x.xes", CFG)
    assert "11.22" in html and "Perbandingan dengan materi latihan" in html


def test_alur_xes_nyata_via_pm4py(tmp_path):
    """Tulis XES -> baca dengan pm4py.read_xes -> hasil sama dengan log yang sama di memori."""
    import pm4py
    rows = []
    for cid, evs in {"1": [("O_Cancelled", "complete", "u", 0), ("A", "complete", "u", 2), ("O_Accepted", "complete", "u", 5)],
                     "2": [(FR, "complete", "u1", 0), (FR, "complete", "u1", 5), ("O_Cancelled", "complete", "u", 9)]}.items():
        for act, life, res, m in evs:
            rows.append({COL_CASE: cid, COL_ACT: act, COL_LIFE: life, COL_RES: res, COL_TS: T0 + pd.Timedelta(minutes=m)})
    p = str(tmp_path / "t.xes")
    pm4py.write_xes(pd.DataFrame(rows), p, case_id_key=COL_CASE)
    log = Chapter11Log.from_xes(p)
    assert log.n_cases == 2 and log.n_events == 6
    r = log.run_all(CFG)
    assert ids(r["11.22"]) == {"1"} and ids(r["11.7 E"]) == {"2"}
    assert ids(r["11.15"]) == {"2"} and ids(r["11.18"]) == {"2"}


def test_file_xes_rusak_pesan_jelas(tmp_path):
    p = tmp_path / "rusak.xes"
    p.write_text("<log><trace><event>ini bukan xes valid")
    with pytest.raises(LogImportError):
        Chapter11Log.from_xes(str(p))
    with pytest.raises(LogImportError):
        Chapter11Log.from_xes(str(tmp_path / "tidak_ada.xes"))
