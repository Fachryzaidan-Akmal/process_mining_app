from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

from .eventlog import (COL_ACT, COL_CASE, COL_LIFE, COL_RES, COL_TS, AnalysisError, EventLog,
                       Progress, fmt_int, fmt_num, key_of)


@dataclass
class AnalysisConfig:
    act_accepted: str = "O_Accepted"
    act_refused: str = "O_Refused"
    act_cancelled: str = "O_Cancelled"
    act_fraud: str = "W_Assess Potential Fraud"
    min_occurrences: int = 2


# --------------------------------------------------------------------------
# Hasil analisis
# --------------------------------------------------------------------------
@dataclass
class AnalysisResult:
    code: str
    title: str
    question: str
    rule: str
    case_ids: list
    n_cases: int
    denominator: int
    mean_days: float
    answer: str
    per_case: pd.DataFrame
    evidence: pd.DataFrame
    notes: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)

    @property
    def percent(self) -> float:
        return (100.0 * self.n_cases / self.denominator) if self.denominator else float("nan")

    def summary_row(self) -> dict:
        return {
            "kode": self.code,
            "pertanyaan": self.question,
            "aturan_filter": self.rule,
            "jumlah_case": self.n_cases,
            "denominator_case": self.denominator,
            "persentase": round(self.percent, 4),
            "mean_cycle_time_hari": None if math.isnan(self.mean_days) else round(self.mean_days, 4),
            "jawaban": self.answer,
        }


# Kunci jawaban dari materi latihan - HANYA untuk perbandingan (laporan validasi).
REFERENCE = {
    "11.7 A": {"cases": 31509},
    "11.7 B": {"mean_days": 21.9},
    "11.7 C": {"cases": 17228, "mean_days": 18.1},
    "11.7 D": {"cases": 3720, "mean_days": 16.8},
    "11.7 E": {"cases": 4436, "mean_days": 23.0},
    "11.15": {"cases": 13, "note": "Celonis: 13 case; Disco v2.0: 20 case (ikut menghitung schedule/start/abort)."},
    "11.18": {"cases": 8, "note": "Disco v2.0: 8 case; Celonis (inspeksi manual): 3 case."},
}


class Chapter11Mixin:
    """Analisis Exercise 11.7 / 11.15 / 11.18 / 11.22 di atas EventLog."""

    def _make(self, code, title, question, rule, cids, evidence, notes=None, extra=None, answer=None):
        cids = list(cids)
        mean = self._mean_days(cids)
        n = len(cids)
        res = AnalysisResult(
            code=code, title=title, question=question, rule=rule,
            case_ids=self._labels(cids), n_cases=n, denominator=self.n_cases,
            mean_days=mean, answer="", per_case=self._per_case(cids), evidence=evidence,
            notes=notes or [], extra=extra or {},
        )
        res.answer = answer if answer is not None else f"{fmt_int(n)} case; rata-rata cycle time {fmt_num(mean, 2)} hari"
        return res


    # ---- primitif filter -----------------------------------------------
    def cases_containing(self, activity: str):
        """Case yang memuat >= 1 event beraktivitas `activity` (lifecycle apa pun)."""
        m = self.df["act_key"] == key_of(activity)
        return np.sort(self.df.loc[m, "cid"].unique()), self.df[m]

    def cases_ending_with(self, activity: str):
        """Case yang event TERAKHIR-nya beraktivitas `activity`."""
        k = key_of(activity)
        cids = self.cases.index[self.cases["last_act_key"] == k].to_numpy()
        return cids

    def _warn_missing_activity(self, activity: str, notes: list):
        if (self.df["act_key"] == key_of(activity)).any():
            return
        sug = self.suggest_activity(activity)
        msg = f"Aktivitas '{activity}' tidak ditemukan di log."
        if sug:
            msg += " Mungkin maksud Anda: " + ", ".join(sug)
        notes.append(msg)

    # ---- Exercise 11.7 -----------------------------------------------------
    def run_11_7(self, cfg: AnalysisConfig) -> list:
        """Mengembalikan 5 hasil: A, B, C, D, E."""
        out = []
        allc = self.cases.index.to_numpy()
        out.append(self._make(
            "11.7 A", "Jumlah case", "Berapa jumlah keseluruhan case?",
            "Hitung unique case ID pada seluruh log.", allc, self._evidence(self.df.iloc[0:0]),
            answer=f"{fmt_int(self.n_cases)} case"))
        out.append(self._make(
            "11.7 B", "Mean cycle time", "Berapa rata-rata cycle time seluruh case?",
            "Cycle time case = timestamp event terakhir − timestamp event pertama; rata-rata dalam hari.",
            allc, self._evidence(self.df.iloc[0:0]),
            answer=f"{fmt_num(self._mean_days(allc), 2)} hari"))

        n1, n2, n3 = [], [], []
        ca, rows_a = self.cases_containing(cfg.act_accepted)
        self._warn_missing_activity(cfg.act_accepted, n1)
        out.append(self._make(
            "11.7 C", "Successful cases", f"Berapa successful case (memuat {cfg.act_accepted}) dan mean cycle time-nya?",
            f"Contains: case dipilih bila ≥1 event '{cfg.act_accepted}' (satu case dihitung sekali).",
            ca, self._evidence(rows_a, cfg.act_accepted), notes=n1))
        cr, rows_r = self.cases_containing(cfg.act_refused)
        self._warn_missing_activity(cfg.act_refused, n2)
        out.append(self._make(
            "11.7 D", "Unsuccessful cases", f"Berapa unsuccessful case (memuat {cfg.act_refused}) dan mean cycle time-nya?",
            f"Contains: case dipilih bila ≥1 event '{cfg.act_refused}'. Tidak eksklusif terhadap C.",
            cr, self._evidence(rows_r, cfg.act_refused), notes=n2))
        ce = self.cases_ending_with(cfg.act_cancelled)
        self._warn_missing_activity(cfg.act_cancelled, n3)
        last_rows = self.df.loc[self.df.groupby("cid").tail(1).index]
        last_rows = last_rows[last_rows["cid"].isin(ce)]
        e_res = self._make(
            "11.7 E", "Canceled cases", f"Berapa canceled case (event terakhir = {cfg.act_cancelled}) dan mean cycle time-nya?",
            f"Endpoint: case dipilih bila event TERAKHIR pada trace adalah '{cfg.act_cancelled}'. "
            f"Case yang memuat {cfg.act_cancelled} di tengah lalu berlanjut TIDAK dihitung.",
            ce, self._evidence(last_rows, f"event terakhir = {cfg.act_cancelled}"), notes=n3)
        # info tambahan: berapa case yang memuat O_Cancelled tetapi tidak berakhir di situ
        cc, _ = self.cases_containing(cfg.act_cancelled)
        e_res.extra["contains_cancelled"] = int(len(cc))
        e_res.extra["contains_but_continued"] = int(len(np.setdiff1d(cc, ce)))
        e_res.notes.append(
            f"{fmt_int(len(cc))} case memuat {cfg.act_cancelled}; {fmt_int(len(np.setdiff1d(cc, ce)))} di antaranya "
            f"berlanjut setelahnya sehingga tidak dihitung canceled.")
        out.append(e_res)

        both = len(np.intersect1d(ca, cr))
        out[2].extra["overlap_with_D"] = int(both)
        out[3].extra["overlap_with_C"] = int(both)
        msg = f"{fmt_int(both)} case memuat {cfg.act_accepted} sekaligus {cfg.act_refused} (C dan D tidak saling eksklusif)."
        out[2].notes.append(msg)
        out[3].notes.append(msg)
        return out

    # ---- Exercise 11.15 -----------------------------------------------------
    def _target_complete(self, activity: str):
        k = key_of(activity)
        t = self.df[self.df["act_key"] == k]
        return t, t[t["complete"]]

    def run_11_15(self, cfg: AnalysisConfig) -> AnalysisResult:
        notes = []
        self._warn_missing_activity(cfg.act_fraud, notes)
        target, comp = self._target_complete(cfg.act_fraud)
        mn = max(1, int(cfg.min_occurrences))
        cnt = comp.groupby("cid").size()
        sel = cnt[cnt >= mn].index.to_numpy()
        ev_rows = comp[comp["cid"].isin(sel)]
        res = self._make(
            "11.15", "Pengulangan aktivitas (complete)",
            f"Berapa case dengan '{cfg.act_fraud}' selesai (complete) minimal {mn}×?",
            f"Rework: hitung hanya occurrence berstatus complete (lifecycle = complete) untuk '{cfg.act_fraud}'; "
            f"case dipilih bila jumlahnya ≥ {mn}.",
            sel, self._evidence(ev_rows, "complete occurrence"), notes=notes,
            answer=f"{fmt_int(len(sel))} case")
        pc = res.per_case.copy()
        pc.insert(1, "n_complete", cnt.loc[sel].to_numpy())
        n_all = target.groupby("cid").size()
        pc.insert(2, "n_semua_lifecycle", n_all.reindex(sel).fillna(0).astype(int).to_numpy())
        pc = pc.sort_values("n_complete", ascending=False).reset_index(drop=True)
        res.per_case = pc
        res.extra["n_any_lifecycle"] = int((n_all >= mn).sum())
        res.extra["n_complete_events"] = int(len(comp))
        res.notes.append(
            f"Jika SEMUA lifecycle (schedule/start/complete/abort…) dihitung, ada {fmt_int(res.extra['n_any_lifecycle'])} "
            f"case dengan ≥{mn} kemunculan (mirip filter 'follower' Disco)." )
        if not self.info["has_lifecycle"]:
            res.notes.append("Log tidak punya lifecycle:transition; seluruh event dianggap complete.")
        return res

    # ---- Exercise 11.18 -----------------------------------------------------
    def run_11_18(self, cfg: AnalysisConfig) -> AnalysisResult:
        if not self.info["has_resource"]:
            raise AnalysisError("Atribut org:resource tidak tersedia pada log ini; Exercise 11.18 tidak dapat dihitung.")
        notes = []
        self._warn_missing_activity(cfg.act_fraud, notes)
        _, comp = self._target_complete(cfg.act_fraud)
        mn = max(1, int(cfg.min_occurrences))
        with_res = comp[comp["res"].notna()]
        n_missing = int(len(comp) - len(with_res))
        grp = (with_res.assign(res=with_res["res"].astype(object))
               .groupby(["cid", "res"]).size().rename("n").reset_index())
        grp = grp[grp["n"] >= mn]
        sel = np.sort(grp["cid"].unique())
        ev = with_res.assign(res=with_res["res"].astype(object)).merge(
            grp[["cid", "res"]], on=["cid", "res"], how="inner")
        ev["res"] = ev["res"].astype("category")
        ev_df = self._evidence(ev.sort_values(["cid", "pos"]), "complete oleh resource sama")
        out = self._make(
            "11.18", "Pengulangan oleh resource sama",
            f"Berapa case dengan '{cfg.act_fraud}' selesai ≥{mn}× oleh resource yang sama?",
            f"Complete occurrence '{cfg.act_fraud}' dikelompokkan per (case, resource); case dipilih bila ada resource "
            f"dengan ≥{mn} penyelesaian. Resource kosong tidak dianggap sama dengan resource lain.",
            sel, ev_df, notes=notes, answer=f"{fmt_int(len(sel))} case")
        rt = grp.copy()
        rt["case_id"] = np.asarray(self.labels)[rt["cid"].to_numpy()]
        rt = rt.rename(columns={"res": "resource", "n": "n_complete_oleh_resource"})
        rt = rt[["case_id", "resource", "n_complete_oleh_resource"]].reset_index(drop=True)
        out.extra["resource_table"] = rt
        pc = out.per_case.copy()
        txt = {cid_: "; ".join(f"{r} ({n}×)" for r, n in zip(g["resource"], g["n_complete_oleh_resource"]))
               for cid_, g in rt.groupby("case_id")}
        pc.insert(1, "resource_(jumlah complete)", pc["case_id"].map(txt))
        out.per_case = pc
        # perbandingan dengan 11.15
        r15 = self.run_11_15(cfg)
        out.extra["n_11_15"] = r15.n_cases
        out.extra["n_complete_tanpa_resource"] = n_missing
        out.extra["n_diff_resource"] = int(len(set(r15.case_ids) - set(out.case_ids)))
        out.notes.append(
            f"Himpunan 11.18 ⊆ 11.15: {fmt_int(r15.n_cases)} case lolos 11.15, "
            f"{fmt_int(out.extra['n_diff_resource'])} di antaranya TIDAK lolos 11.18 (resource berbeda / resource kosong).")
        if n_missing:
            out.notes.append(f"{fmt_int(n_missing)} complete occurrence tidak punya resource dan tidak diperhitungkan.")
        return out

    # ---- Exercise 11.22 -----------------------------------------------------
    def run_11_22(self, cfg: AnalysisConfig) -> AnalysisResult:
        notes = []
        self._warn_missing_activity(cfg.act_cancelled, notes)
        self._warn_missing_activity(cfg.act_accepted, notes)
        kc, ka = key_of(cfg.act_cancelled), key_of(cfg.act_accepted)
        canc = self.df.loc[self.df["act_key"] == kc, ["cid", "pos", "ts"]]
        acc = self.df.loc[self.df["act_key"] == ka, ["cid", "pos", "ts"]]
        first_c = canc.sort_values(["cid", "pos"]).groupby("cid").first()
        last_a_pos = acc.groupby("cid")["pos"].max()
        j = first_c.join(last_a_pos.rename("a_last"), how="inner")
        sel_idx = j.index[j["pos"] < j["a_last"]].to_numpy()

        # bukti: O_Cancelled pertama -> O_Accepted pertama sesudahnya
        pairs = pd.DataFrame(columns=["case_id", "cancelled_no", "cancelled_time", "accepted_no",
                                      "accepted_time", "event_di_antaranya", "selang_hari"])
        ev_rows = self.df.iloc[0:0]
        if len(sel_idx):
            a = acc[acc["cid"].isin(sel_idx)].merge(
                first_c[["pos"]].rename(columns={"pos": "c_pos"}).reset_index(), on="cid")
            a = a[a["pos"] > a["c_pos"]].sort_values(["cid", "pos"]).groupby("cid").first().reset_index()
            fc = first_c.loc[a["cid"]]
            pairs = pd.DataFrame({
                "case_id": np.asarray(self.labels)[a["cid"].to_numpy()],
                "cancelled_no": fc["pos"].to_numpy() + 1,
                "cancelled_time": fc["ts"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
                "accepted_no": a["pos"].to_numpy() + 1,
                "accepted_time": a["ts"].dt.strftime("%Y-%m-%d %H:%M:%S").to_numpy(),
                "event_di_antaranya": (a["pos"].to_numpy() - fc["pos"].to_numpy() - 1),
                "selang_hari": ((a["ts"].reset_index(drop=True) - fc["ts"].reset_index(drop=True))
                                .dt.total_seconds() / 86400.0).round(4).to_numpy(),
            })
            keys = pd.concat([
                pd.DataFrame({"cid": a["cid"], "pos": a["pos"]}),
                pd.DataFrame({"cid": a["cid"].to_numpy(), "pos": fc["pos"].to_numpy()}),
            ])
            ev_rows = self.df.merge(keys, on=["cid", "pos"], how="inner").sort_values(["cid", "pos"])
        ev = self._evidence(ev_rows)
        if len(ev):
            ev["bukti"] = np.where(ev["activity"].str.casefold() == kc, f"{cfg.act_cancelled} (lebih awal)",
                                   f"{cfg.act_accepted} (sesudahnya)")
        res = self._make(
            "11.22", f"Urutan {cfg.act_cancelled} → {cfg.act_accepted}",
            f"Adakah {cfg.act_cancelled} yang kemudian diikuti {cfg.act_accepted}? Berapa persen case-nya?",
            f"Eventually-follows: ada posisi i < j dalam trace dengan event i = '{cfg.act_cancelled}' dan event j = "
            f"'{cfg.act_accepted}' (tidak harus bertetangga). Persentase = case cocok / seluruh case × 100%.",
            sel_idx, ev, notes=notes,
            answer=(f"Ya: {fmt_int(len(sel_idx))} dari {fmt_int(self.n_cases)} case "
                    f"({fmt_num(100.0 * len(sel_idx) / self.n_cases, 4)}%)") if len(sel_idx)
            else f"Tidak ada (0 dari {fmt_int(self.n_cases)} case, 0%)")
        res.extra["pairs"] = pairs
        res.extra["exists"] = bool(len(sel_idx))
        n_c = int(first_c.shape[0])
        n_both = int(j.shape[0])
        res.extra["contains_cancelled"] = n_c
        res.extra["ends_cancelled"] = int(len(self.cases_ending_with(cfg.act_cancelled)))
        res.extra["both_not_after"] = n_both - int(len(sel_idx))
        res.notes.append(
            f"Case yang memuat {cfg.act_cancelled}: {fmt_int(n_c)}; di antaranya yang memuat juga {cfg.act_accepted}: "
            f"{fmt_int(n_both)}; urutan Cancelled→Accepted terpenuhi: {fmt_int(len(sel_idx))}. "
            f"Berbeda dari 11.7 E (event terakhir = {cfg.act_cancelled}).")
        res.notes.append(f"Denominator persentase = seluruh case pada log aktif = {fmt_int(self.n_cases)}.")
        return res

    def run_all(self, cfg: AnalysisConfig, progress: Progress = None) -> dict:
        progress = progress or (lambda m: None)
        results = {}
        progress("Menjalankan Exercise 11.7 (A–E)…")
        for r in self.run_11_7(cfg):
            results[r.code] = r
        progress("Menjalankan Exercise 11.15…")
        results["11.15"] = self.run_11_15(cfg)
        if self.info["has_resource"]:
            progress("Menjalankan Exercise 11.18…")
            results["11.18"] = self.run_11_18(cfg)
        progress("Menjalankan Exercise 11.22…")
        results["11.22"] = self.run_11_22(cfg)
        return results

    # ---- profil satu case (validitas kategori) ------------------------------
    def case_profile(self, case_id: str, cfg: AnalysisConfig) -> list:
        """Daftar (kriteria, terpenuhi?, keterangan) untuk satu case."""
        cid = self._cid(case_id)
        rows = self.df[self.df["cid"] == cid]
        keys = rows["act_key"].astype(str).tolist()
        ka, kr, kc, kf = (key_of(cfg.act_accepted), key_of(cfg.act_refused),
                          key_of(cfg.act_cancelled), key_of(cfg.act_fraud))
        prof = [
            ("11.7 C  memuat " + cfg.act_accepted, ka in keys, f"{keys.count(ka)} kemunculan"),
            ("11.7 D  memuat " + cfg.act_refused, kr in keys, f"{keys.count(kr)} kemunculan"),
            ("11.7 E  event terakhir = " + cfg.act_cancelled, bool(keys) and keys[-1] == kc,
             f"event terakhir: {rows['act'].iloc[-1]}"),
        ]
        comp = rows[(rows["act_key"] == kf) & rows["complete"]]
        prof.append((f"11.15  {cfg.act_fraud} complete ≥{cfg.min_occurrences}×",
                     len(comp) >= cfg.min_occurrences, f"{len(comp)} complete"))
        r = comp["res"].dropna().astype(object)
        top = r.value_counts()
        same = bool(len(top)) and int(top.iloc[0]) >= cfg.min_occurrences
        prof.append((f"11.18  ≥{cfg.min_occurrences}× complete oleh resource sama", same,
                     ", ".join(f"{k} ({v}×)" for k, v in top.items()) or "tidak ada resource"))
        pos_c = [i for i, k in enumerate(keys) if k == kc]
        pos_a = [i for i, k in enumerate(keys) if k == ka]
        ok = bool(pos_c and pos_a and pos_c[0] < pos_a[-1])
        prof.append((f"11.22  {cfg.act_cancelled} → {cfg.act_accepted} (eventually follows)", ok,
                     f"{cfg.act_cancelled} pada no. {[i+1 for i in pos_c]}, {cfg.act_accepted} pada no. {[i+1 for i in pos_a]}"))
        return prof


    def crosscheck_with_pm4py(self, cfg: AnalysisConfig, results: dict, progress: Progress = None) -> pd.DataFrame:
        """Bandingkan hasil mesin dengan filter bawaan PM4Py (bukti independen)."""
        import pm4py
        progress = progress or (lambda m: None)
        d = self.to_pm4py_df()

        def nc(x):
            return int(x[COL_CASE].nunique())

        rows = []

        def add(code, label, mine, theirs):
            rows.append({"kode": code, "pembanding_pm4py": label, "hasil_aplikasi": mine,
                         "hasil_pm4py": theirs, "status": "Cocok" if mine == theirs else "BERBEDA"})

        progress("Verifikasi silang: contains (O_Accepted / O_Refused)…")
        for code, act in (("11.7 C", cfg.act_accepted), ("11.7 D", cfg.act_refused)):
            name = self._match_name(act)
            f = pm4py.filter_event_attribute_values(d, COL_ACT, [name], level="case", retain=True)
            add(code, f"filter_event_attribute_values(level=case, '{name}')", results[code].n_cases, nc(f))
        progress("Verifikasi silang: end activities…")
        name = self._match_name(cfg.act_cancelled)
        f = pm4py.filter_end_activities(d, [name], retain=True)
        add("11.7 E", f"filter_end_activities('{name}')", results["11.7 E"].n_cases, nc(f))
        progress("Verifikasi silang: rework…")
        name = self._match_name(cfg.act_fraud)
        dc = d[d[COL_LIFE].astype(str).str.strip().str.casefold().eq("complete") | d[COL_LIFE].isna()]
        f = pm4py.filter_activities_rework(dc, name, min_occurrences=cfg.min_occurrences)
        add("11.15", f"filter_activities_rework('{name}', complete saja, ≥{cfg.min_occurrences})",
            results["11.15"].n_cases, nc(f))
        progress("Verifikasi silang: eventually-follows…")
        n1, n2 = self._match_name(cfg.act_cancelled), self._match_name(cfg.act_accepted)
        f = pm4py.filter_eventually_follows_relation(d, [(n1, n2)], retain=True)
        add("11.22", f"filter_eventually_follows_relation('{n1}' → '{n2}')", results["11.22"].n_cases, nc(f))
        return pd.DataFrame(rows)

    def _match_name(self, name: str) -> str:
        """Nama aktivitas persis seperti tertulis di log (untuk dipakai pada PM4Py)."""
        k = key_of(name)
        for a in self.df["act"].cat.categories:
            if key_of(a) == k:
                return str(a)
        return str(name)



# --------------------------------------------------------------------------
# Perbandingan dengan materi latihan (laporan validasi)
# --------------------------------------------------------------------------
def compare_with_reference(results: dict, tol_days: float = 0.5) -> pd.DataFrame:
    rows = []
    order = ["11.7 A", "11.7 B", "11.7 C", "11.7 D", "11.7 E", "11.15", "11.18", "11.22"]
    for code in order:
        r = results.get(code)
        ref = REFERENCE.get(code)
        if r is None:
            continue
        mine_c, mine_m = r.n_cases, r.mean_days
        if ref is None:
            rows.append({"kode": code, "hasil_aplikasi": r.answer, "acuan_materi": "—",
                         "selisih": "—", "status": "Tidak ada acuan",
                         "keterangan": "Materi latihan tidak memberi jawaban; periksa manual lewat daftar case & bukti."})
            continue
        parts, diffs, ok = [], [], True
        if "cases" in ref and code != "11.7 B":
            parts.append(f"{fmt_int(ref['cases'])} case")
            d = mine_c - ref["cases"]
            diffs.append(f"{d:+d} case")
            ok &= d == 0
        if "mean_days" in ref:
            parts.append(f"{fmt_num(ref['mean_days'], 1)} hari")
            d = mine_m - ref["mean_days"]
            diffs.append(f"{d:+.2f} hari")
            ok &= abs(d) <= tol_days
        note = ref.get("note", "")
        if not ok:
            note = (note + " " if note else "") + (
                "Periksa: versi dataset BPIC17 (2017 vs 2017_Offer), cara identifikasi lifecycle 'complete', "
                "pencocokan nama aktivitas, dan zona waktu.")
        rows.append({"kode": code, "hasil_aplikasi": r.answer, "acuan_materi": "; ".join(parts),
                     "selisih": "; ".join(diffs), "status": "Sesuai" if ok else "Berbeda", "keterangan": note})
    return pd.DataFrame(rows)


class Chapter11Log(Chapter11Mixin, EventLog):
    """Event log umum + analisis Latihan Bab 11 (dipakai GUI)."""
