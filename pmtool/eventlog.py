from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

# Nama kolom standar XES / PM4Py
COL_CASE = "case:concept:name"
COL_ACT = "concept:name"
COL_TS = "time:timestamp"
COL_LIFE = "lifecycle:transition"
COL_RES = "org:resource"

Progress = Optional[Callable[[str], None]]


class LogImportError(Exception):
    """Gagal membaca/memvalidasi event log."""


class AnalysisError(Exception):
    """Analisis tidak dapat dijalankan (mis. atribut tidak tersedia)."""


# --------------------------------------------------------------------------
# Format angka (gaya Indonesia: 1.234,5) - hanya untuk tampilan di GUI
# --------------------------------------------------------------------------
def fmt_int(n) -> str:
    if n is None or (isinstance(n, float) and math.isnan(n)):
        return "–"
    return f"{int(n):,}".replace(",", ".")


def fmt_num(x, nd: int = 2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    s = f"{x:,.{nd}f}"
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


# --------------------------------------------------------------------------
# Konfigurasi analisis
# --------------------------------------------------------------------------
def key_of(name: str) -> str:
    """Kunci pencocokan nama aktivitas: trim + case-insensitive.

    Perlu karena nama aktivitas pada soal/parameter sering berbeda huruf besar/kecil dari yang ada di log.
    """
    return str(name).strip().casefold()




# --------------------------------------------------------------------------
# Event log
# --------------------------------------------------------------------------
class EventLog:
    """Event log kompak + operasi analisis.

    Kolom internal `df`:
      cid (int, kode case), pos (posisi 0-based dalam trace), ts (UTC),
      act (nama asli), act_key (nama ternormalisasi), life (lifecycle asli / NaN),
      complete (bool), res (resource / NaN bila kosong)
    """

    # ---- pembuatan --------------------------------------------------------
    def __init__(self, df, labels, cases, info, path=None):
        self.df: pd.DataFrame = df
        self.labels = labels          # array label case, indeks = cid
        self.cases: pd.DataFrame = cases
        self.info: dict = info
        self.path = path
        self._cid_of = {lab: i for i, lab in enumerate(labels)}

    @classmethod
    def from_xes(cls, path: str, progress: Progress = None, order: str = "timestamp") -> "EventLog":
        progress = progress or (lambda m: None)
        try:
            import pm4py
        except ImportError as e:  # pragma: no cover
            raise LogImportError("Library pm4py belum terpasang. Jalankan: pip install pm4py") from e
        progress("Membaca file XES dengan PM4Py (log besar dapat memerlukan beberapa menit, mohon tunggu)…")
        try:
            obj = pm4py.read_xes(path)
        except FileNotFoundError as e:
            raise LogImportError(f"File tidak ditemukan: {path}") from e
        except Exception as e:
            raise LogImportError(
                f"File XES tidak dapat dibaca (rusak / bukan XES valid): {type(e).__name__}: {e}"
            ) from e
        if not isinstance(obj, pd.DataFrame):
            progress("Mengonversi EventLog PM4Py ke DataFrame…")
            obj = pm4py.convert_to_dataframe(obj)
        return cls.from_dataframe(obj, progress=progress, path=path, order=order)

    @classmethod
    def from_dataframe(cls, raw: pd.DataFrame, progress: Progress = None, path=None,
                       order: str = "timestamp") -> "EventLog":
        progress = progress or (lambda m: None)
        if raw is None or len(raw) == 0:
            raise LogImportError("Event log kosong (tidak ada event).")

        # ---- validasi atribut wajib (F01) ----
        missing = [c for c in (COL_CASE, COL_ACT, COL_TS) if c not in raw.columns]
        if missing:
            raise LogImportError(
                "Atribut wajib tidak tersedia: " + ", ".join(missing)
                + ".\nAtribut yang ada: " + ", ".join(map(str, raw.columns[:25]))
            )
        warnings = []
        progress("Memvalidasi dan menyiapkan atribut…")

        n_raw = len(raw)
        case_s = raw[COL_CASE]
        ts = pd.to_datetime(raw[COL_TS], utc=True, errors="coerce")
        act = raw[COL_ACT]
        bad = case_s.isna() | ts.isna() | act.isna()
        if bad.all():
            raise LogImportError("Semua event tidak valid (case ID / aktivitas / timestamp kosong).")
        if bad.any():
            warnings.append(f"{int(bad.sum())} event dibuang karena case ID, aktivitas, atau timestamp kosong/tidak valid.")

        keep = ~bad.to_numpy()
        df = pd.DataFrame({
            "case": case_s[keep].astype(str).str.strip().to_numpy(),
            "act": act[keep].astype(str).str.strip().to_numpy(),
            "ts": ts[keep].to_numpy(),
        })
        has_life = COL_LIFE in raw.columns
        has_res = COL_RES in raw.columns

        if has_life:
            life = raw[COL_LIFE][keep]
            df["life"] = life.where(life.notna(), None).astype(object).map(
                lambda v: v.strip() if isinstance(v, str) else None).to_numpy()
        else:
            df["life"] = None
            warnings.append("Atribut lifecycle:transition tidak ada: semua event dianggap 'complete'.")
        if has_res:
            res = raw[COL_RES][keep]
            df["res"] = res.astype(object).map(
                lambda v: (v.strip() or None) if isinstance(v, str) else (None if pd.isna(v) else str(v))
            ).to_numpy()
        else:
            df["res"] = None
            warnings.append("Atribut org:resource tidak ada: analisis 11.18 tidak dapat dijalankan.")

        # ---- case -> kode integer (urutan kemunculan di file) ----
        cid, labels = pd.factorize(df["case"], sort=False)
        df["cid"] = cid.astype(np.int64)
        df.drop(columns="case", inplace=True)
        df["ts"] = pd.to_datetime(df["ts"], utc=True)

        # ---- urutan event dalam trace ----
        progress("Mengurutkan event per case…")
        if order == "file":
            df = df.sort_values("cid", kind="mergesort")
        else:  # timestamp; seri dipecah oleh urutan di file (stabil)
            df = df.sort_values(["cid", "ts"], kind="mergesort")
        df = df.reset_index(drop=True)
        df["pos"] = df.groupby("cid", sort=False).cumcount().astype(np.int32)

        df["act_key"] = df["act"].str.casefold()
        if has_life:
            lk = df["life"].astype(object).map(lambda v: v.casefold() if isinstance(v, str) else None)
            df["complete"] = (lk == "complete") | lk.isna()
            n_nolife = int(lk.isna().sum())
            if n_nolife:
                warnings.append(f"{n_nolife} event tanpa nilai lifecycle dianggap 'complete'.")
        else:
            df["complete"] = True
        for c in ("act", "act_key", "life", "res"):
            df[c] = df[c].astype("category")

        # ---- tabel case ----
        progress("Menghitung cycle time per case…")
        g = df.groupby("cid", sort=True)
        cases = pd.DataFrame({
            "n_events": g.size(),
            "start": g["ts"].min(),
            "end": g["ts"].max(),
        })
        cases["duration_days"] = (cases["end"] - cases["start"]).dt.total_seconds() / 86400.0
        last = df.groupby("cid", sort=True).tail(1).set_index("cid")
        cases["last_act"] = last["act"].astype(object)
        cases["last_act_key"] = last["act_key"].astype(object)
        cases.insert(0, "case_id", np.asarray(labels)[cases.index.to_numpy()])

        info = {
            "n_raw_events": int(n_raw),
            "has_lifecycle": has_life,
            "has_resource": has_res,
            "columns": [str(c) for c in raw.columns],
            "warnings": warnings,
            "order": order,
        }
        return cls(df, np.asarray(labels), cases, info, path)

    # ---- properti dasar -------------------------------------------------
    @property
    def n_cases(self) -> int:
        return len(self.cases)

    @property
    def n_events(self) -> int:
        return len(self.df)

    def _cid(self, case_id: str) -> int:
        try:
            return self._cid_of[str(case_id)]
        except KeyError:
            raise KeyError(f"Case ID tidak ditemukan: {case_id}")

    def _labels(self, cids) -> list:
        return [str(self.labels[c]) for c in cids]

    def activity_names(self) -> list:
        return sorted(self.df["act"].cat.categories.astype(str))

    def suggest_activity(self, name: str) -> list:
        return difflib.get_close_matches(name, self.activity_names(), n=3, cutoff=0.6)

    # ---- tabel bantu -----------------------------------------------------
    def case_table(self) -> pd.DataFrame:
        """Daftar case + durasi (hari), untuk Case Explorer."""
        t = self.cases[["case_id", "n_events", "start", "end", "duration_days"]].copy()
        t["start"] = t["start"].dt.strftime("%Y-%m-%d %H:%M:%S")
        t["end"] = t["end"].dt.strftime("%Y-%m-%d %H:%M:%S")
        return t.reset_index(drop=True)

    def _per_case(self, cids) -> pd.DataFrame:
        return self.cases.loc[list(cids), ["case_id", "n_events", "start", "end", "duration_days"]] \
            .reset_index(drop=True)

    def _evidence(self, rows: pd.DataFrame, role=None) -> pd.DataFrame:
        if len(rows) == 0:
            return pd.DataFrame(columns=["case_id", "no", "timestamp", "activity", "lifecycle", "resource", "bukti"])
        out = pd.DataFrame({
            "case_id": np.asarray(self.labels)[rows["cid"].to_numpy()],
            "no": rows["pos"].to_numpy() + 1,
            "timestamp": rows["ts"].dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3].to_numpy(),
            "activity": rows["act"].astype(object).to_numpy(),
            "lifecycle": rows["life"].astype(object).to_numpy(),
            "resource": rows["res"].astype(object).to_numpy(),
        })
        if role is not None:
            out["bukti"] = role
        return out

    def case_events(self, case_id: str) -> pd.DataFrame:
        """Seluruh event satu case, berurutan (untuk Case Explorer)."""
        cid = self._cid(case_id)
        rows = self.df[self.df["cid"] == cid]
        ev = self._evidence(rows)
        return ev.drop(columns=["case_id"]).reset_index(drop=True)

    def _mean_days(self, cids) -> float:
        if len(cids) == 0:
            return float("nan")
        return float(self.cases.loc[list(cids), "duration_days"].mean())


    # ---- Overview (F02) --------------------------------------------------
    def overview(self) -> dict:
        d = self.cases["duration_days"]
        act_tab = (
            self.df.groupby("act", observed=True)
            .agg(events=("cid", "size"), cases=("cid", "nunique"))
            .reset_index().rename(columns={"act": "activity"})
            .sort_values("events", ascending=False).reset_index(drop=True)
        )
        act_tab["activity"] = act_tab["activity"].astype(str)
        if self.info["has_lifecycle"]:
            lc = (self.df.assign(life=self.df["life"].astype(object).fillna("(kosong)"))
                  .groupby(["act", "life"], observed=True).size().reset_index(name="n"))
            lc["act"] = lc["act"].astype(str)
            lc_map = {a: ", ".join(f"{l}: {fmt_int(n)}" for l, n in zip(g["life"], g["n"]))
                      for a, g in lc.groupby("act")}
            act_tab["lifecycle"] = act_tab["activity"].map(lc_map)
        start_acts, end_acts = {}, {}
        try:  # PM4Py: statistik awal/akhir trace
            import pm4py
            pm_df = pd.DataFrame({
                COL_CASE: np.asarray(self.labels)[self.df["cid"].to_numpy()],
                COL_ACT: self.df["act"].astype(object).to_numpy(),
                COL_TS: self.df["ts"].to_numpy(),
            })
            start_acts = dict(pm4py.get_start_activities(pm_df))
            end_acts = dict(pm4py.get_end_activities(pm_df))
        except Exception as e:  # tidak fatal: hanya pelengkap overview
            self.info.setdefault("warnings", []).append(f"Statistik start/end activity PM4Py gagal: {e}")
        return {
            "n_cases": self.n_cases,
            "n_events": self.n_events,
            "n_activities": int(act_tab.shape[0]),
            "t_min": self.df["ts"].min(),
            "t_max": self.df["ts"].max(),
            "mean_days": float(d.mean()),
            "median_days": float(d.median()),
            "min_days": float(d.min()),
            "max_days": float(d.max()),
            "std_days": float(d.std(ddof=0)),
            "activities": act_tab,
            "start_activities": start_acts,
            "end_activities": end_acts,
        }


    # ---- konversi ke format PM4Py (verifikasi silang) -----------------------
    def to_pm4py_df(self) -> pd.DataFrame:
        d = pd.DataFrame({
            COL_CASE: np.asarray(self.labels)[self.df["cid"].to_numpy()],
            COL_ACT: self.df["act"].astype(object).to_numpy(),
            COL_TS: self.df["ts"].to_numpy(),
        })
        d[COL_TS] = pd.to_datetime(d[COL_TS], utc=True)
        d[COL_LIFE] = self.df["life"].astype(object).to_numpy() if self.info["has_lifecycle"] else "complete"
        d[COL_RES] = self.df["res"].astype(object).to_numpy()
        return d

