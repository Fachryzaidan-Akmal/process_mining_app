import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmtool.eventlog import COL_ACT, COL_CASE, COL_LIFE, COL_TS  # noqa: E402

GROUPS = ["A", "B", "C", "D", "E", "F", "G"]


def build(n_cases: int, seed: int = 11) -> pd.DataFrame:
    rnd = random.Random(seed)
    rows = []
    t0 = pd.Timestamp("2013-11-01 08:00:00", tz="UTC")
    for i in range(n_cases):
        cid = chr(ord("A") + i % 26) + str(i // 26 + 1)
        t = t0 + pd.Timedelta(minutes=rnd.randint(0, 60 * 24 * 500))
        evs = []

        def ev(act, gap=None):
            nonlocal t
            t += pd.Timedelta(minutes=gap if gap is not None else rnd.randint(1, 240))
            evs.append((act, t))

        ev("ER Registration", 1)
        ev("ER Triage")
        ev("ER Sepsis Triage")
        labs = ["CRP", "LacticAcid", "Leucocytes"]
        rnd.shuffle(labs)
        for a in labs:
            if rnd.random() < 0.95:
                ev(a)
        if rnd.random() < 0.8:
            ev("IV Liquid")
        if rnd.random() < 0.85:
            ev("IV Antibiotics")
        if rnd.random() < 0.15:
            ev("Admission IC")
        if rnd.random() < 0.9:
            ev("Admission NC")
        for _ in range(rnd.choice([0, 1, 2, 4, 8])):
            ev(rnd.choice(["CRP", "Leucocytes", "LacticAcid"]), rnd.randint(60, 60 * 24))
        if rnd.random() < 0.03:
            ev("IV Liquid")
        if rnd.random() < 0.7:
            ev("Release " + rnd.choice("AAABBCDE"))
            if rnd.random() < 0.1:
                ev("Return ER")
        for a, ts in evs:
            rows.append({COL_CASE: cid, COL_ACT: a, COL_LIFE: "complete", COL_TS: ts,
                         "org:group": rnd.choice(GROUPS)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--cases", type=int, default=1050)
    ap.add_argument("-o", "--out", default="sample_sepsis_synthetic.xes")
    ap.add_argument("--seed", type=int, default=11)
    a = ap.parse_args()
    import pm4py
    df = build(a.cases, a.seed)
    pm4py.write_xes(df, a.out, case_id_key=COL_CASE)
    print(f"Tersimpan: {a.out} ({a.cases} case, {len(df)} event, {df[COL_ACT].nunique()} aktivitas) - DATA SINTETIS")


if __name__ == "__main__":
    main()
