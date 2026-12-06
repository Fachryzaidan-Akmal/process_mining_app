import argparse
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pmtool.engine import COL_ACT, COL_CASE, COL_LIFE, COL_RES, COL_TS  # noqa: E402

USERS = [f"User_{i}" for i in range(1, 41)]


def build(n_cases: int, seed: int = 17) -> pd.DataFrame:
    rnd = random.Random(seed)
    rows = []
    t_base = pd.Timestamp("2016-01-01 08:00:00", tz="UTC")

    for i in range(n_cases):
        cid = f"Application_{1000000 + i}"
        t = t_base + pd.Timedelta(minutes=rnd.randint(0, 60 * 24 * 330))
        evs = []

        def ev(act, life="complete", res=None, gap_min=None):
            nonlocal t
            t = t + pd.Timedelta(minutes=gap_min if gap_min is not None else rnd.randint(1, 600))
            evs.append((act, life, res if res is not None else rnd.choice(USERS), t))

        user = rnd.choice(USERS)
        ev("A_Create Application", res=user)
        ev("A_Submitted", res="User_1", gap_min=1)
        ev("W_Handle leads", "schedule", "User_1", 1)
        ev("W_Handle leads", "start", user)
        ev("W_Handle leads", "complete", user)
        ev("W_Complete application", "schedule", "User_1", 1)
        ev("W_Complete application", "start", user)
        ev("A_Concept", res=user)
        ev("A_Accepted", res=user)
        n_offers = rnd.choice([1, 1, 1, 2, 3])
        outcome = rnd.random()
        for k in range(n_offers):
            ev("O_Create Offer", res=user)
            ev("O_Created", res=user, gap_min=1)
            ev("O_Sent (mail and online)", res=user)
            if rnd.random() < 0.12:       # pengulangan W_Assess potential fraud
                u2 = user if rnd.random() < 0.5 else rnd.choice(USERS)
                ev("W_Assess potential fraud", "schedule", "User_1", 1)
                ev("W_Assess potential fraud", "start", user)
                ev("W_Assess potential fraud", "complete", user)
                if rnd.random() < 0.25:
                    ev("W_Assess potential fraud", "start", u2)
                    ev("W_Assess potential fraud", "complete", u2)
            ev("W_Call after offers", "schedule", "User_1", 1)
            ev("W_Call after offers", "start", user)
            ev("W_Call after offers", "complete", user)
            last = k == n_offers - 1
            if last and outcome < 0.50:
                ev("A_Pending", res=user)
                ev("O_Accepted", res=user, gap_min=1)
                if rnd.random() < 0.05:                       # accepted dua kali
                    ev("O_Accepted", res=user, gap_min=2)
                if rnd.random() < 0.03:                       # diterima lalu dibatalkan
                    ev("O_Cancelled", res=user)
            elif last and outcome < 0.62:
                ev("A_Denied", res=user)
                ev("O_Refused", res=user, gap_min=1)
                if rnd.random() < 0.05:
                    ev("O_Accepted", res=user)                # refused + accepted
            elif outcome < 0.90:
                ev("A_Cancelled", res=user)
                ev("O_Cancelled", res=user, gap_min=1)
                if not last or rnd.random() < 0.15:
                    pass  # berlanjut ke offer berikutnya -> O_Cancelled di tengah / diikuti O_Accepted
                if last and rnd.random() < 0.10:
                    ev("O_Accepted", res=user, gap_min=5)     # cancelled -> accepted
                    last = True
            else:
                ev("O_Cancelled", res=user)
        for e in evs:
            rows.append({COL_CASE: cid, COL_ACT: e[0], COL_LIFE: e[1], COL_RES: e[2], COL_TS: e[3]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", "--cases", type=int, default=2000)
    ap.add_argument("-o", "--out", default="sample_pmtool_synthetic.xes")
    ap.add_argument("--seed", type=int, default=17)
    a = ap.parse_args()
    import pm4py
    df = build(a.cases, a.seed)
    pm4py.write_xes(df, a.out, case_id_key=COL_CASE)
    print(f"Tersimpan: {a.out} ({a.cases} case, {len(df)} event) - DATA SINTETIS")


if __name__ == "__main__":
    main()
