#!/usr/bin/env python
"""
81_entry_by_quarter.py -- the campus-entry test of script 76 split by time since
entry.  Reads the stored scores of the primary entry design (rule n100, window
of 12 quarters) and compares the screening model with the prior-year count rule
in quarters 1, 2-4, 5-8 and 9-12 after the decision date.  No model is refit.

Outputs -> results/metrics/entry_by_quarter.json
           results/tables/entry_by_quarter_{blocks,campus,quarter,pairs}.csv
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_v] = "2"
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmscreen import config as C
from fmscreen import metrics as MET

K = C.TOPK_BUDGET
MIN_POS, MIN_ROWS = 10, 100
BLOCKS = {"1": (0, 0), "2-4": (1, 3), "5-8": (4, 7), "9-12": (8, 11), "all": (0, 11)}
N_BOOT, SEED = 2000, 42
KEYS = ["university", "building", "system", "period_q"]
ARMS = {"model": "score", "rule": "upm_cnt_w4"}


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    res = json.load(open(C.METRICS / "campus_entry_forward.json"))["entry"]
    panel = pd.read_parquet(C.DATA_PROCESSED / "panel_quarter.parquet",
                            columns=[C.COL_UNIV, C.COL_BUILDING, C.COL_SYSTEM, "period_q",
                                     "upm_labour_next"])
    panel.columns = KEYS + ["hours_next"]
    for c in KEYS[:3]:
        panel[c] = panel[c].astype(str)
    panel["building"] = panel["university"] + "/" + panel["building"]
    out = []
    for i in res["per_target"]:
        if i["rule"] != "n100":
            continue
        c, src = i["campus"], sorted(i["sources"], key=int)
        assert c not in src
        f = C.DATA_PROCESSED / "pred_entry_strict" / f"M1__t{i['t']}__train-{'-'.join(src)}.parquet"
        d = pd.read_parquet(f)
        t = int(i["t"][:4]) * 4 + int(i["t"][-1]) - 1
        d = d[(d.university == c) & (d.period_q >= t) & (d.period_q < t + 12)].copy()
        d["rel_q"] = d.period_q - t
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    n = len(d)
    d = d.merge(panel, on=KEYS, how="left", validate="one_to_one")
    assert len(d) == n and d.hours_next.notna().all()
    return d, pd.read_csv(C.TABLES / "campus_entry_forward_entry.csv",
                          dtype={"campus": str, "system": str})


def expected_flags(s: np.ndarray, k: int) -> np.ndarray:
    """Probability that each row is among the k highest scores when ties at the
    boundary are broken at random."""
    cut = np.sort(s)[::-1][k - 1]
    w = (s > cut).astype(float)
    tie = s == cut
    w[tie] = (k - w.sum()) / tie.sum()
    return w


def lift_expected(y, s) -> float:
    k = int(np.ceil(K * len(y)))
    return float((expected_flags(s, k) @ y) / k / y.mean())


def auc_parts(g: pd.DataFrame, col: str) -> pd.Series:
    """Concordance mass of every positive row against the negatives of its
    campus-system-quarter, and the number of those negatives."""
    y, s = g.y.to_numpy(), g[col].to_numpy(float)
    neg = np.sort(s[y == 0])
    lo, hi = np.searchsorted(neg, s, "left"), np.searchsorted(neg, s, "right")
    return pd.Series(np.where(y == 1, lo + 0.5 * (hi - lo), 0.0), index=g.index)


def ratios(x: pd.DataFrame, w: np.ndarray) -> dict:
    r = {}
    for a in ARMS:
        r[f"auc_{a}"] = (w @ x[f"conc_{a}"]) / (w @ x.n_neg)
        r[f"prec_{a}"] = (w @ (x[f"flag_{a}"] * x.y)) / (w @ x[f"flag_{a}"])
        r[f"capt_{a}"] = (w @ (x[f"flag_{a}"] * x.y)) / (w @ x.y)
        r[f"hours_{a}"] = (w @ (x[f"flag_{a}"] * x.hours_next)) / (w @ x.hours_next)
    for m in ("auc", "prec", "capt", "hours"):
        r[f"d_{m}"] = r[f"{m}_model"] - r[f"{m}_rule"]
    return r


def main() -> None:
    d, ref = load()
    # guard: the 12-quarter lifts of the stored table
    ref = ref[(ref.rule == "n100") & (ref.window_q == 12)]
    hold = {"model": 0, "rule": 0}
    n_ev = 0
    for r in ref.itertuples():
        e = d[(d.university == r.campus) & (d.system == r.system)]
        assert len(e) == r.n_eval_rows and e.y.sum() == r.n_eval_pos
        if not r.evaluable:
            continue
        n_ev += 1
        for a, col in ARMS.items():
            v = MET.lift_at_topk(e.y.to_numpy(), e[col].to_numpy(float), K)
            assert abs(v - getattr(r, f"lift_{a}")) < 6e-4, (r.campus, r.system, a)
            hold[a] += v >= 2
    print("guard passed:", n_ev, hold)

    cell = d.groupby(["university", "system", "period_q"], sort=False)
    d["n_neg"] = np.where(d.y == 1, cell.y.transform("size") - cell.y.transform("sum"), 0)
    for a, col in ARMS.items():
        d[f"conc_{a}"] = cell[["y", col]].apply(auc_parts, col).reset_index(
            level=[0, 1, 2], drop=True).reindex(d.index)
        d[f"flag_{a}"] = 0.0
        for _, ix in d.groupby(["university", "period_q"]).groups.items():
            k = int(np.ceil(K * len(ix)))
            # the worklist ranks units within the campus-quarter over all systems
            d.loc[ix, f"flag_{a}"] = expected_flags(d.loc[ix, col].to_numpy(float), k)

    rng = np.random.default_rng(SEED)
    blocks, camp, pairs, quarters = [], [], [], []
    for b, (lo, hi) in BLOCKS.items():
        x = d[d.rel_q.between(lo, hi)].reset_index(drop=True)
        pt = ratios(x, np.ones(len(x)))
        code, _ = pd.factorize(x.university + "|" + x.building)
        cu = x.groupby(code).university.first()
        idx = [np.flatnonzero(cu.to_numpy() == c) for c in cu.unique()]
        draws = []
        for _ in range(N_BOOT):
            m = np.zeros(len(cu))
            for j in idx:
                m += np.bincount(rng.choice(j, len(j)), minlength=len(cu))
            draws.append(ratios(x, m[code]))
        dr = pd.DataFrame(draws)
        for c, g in x.groupby("university"):
            g = g.reset_index(drop=True)
            camp.append({"block": b, "campus": c, "rows": len(g), "pos": int(g.y.sum()),
                         "zero_count_share": float((g.upm_cnt_w4 == 0).mean()),
                         **ratios(g, np.ones(len(g)))})
        cc = pd.DataFrame([z for z in camp if z["block"] == b])
        row = {"block": b, "rows": len(x), "pos": int(x.y.sum()), "campuses": x.university.nunique(),
               "zero_count_share": float((x.upm_cnt_w4 == 0).mean()), **pt}
        for m in ("auc", "prec", "capt", "hours"):
            row[f"d_{m}_lo"], row[f"d_{m}_hi"] = np.percentile(dr[f"d_{m}"], [2.5, 97.5])
            row[f"n_campus_pos_{m}"] = int((cc[f"d_{m}"] > 0).sum())
        P = []
        for (c, s), e in x.groupby(["university", "system"]):
            if e.y.sum() < MIN_POS or len(e) < MIN_ROWS:
                continue
            y = e.y.to_numpy()
            z = {"block": b, "campus": c, "system": s, "rows": len(e), "pos": int(y.sum())}
            for a, col in ARMS.items():
                v = e[col].to_numpy(float)
                z[f"lift_{a}"] = MET.lift_at_topk(y, v, K)
                z[f"liftx_{a}"] = lift_expected(y, v)
            P.append(z)
        pairs += P
        P = pd.DataFrame(P)
        row["evaluable"] = len(P)
        for a in ARMS:
            for t in ("lift", "liftx"):
                row[f"{t}_two_{a}"] = int((P[f"{t}_{a}"] >= 2).sum()) if len(P) else 0
                row[f"{t}_med_{a}"] = float(P[f"{t}_{a}"].median()) if len(P) else None
        row["pairs_model_above"] = int((P.liftx_model > P.liftx_rule).sum()) if len(P) else 0
        blocks.append(row)
    for q, g in d.groupby("rel_q"):
        g = g.reset_index(drop=True)
        quarters.append({"quarter": q + 1, "rows": len(g), "pos": int(g.y.sum()),
                         "campuses": g.university.nunique(),
                         "zero_count_share": float((g.upm_cnt_w4 == 0).mean()),
                         **ratios(g, np.ones(len(g)))})
    T = {"blocks": blocks, "campus": camp, "quarter": quarters, "pairs": pairs}
    for k, v in T.items():
        pd.DataFrame(v).round(5).to_csv(C.TABLES / f"entry_by_quarter_{k}.csv", index=False)
    json.dump({"guard": {"evaluable": n_ev, **{k: int(v) for k, v in hold.items()}},
               "n_boot": N_BOOT, "seed": SEED, "blocks": blocks},
              open(C.METRICS / "entry_by_quarter.json", "w"), indent=2, default=float)
    pd.set_option("display.width", 220, "display.max_columns", 60)
    print(pd.DataFrame(blocks).set_index("block").T.round(3).to_string())
    print(pd.DataFrame(camp)[["block", "campus", "rows", "pos", "zero_count_share", "auc_model",
                              "auc_rule", "d_auc", "d_prec", "d_hours"]].round(3).to_string())
    print(pd.DataFrame(quarters)[["quarter", "rows", "pos", "campuses", "zero_count_share",
                                  "auc_model", "auc_rule", "d_prec", "d_hours"]].round(3).to_string())


if __name__ == "__main__":
    main()
