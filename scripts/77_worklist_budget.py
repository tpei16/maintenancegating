#!/usr/bin/env python
"""
77_worklist_budget.py -- what the cross-site assessment changes in the
quarterly worklist a facility team would receive, at the campus-wide budget of
Eq. (1).

Eq. (1) flags a unit (building system of a building, in a quarter) when its
risk percentile R, the percentile of the screening score within the campus
and quarter over all building systems with ties averaged, is at least 0.90.
The budget B(c, t) of campus c in quarter t is the number of units flagged
that way.  Every policy below spends exactly that budget (P2 may leave part of
it unspent when the campus-quarter holds fewer units of supported systems;
the unspent flags are counted).

POLICIES, per campus and quarter, at the same B(c, t):
  P1 ungated        Eq. (1) as written: R >= 1 - q.
  P2 supported-only the B highest scores among units of supported systems.
  P3 routed         P1's flags, split into engineer-review flags (supported
                    systems) and condition-verification flags (not supported
                    or no score), as in route() of script 45.
  P4 count rule     the B highest prior-year reactive work-order counts
                    (upm_cnt_w4) over all units, ties broken at random
                    (fixed seed).
  P5 hybrid         units of supported systems carry R (model); units of
                    other systems carry the percentile of upm_cnt_w4 within
                    the campus and quarter over all units (ties averaged);
                    the B highest merged percentiles are flagged, ties at
                    random (fixed seed).  Flags in systems that are not
                    supported go to condition verification.
  P6 random         analytic expectation of B units drawn at random.

METRICS (per policy, overall, by assessment state of the unit's system, by
campus, by system group, by pair): flags; precision (share of flags with a
high-burden next quarter, y); capture (flagged high-burden quarters over all
high-burden quarters); reactive labor hours captured (next-quarter
upm_labour of flagged units over the total) and missed; engineer-review and
verification workload.  Contrasts against P1: difference in precision, in
capture, in the share of hours captured, and hours forgone per 100 flags,
100 (H_P1 - H_P) / flags_P1.

UNCERTAINTY: two cluster bootstraps with flags held at their computed values.
(i) campus-cluster: the campuses resampled with replacement (9 clusters; used
for pooled contrasts, coarse); (ii) building-cluster: buildings resampled
with replacement within each campus (used for every per-campus or per-pair
quantity, where a campus bootstrap is not defined, and reported beside (i)
for pooled contrasts).  95% percentile intervals.

DESIGNS:
  spatial   pred_single (f^(-c) scoring c, all quarters) with the held-out
            verdicts of fold_gate_verdicts.csv (certified).
  forward   pred_single_pre2017 (f_h^(-c), trained on rows up to 2016)
            on rows of 2017 to 2019 with the peer-arm verdicts of
            local_history_baseline.csv (cert_peer, verdict_peer).
  custom    --pred-dir/--verdicts/--verdict-col/--scored-col/--label, for a
            later rerun on another forward test.

SEARCH (where the assessment changes the worklist for the better): budget
fraction q in {0.05, 0.10, 0.20}; campus size; UNIFORMAT system group;
the pairs whose ranking fell short of two-fold on the target; forward
against spatial; the cold-start pairs of the forward test.  Each cut is
labelled in the outputs as pre-specified, added before results, or
post hoc.

ADDED AFTER A FIRST LOOK AT THE RESULTS (post hoc, labelled so in the
outputs): (a) per swapped flag, the precision and hours per flag of the flags
P2, P4 and P5 add to P1's worklist minus those of the flags they remove, with
both bootstraps; (b) the verification queue of P3 against a queue of equal
size per campus made of the P1 flags in the systems with the lowest base rate
on the source campuses (does the assessment separate low-yield flags better
than a base-rate rule?); (c) a finer sweep of budget fractions (SWEEP) for the
boundaries; (d) the count rule over 20 other tie-breaking seeds; (e) the
candidate effects read in both designs (cross_design_checks).

COST (stated assumptions, P3 against P1): engineer review costs 1 per flag,
condition verification v in {0.25, 0.5}; verification passes a high-burden
unit on with probability sens in {0.5, 0.8, 1.0} and another unit with
probability fpr in {0.1, 0.3}.

REPRODUCTION (asserted): spatial, q = 0.10: 514,975 units, 51,673 flags,
50,968 engineer-review flags with outcome rate 0.3858 and 705 verification
flags with outcome rate 0.1035 (681 and 0.1013 in pairs with a verdict), as in
route_yield_corrected.json (script 55) and route_aligned_evaluation.json
(script 69); the held-out top-decile lift of every evaluable pair of
fold_gate_verdicts.csv.  Forward: n_eval_rows, n_eval_pos and lift_eval_model
of every pair of local_history_baseline.csv (script 60) and the 61 / 27 / 3
verdict counts of the 91 evaluable pairs.

Nothing is fitted.  CPU only, one thread.

Outputs -> results/metrics/worklist_budget[_label].json
           results/tables/worklist_budget[_label]_policies.csv
           results/tables/worklist_budget[_label]_by_campus.csv
           results/tables/worklist_budget[_label]_withheld_precision.csv
           results/tables/worklist_budget[_label]_search.csv
           results/tables/worklist_budget[_label]_cost.csv
           results/tables/worklist_budget[_label]_sweep.csv
"""
from __future__ import annotations
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import sys, json, time, argparse, hashlib
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmscreen import config as C
from fmscreen import metrics as MET

SEED = C.RANDOM_SEED
KEYS = ["university", "building", "system", "period_q"]
CUTS = {0.05: 0.95, 0.10: 0.90, 0.20: 0.80}      # budget fraction q -> R cut (pre-specified)
SWEEP = [0.02, 0.03, 0.04, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20, 0.30]   # post hoc boundary sweep
MAIN_Q = 0.10
S_CUT = 0.67
POL = ["P1", "P2", "P3", "P4", "P5", "P6"]
POL_NAME = {"P1": "ungated (Eq. 1)", "P2": "supported-only", "P3": "routed",
            "P4": "prior-year count rule", "P5": "hybrid", "P6": "random (expectation)"}
STATES = ["supported", "withheld", "noscore"]
GROUP = {"A": "A Substructure", "B": "B Shell", "C": "C Interiors", "D": "D Services",
         "E": "E Equipment and furnishings", "F": "F Special construction and demolition",
         "G": "G Building sitework"}

DESIGNS = {
    "spatial": {"pred_dir": "data/processed/pred_single",
                "verdicts": "results/tables/fold_gate_verdicts.csv",
                "verdict_col": "certified", "scored_col": None,
                "year_min": None, "year_max": None,
                "eval_col": "heldout_evaluable", "lift_col": "heldout_lift"},
    "forward": {"pred_dir": "data/processed/pred_single_pre2017",
                "verdicts": "results/tables/local_history_baseline.csv",
                "verdict_col": "cert_peer", "scored_col": "verdict_peer",
                "year_min": 2017, "year_max": 2019,
                "eval_col": "evaluable", "lift_col": "lift_eval_model"},
}


# --------------------------------------------------------------------------
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rnd(x, d=4):
    if x is None:
        return None
    x = float(x)
    return None if np.isnan(x) else round(x, d)


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_panel() -> pd.DataFrame:
    p = pd.read_parquet(C.DATA_PROCESSED / "panel_quarter.parquet",
                        columns=[C.COL_UNIV, C.COL_BUILDING, C.COL_SYSTEM, "period_q",
                                 "upm_labour_next", "upm_cnt_w4"])
    p["university"] = p[C.COL_UNIV].astype(str)
    p["building"] = p["university"] + "/" + p[C.COL_BUILDING].astype(str)
    p["system"] = p[C.COL_SYSTEM].astype(str)
    return p[KEYS + ["upm_labour_next", "upm_cnt_w4"]]


def load_design(cfg: dict, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    files = sorted((ROOT / cfg["pred_dir"]).glob("*.parquet"))
    assert files, f"no predictions in {cfg['pred_dir']}"
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d["university"] = d["university"].astype(str)
    d["system"] = d["system"].astype(str)
    # target-scoring predictions: every unit is scored by the model that excluded its campus
    assert (d["held_out"].astype(str) == d["university"]).all(), "units not scored by f^(-c)"
    # Eq. (1): percentile within campus and quarter over all building systems, ties averaged
    d["R"] = d.groupby(["university", "period_q"])["score"].rank(pct=True, method="average")
    yr = d["period_q"] // 4
    # base rate of each building system on the source campuses (all campuses but the target),
    # over the rows available before the evaluation window (all rows in the spatial design)
    src = d if cfg["year_min"] is None else d[yr < cfg["year_min"]]
    tot = src.groupby(["university", "system"])["y"].agg(["sum", "count"])
    sys_tot = tot.groupby("system").sum()
    src_rate = {}
    for (c, k), r in tot.iterrows():
        o = sys_tot.loc[k] - r
        src_rate[(c, k)] = o["sum"] / o["count"] if o["count"] > 0 else np.nan
    keep = np.ones(len(d), bool)
    if cfg["year_min"] is not None:
        keep &= (yr >= cfg["year_min"]).to_numpy()
    if cfg["year_max"] is not None:
        keep &= (yr <= cfg["year_max"]).to_numpy()
    d = d[keep].reset_index(drop=True)
    n = len(d)
    d = d.merge(panel, on=KEYS, how="left", validate="one_to_one")
    assert len(d) == n and d.upm_labour_next.notna().all() and d.upm_cnt_w4.notna().all()
    assert (d.loc[d.y == 1, "upm_labour_next"] > 0).all(), "a high-burden quarter without labor"
    v = pd.read_csv(ROOT / cfg["verdicts"], dtype={"campus": str})
    v["system"] = v["system"].astype(str)
    scored = v if cfg["scored_col"] is None else v[v[cfg["scored_col"]].astype(bool)]
    st = {(c, s): ("supported" if bool(x) else "withheld")
          for c, s, x in zip(scored.campus, scored.system, scored[cfg["verdict_col"]])}
    d["state"] = [st.get((c, s), "noscore") for c, s in zip(d.university, d.system)]
    d["group"] = d.system.str[0]
    sr_ = np.array([src_rate.get((c, k), np.nan) for c, k in zip(d.university, d.system)])
    # a system absent from every source campus has no source base rate: it ranks lowest
    d["src_base"] = np.where(np.isnan(sr_), -1.0, sr_)
    files_hashed = [str(f.relative_to(ROOT)) for f in files] + [cfg["verdicts"]]
    return d, v, files_hashed


# --------------------------------------------------------------------------
# policies
# --------------------------------------------------------------------------
def top_b(cq: np.ndarray, eligible: np.ndarray, key: np.ndarray, tieb: np.ndarray,
          B: np.ndarray) -> np.ndarray:
    """Within each campus-quarter, the B highest keys among eligible units;
    ties in the key broken by tieb (a fixed random draw)."""
    idx = np.flatnonzero(eligible)
    df = pd.DataFrame({"cq": cq[idx], "k": key[idx], "t": tieb[idx], "i": idx})
    df = df.sort_values(["cq", "k", "t"], ascending=[True, False, False], kind="mergesort")
    r = df.groupby("cq", sort=False).cumcount().to_numpy()
    ii = df["i"].to_numpy()
    out = np.zeros(len(cq), bool)
    out[ii[r < B[ii]]] = True
    return out


def policies(d: pd.DataFrame, q: float) -> pd.DataFrame:
    cut = round(1.0 - q, 10)
    cq = d.groupby(["university", "period_q"]).ngroup().to_numpy()
    n_cq = np.bincount(cq)
    p1 = (d["R"].to_numpy() >= cut)
    B_cq = np.bincount(cq, weights=p1.astype(float), minlength=len(n_cq)).astype(int)
    B = B_cq[cq]
    sup = (d["state"].to_numpy() == "supported")
    score = d["score"].to_numpy(np.float64)
    cnt = d["upm_cnt_w4"].to_numpy(np.float64)
    rng = np.random.default_rng([SEED, int(round(q * 1000))])
    tieb = rng.random(len(d))
    p2 = top_b(cq, sup, score, tieb, B)
    p4 = top_b(cq, np.ones(len(d), bool), cnt, tieb, B)
    R_cnt = d.assign(c=cnt).groupby(["university", "period_q"])["c"].rank(
        pct=True, method="average").to_numpy()
    merged = np.where(sup, d["R"].to_numpy(), R_cnt)
    p5 = top_b(cq, np.ones(len(d), bool), merged, tieb, B)
    p6 = B / n_cq[cq]
    # every policy spends the budget of Eq. (1); P2 only up to the supported units
    for name, f in (("P4", p4), ("P5", p5)):
        got = np.bincount(cq, weights=f.astype(float), minlength=len(n_cq)).astype(int)
        assert (got == B_cq).all(), f"{name} does not spend the budget"
    got2 = np.bincount(cq, weights=p2.astype(float), minlength=len(n_cq)).astype(int)
    sup_cq = np.bincount(cq, weights=sup.astype(float), minlength=len(n_cq)).astype(int)
    assert (got2 == np.minimum(B_cq, sup_cq)).all(), "P2 budget"
    assert np.isclose(np.bincount(cq, weights=p6, minlength=len(n_cq)), B_cq).all()
    f = pd.DataFrame({"P1": p1.astype(float), "P2": p2.astype(float), "P3": p1.astype(float),
                      "P4": p4.astype(float), "P5": p5.astype(float), "P6": p6})
    f.attrs["B_total"] = int(B_cq.sum())
    f.attrs["P2_unspent"] = int((B_cq - got2).sum())
    f.attrs["P2_cq_short"] = int((got2 < B_cq).sum())
    f.attrs["n_cq"] = int(len(n_cq))
    return f


# --------------------------------------------------------------------------
# aggregation to cells and bootstrap
# --------------------------------------------------------------------------
BASE_COLS = ["n", "pos", "hours"]


def cell_table(d: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Sums per (campus, building, system): units, high-burden quarters, hours,
    and per policy flags, flagged high-burden quarters and flagged hours; for
    P3 and P5 also the flags in systems that are not supported."""
    y = d["y"].to_numpy(np.float64); h = d["upm_labour_next"].to_numpy(np.float64)
    ns = (d["state"].to_numpy() != "supported").astype(float)
    x = pd.DataFrame({"university": d.university, "building": d.building, "system": d.system,
                      "state": d.state, "group": d.group, "n": 1.0, "pos": y, "hours": h})
    for p in POL:
        w = f[p].to_numpy()
        x[f"{p}_f"] = w; x[f"{p}_fp"] = w * y; x[f"{p}_fh"] = w * h
    for p in ("P3", "P5"):
        w = f[p].to_numpy() * ns
        x[f"{p}_ver"] = w; x[f"{p}_verfp"] = w * y; x[f"{p}_verfh"] = w * h
        x[f"{p}_verfhp"] = w * y * h
    keys = ["university", "building", "system", "state", "group"]
    return x.groupby(keys, sort=True, observed=True).sum(numeric_only=True).reset_index()


VAL_COLS = None


def value_cols(cells: pd.DataFrame) -> list:
    return [c for c in cells.columns if c not in ("university", "building", "system", "state", "group")]


def derive(v: dict) -> dict:
    """Ratios from summed columns (works on scalars or bootstrap vectors)."""
    out = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        for p in POL:
            out[f"{p}_flags"] = v[f"{p}_f"]
            out[f"{p}_precision"] = v[f"{p}_fp"] / v[f"{p}_f"]
            out[f"{p}_capture"] = v[f"{p}_fp"] / v["pos"]
            out[f"{p}_hours_share"] = v[f"{p}_fh"] / v["hours"]
            out[f"{p}_hours_captured"] = v[f"{p}_fh"]
            out[f"{p}_high_burden_captured"] = v[f"{p}_fp"]
            out[f"{p}_high_burden_missed"] = v["pos"] - v[f"{p}_fp"]
            out[f"{p}_hours_missed"] = v["hours"] - v[f"{p}_fh"]
            out[f"{p}_hours_per_100_flags"] = 100 * v[f"{p}_fh"] / v[f"{p}_f"]
            if p != "P1":
                out[f"{p}_d_precision"] = out[f"{p}_precision"] - v["P1_fp"] / v["P1_f"]
                out[f"{p}_d_capture"] = out[f"{p}_capture"] - v["P1_fp"] / v["pos"]
                out[f"{p}_d_hours_share"] = out[f"{p}_hours_share"] - v["P1_fh"] / v["hours"]
                out[f"{p}_hours_forgone_per_100_flags"] = 100 * (v["P1_fh"] - v[f"{p}_fh"]) / v["P1_f"]
        for p in ("P3", "P5"):
            out[f"{p}_verification_flags"] = v[f"{p}_ver"]
            out[f"{p}_engineer_flags"] = v[f"{p}_f"] - v[f"{p}_ver"]
            out[f"{p}_verification_precision"] = v[f"{p}_verfp"] / v[f"{p}_ver"]
            out[f"{p}_engineer_precision"] = (v[f"{p}_fp"] - v[f"{p}_verfp"]) / (v[f"{p}_f"] - v[f"{p}_ver"])
            out[f"{p}_verification_hours"] = v[f"{p}_verfh"]
            out[f"{p}_verification_hours_high_burden"] = v[f"{p}_verfhp"]
            out[f"{p}_verification_share_of_flags"] = v[f"{p}_ver"] / v[f"{p}_f"]
            out[f"{p}_verification_share_of_captured_high_burden"] = v[f"{p}_verfp"] / v[f"{p}_fp"]
            out[f"{p}_verification_share_of_captured_hours"] = v[f"{p}_verfh"] / v[f"{p}_fh"]
        out["units"] = v["n"]; out["pos"] = v["pos"]; out["hours"] = v["hours"]
        out["base_rate"] = v["pos"] / v["n"]
    return out


class Boot:
    """Cluster bootstrap weights for campuses and for buildings within campus."""

    def __init__(self, cells: pd.DataFrame, n_boot: int, seed_tag: int):
        self.camp = sorted(cells.university.unique())
        self.bld = sorted(cells.building.unique())
        self.n_boot = n_boot
        rng = np.random.default_rng([SEED, 77, seed_tag])
        nc = len(self.camp)
        self.Wc = rng.multinomial(nc, np.full(nc, 1.0 / nc), size=n_boot).astype(np.float64)
        b_camp = pd.Series(self.bld).str.split("/").str[0].to_numpy()
        Wb = np.zeros((n_boot, len(self.bld)))
        for c in self.camp:
            ix = np.flatnonzero(b_camp == c)
            Wb[:, ix] = rng.multinomial(len(ix), np.full(len(ix), 1.0 / len(ix)), size=n_boot)
        self.Wb = Wb
        self.camp_ix = {c: i for i, c in enumerate(self.camp)}
        self.bld_ix = {b: i for i, b in enumerate(self.bld)}

    def sums(self, cells: pd.DataFrame, cols: list, kind: str) -> dict:
        if kind == "campus":
            g = cells.groupby("university")[cols].sum()
            M = np.zeros((len(self.camp), len(cols)))
            M[[self.camp_ix[c] for c in g.index]] = g.to_numpy()
            T = self.Wc @ M
        else:
            g = cells.groupby("building")[cols].sum()
            M = np.zeros((len(self.bld), len(cols)))
            M[[self.bld_ix[b] for b in g.index]] = g.to_numpy()
            T = self.Wb @ M
        return {c: T[:, i] for i, c in enumerate(cols)}


def summarize(cells: pd.DataFrame, boot: Boot | None, kinds=("campus", "building")) -> dict:
    cols = value_cols(cells)
    point = {k: (float(x) if np.isfinite(x) else np.nan) for k, x in
             derive({c: np.float64(cells[c].sum()) for c in cols}).items()}
    out = {"point": point}
    if boot is not None:
        for k in kinds:
            bs = derive(boot.sums(cells, cols, k))
            ci = {}
            for m, vec in bs.items():
                vec = np.asarray(vec, float); vec = vec[~np.isnan(vec)]
                ci[m] = ([float(np.quantile(vec, 0.025)), float(np.quantile(vec, 0.975))]
                         if len(vec) > 0.5 * boot.n_boot else None)
            out[f"ci_{k}"] = ci
    return out


# --------------------------------------------------------------------------
# reproduction checks
# --------------------------------------------------------------------------
def check_spatial(d: pd.DataFrame, v: pd.DataFrame, f: pd.DataFrame) -> dict:
    ry = json.load(open(C.METRICS / "route_yield_corrected.json"))["corrected"]
    rae = json.load(open(C.METRICS / "route_aligned_evaluation.json"))["route_aligned"]["reproduction"]
    assert len(d) == ry["n_routed_units"] == 514975, len(d)
    fl = f["P1"].to_numpy() > 0
    sup = d.state.to_numpy() == "supported"
    gated = d.state.to_numpy() != "noscore"
    y = d.y.to_numpy()
    n_eng, n_ver = int((fl & sup).sum()), int((fl & ~sup).sum())
    r_eng, r_ver = y[fl & sup].mean(), y[fl & ~sup].mean()
    n_ver_g = int((fl & ~sup & gated).sum()); r_ver_g = y[fl & ~sup & gated].mean()
    assert n_eng + n_ver == 51673, n_eng + n_ver
    assert n_eng == ry["pma_n"] == rae["decision_tasks"] == 50968, n_eng
    assert n_ver == ry["verify_n"] == rae["verification_tasks"] == 705, n_ver
    assert round(r_eng, 4) == ry["pma_outcome_rate"] and round(r_ver, 4) == ry["verify_outcome_rate"]
    assert n_ver_g == ry["gated_strata_only"]["verify_n"] == 681
    assert round(r_ver_g, 4) == ry["gated_strata_only"]["verify_outcome_rate"]
    assert len(v) == 141 and int(v.certified.sum()) == 98
    # held-out top-decile lift of every evaluable pair (raw score, stable order of the records)
    n_chk = 0
    for r in v[v.heldout_evaluable].itertuples():
        g = d[(d.university == r.campus) & (d.system == r.system)]
        lift = MET.lift_at_topk(g.y.to_numpy(), g.score.to_numpy(), C.TOPK_BUDGET)
        assert abs(round(lift, 3) - r.heldout_lift) < 0.0051, (r.campus, r.system, lift, r.heldout_lift)
        assert len(g) == r.heldout_rows and int(g.y.sum()) == r.heldout_pos
        n_chk += 1
    assert n_chk == 95
    return {"units": len(d), "flags_P1": 51673,
            "engineer_review_flags": n_eng, "engineer_review_outcome_rate": round(float(r_eng), 4),
            "verification_flags": n_ver, "verification_outcome_rate": round(float(r_ver), 4),
            "verification_flags_in_pairs_with_verdict": n_ver_g,
            "verification_outcome_rate_in_pairs_with_verdict": round(float(r_ver_g), 4),
            "heldout_lift_pairs_reproduced": n_chk,
            "verdicts": "141 held-out verdicts, 98 supported",
            "sources": ["results/metrics/route_yield_corrected.json (script 55)",
                        "results/metrics/route_aligned_evaluation.json route_aligned.reproduction (script 69)",
                        "results/tables/fold_gate_verdicts.csv heldout_rows, heldout_pos, heldout_lift"]}


def check_forward(d: pd.DataFrame, v: pd.DataFrame) -> dict:
    n_chk = 0
    for r in v.itertuples():
        g = d[(d.university == r.campus) & (d.system == r.system)]
        assert len(g) == r.n_eval_rows and int(g.y.sum()) == r.n_eval_pos, (r.campus, r.system)
        if r.evaluable:
            lift = MET.lift_at_topk(g.y.to_numpy(), g.score.to_numpy(), C.TOPK_BUDGET)
            assert abs(round(lift, 3) - r.lift_eval_model) < 1e-9, (r.campus, r.system, lift)
            n_chk += 1
    # every unit of the evaluation window belongs to a pair of the table
    assert len(d) == int(v.n_eval_rows.sum()), (len(d), int(v.n_eval_rows.sum()))
    ev = v[v.evaluable]
    counts = {"evaluable": int(len(ev)),
              "supported": int((ev.verdict_peer & ev.cert_peer).sum()),
              "not_supported": int((ev.verdict_peer & ~ev.cert_peer).sum()),
              "no_score": int((~ev.verdict_peer).sum())}
    assert counts == {"evaluable": 91, "supported": 61, "not_supported": 27, "no_score": 3}, counts
    return {"pairs_rows_and_positives_reproduced": int(len(v)),
            "evaluable_pairs_lift_reproduced": n_chk, "verdict_counts_evaluable": counts,
            "units_2017_2019": int(len(d)),
            "sources": ["results/tables/local_history_baseline.csv n_eval_rows, n_eval_pos, "
                        "lift_eval_model, verdict_peer, cert_peer (script 60); manuscript Table forward 61/27/3"]}


# --------------------------------------------------------------------------
# analyses
# --------------------------------------------------------------------------
def flat(prefix: dict, s: dict, metrics: list, kinds=("campus", "building")) -> dict:
    row = dict(prefix)
    for m in metrics:
        row[m] = s["point"].get(m)
        for k in kinds:
            ci = s.get(f"ci_{k}", {}).get(m)
            row[f"{m}_lo_{k}"], row[f"{m}_hi_{k}"] = (ci if ci else (None, None))
    return row


def displaced_added(d: pd.DataFrame, f: pd.DataFrame, p: str) -> dict:
    """Flags that a policy removes from P1's worklist and the flags it adds."""
    a, b = f["P1"].to_numpy() > 0, f[p].to_numpy() > 0
    y = d.y.to_numpy(); h = d.upm_labour_next.to_numpy()
    out = {}
    for name, m in (("removed", a & ~b), ("added", ~a & b), ("kept", a & b)):
        out[name] = {"flags": int(m.sum()),
                     "precision": rnd(y[m].mean()) if m.any() else None,
                     "hours_per_100_flags": rnd(100 * h[m].mean(), 1) if m.any() else None,
                     "by_state": {s: int((m & (d.state.to_numpy() == s)).sum()) for s in STATES}}
    return out


def withheld_precision(d: pd.DataFrame, f: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """Precision of P1's flags in not-supported systems against those in
    supported systems, per campus and overall, with building-cluster
    intervals of the difference."""
    fl = f["P1"].to_numpy() > 0
    x = d.loc[fl, ["university", "building", "state", "y", "upm_labour_next"]].copy()
    x["ns"] = (x.state != "supported").astype(float)
    x["w"] = (x.state == "withheld").astype(float)
    x["s"] = (x.state == "supported").astype(float)
    for k in ("ns", "w", "s"):
        x[f"{k}_y"] = x[k] * x.y; x[f"{k}_h"] = x[k] * x.upm_labour_next
    cols = ["ns", "w", "s", "ns_y", "w_y", "s_y", "ns_h", "w_h", "s_h"]
    rows = []
    for c in ["all"] + sorted(d.university.unique(), key=lambda z: int(z)):
        sub = x if c == "all" else x[x.university == c]
        t = sub[cols].sum()
        row = {"campus": c, "flags_supported": int(t.s), "flags_withheld": int(t.w),
               "flags_no_score": int(t.ns - t.w),
               "precision_supported": rnd(t.s_y / t.s) if t.s else None,
               "precision_withheld": rnd(t.w_y / t.w) if t.w else None,
               "precision_not_supported_or_no_score": rnd(t.ns_y / t.ns) if t.ns else None,
               "hours_per_flag_supported": rnd(t.s_h / t.s, 2) if t.s else None,
               "hours_per_flag_not_supported_or_no_score": rnd(t.ns_h / t.ns, 2) if t.ns else None}
        if t.s and t.ns:
            row["d_precision_ns_minus_s"] = rnd(t.ns_y / t.ns - t.s_y / t.s)
            S = boot.sums(sub, cols, "building")
            with np.errstate(divide="ignore", invalid="ignore"):
                dv = S["ns_y"] / S["ns"] - S["s_y"] / S["s"]
            dv = dv[~np.isnan(dv)]
            row["d_lo_building"], row["d_hi_building"] = (rnd(np.quantile(dv, 0.025)),
                                                          rnd(np.quantile(dv, 0.975)))
            if c == "all":
                S = boot.sums(sub, cols, "campus")
                with np.errstate(divide="ignore", invalid="ignore"):
                    dv = S["ns_y"] / S["ns"] - S["s_y"] / S["s"]
                dv = dv[~np.isnan(dv)]
                row["d_lo_campus"], row["d_hi_campus"] = (rnd(np.quantile(dv, 0.025)),
                                                          rnd(np.quantile(dv, 0.975)))
        rows.append(row)
    return pd.DataFrame(rows)


def cost_table(s: dict, design: str, q: float) -> list:
    """P3 against P1 under stated assumptions.  Engineer review of a flag costs
    1 unit; condition verification costs v (0.25 or 0.5); verification passes
    a high-burden unit on to engineer review with probability sens and a
    unit without a high-burden quarter with probability fpr.  High-burden
    quarters reaching engineer review under P3 = those among engineer-review
    flags + sens x those among verification flags."""
    pt = s["point"]
    rows = []
    n1 = pt["P1_flags"]; h1 = pt["P1_hours_captured"]; fp1 = pt["P1_precision"] * n1
    n_ver = pt["P3_verification_flags"]; n_eng = pt["P3_engineer_flags"]
    ver_pos = pt["P3_verification_precision"] * n_ver
    for v in (0.25, 0.5):
        for sens in (0.5, 0.8, 1.0):
            for fpr in (0.1, 0.3):
                cost3 = n_eng + v * n_ver + sens * ver_pos + fpr * (n_ver - ver_pos)
                h3 = (pt["P3_hours_captured"] - pt["P3_verification_hours"]
                      + sens * pt["P3_verification_hours_high_burden"]
                      + fpr * (pt["P3_verification_hours"] - pt["P3_verification_hours_high_burden"]))
                rows.append({"design": design, "q": q, "verification_cost": v,
                             "verification_sensitivity": sens, "verification_false_pass": fpr,
                             "P1_cost": n1, "P3_cost": rnd(cost3, 1),
                             "P3_minus_P1_cost": rnd(cost3 - n1, 1),
                             "P1_high_burden_captured": rnd(fp1, 1),
                             "P3_high_burden_captured": rnd(pt["P3_engineer_precision"] * n_eng + sens * ver_pos, 1),
                             "P1_hours_captured": rnd(pt["P1_hours_captured"], 1),
                             "P3_hours_reaching_engineer_review": rnd(h3, 1),
                             "P3_minus_P1_hours": rnd(h3 - pt["P1_hours_captured"], 1),
                             "P3_minus_P1_cost_per_100_flags": rnd(100 * (cost3 - n1) / n1, 2),
                             "verification_flags": int(n_ver)})
    return rows



def _ci(vec: np.ndarray) -> list | None:
    vec = np.asarray(vec, float); vec = vec[~np.isnan(vec)]
    return [rnd(np.quantile(vec, 0.025)), rnd(np.quantile(vec, 0.975))] if len(vec) else None


def swap_ci(d: pd.DataFrame, f: pd.DataFrame, boot: Boot, p: str) -> dict:
    """Per swapped flag: precision and hours per flag of the flags a policy
    adds to P1's worklist minus those of the flags it removes."""
    a, b = f["P1"].to_numpy() > 0, f[p].to_numpy() > 0
    y = d.y.to_numpy(float); h = d.upm_labour_next.to_numpy(float)
    rem, add = (a & ~b).astype(float), (~a & b).astype(float)
    x = pd.DataFrame({"university": d.university, "building": d.building,
                      "r": rem, "ry": rem * y, "rh": rem * h, "a": add, "ay": add * y, "ah": add * h})
    x = x[(rem + add) > 0]
    cols = ["r", "ry", "rh", "a", "ay", "ah"]

    def der(t):
        with np.errstate(divide="ignore", invalid="ignore"):
            return {"d_precision": t["ay"] / t["a"] - t["ry"] / t["r"],
                    "d_hours_per_flag": t["ah"] / t["a"] - t["rh"] / t["r"]}
    t = {c: np.float64(x[c].sum()) for c in cols}
    out = {"n_swapped": int(t["r"]), "point": {k: rnd(v) for k, v in der(t).items()}}
    if t["r"] > 0:
        for k in ("campus", "building"):
            bs = der(boot.sums(x, cols, k))
            out[f"ci_{k}"] = {m: _ci(v) for m, v in bs.items()}
    return out


def queue_compare(d: pd.DataFrame, f: pd.DataFrame, boot: Boot) -> dict:
    """The verification queue of P3 against a queue of the same size per campus
    made of the P1 flags whose building systems have the lowest base rate on
    the source campuses (ties at random, seed 42).  Post hoc: asks whether the
    assessment separates low-yield flags better than the system base rate the
    source campuses already show."""
    fl = f["P1"].to_numpy() > 0
    ns = d.state.to_numpy() != "supported"
    y = d.y.to_numpy(float); h = d.upm_labour_next.to_numpy(float)
    rng = np.random.default_rng([SEED, 7701])
    tieb = rng.random(len(d))
    alt = np.zeros(len(d), bool)
    for c in d.university.unique():
        idx = np.flatnonzero(fl & (d.university.to_numpy() == c))
        k = int((ns[idx]).sum())
        if k == 0:
            continue
        o = np.lexsort((tieb[idx], d.src_base.to_numpy()[idx]))
        alt[idx[o[:k]]] = True
    q3 = fl & ns
    x = pd.DataFrame({"university": d.university, "building": d.building,
                      "f": fl.astype(float), "fy": fl * y, "fh": fl * h,
                      "g": q3.astype(float), "gy": q3 * y, "gh": q3 * h,
                      "b": alt.astype(float), "by": alt * y, "bh": alt * h})
    x = x[fl]
    cols = ["f", "fy", "fh", "g", "gy", "gh", "b", "by", "bh"]

    def der(t):
        with np.errstate(divide="ignore", invalid="ignore"):
            return {"assessment_queue_precision": t["gy"] / t["g"],
                    "base_rate_queue_precision": t["by"] / t["b"],
                    "d_precision_assessment_minus_base_rate": t["gy"] / t["g"] - t["by"] / t["b"],
                    "assessment_queue_share_of_captured_hours": t["gh"] / t["fh"],
                    "base_rate_queue_share_of_captured_hours": t["bh"] / t["fh"],
                    "d_hours_share_assessment_minus_base_rate": (t["gh"] - t["bh"]) / t["fh"],
                    "assessment_queue_share_of_captured_high_burden": t["gy"] / t["fy"],
                    "base_rate_queue_share_of_captured_high_burden": t["by"] / t["fy"],
                    "assessment_queue_hours_per_flag": t["gh"] / t["g"],
                    "base_rate_queue_hours_per_flag": t["bh"] / t["b"]}
    t = {c: np.float64(x[c].sum()) for c in cols}
    out = {"queue_flags": int(t["g"]), "overlap_flags": int((q3 & alt).sum()),
           "point": {k: rnd(v) for k, v in der(t).items()}}
    if t["g"] > 0:
        for k in ("campus", "building"):
            bs = der(boot.sums(x, cols, k))
            out[f"ci_{k}"] = {m: _ci(v) for m, v in bs.items()
                              if m.startswith("d_")}
    return out


def p4_tie_seeds(d: pd.DataFrame, n_seeds: int = 20) -> dict:
    """Spread of the count rule's precision and share of hours over other random
    tie-breaks at the budget boundary (the count is discrete and ties widely)."""
    y = d.y.to_numpy(float); h = d.upm_labour_next.to_numpy(float)
    cq = d.groupby(["university", "period_q"]).ngroup().to_numpy()
    cnt = d["upm_cnt_w4"].to_numpy(np.float64)
    out = {}
    for q in CUTS:
        a = d["R"].to_numpy() >= round(1.0 - q, 10)
        B = np.bincount(cq, weights=a.astype(float)).astype(int)[cq]
        pr, hs = [], []
        for r in range(n_seeds):
            t = np.random.default_rng([SEED, 4400, r]).random(len(d))
            f = top_b(cq, np.ones(len(d), bool), cnt, t, B)
            pr.append(y[f].mean()); hs.append(h[f].sum() / h.sum())
        out[str(q)] = {"n_seeds": n_seeds, "precision_min": rnd(min(pr)), "precision_max": rnd(max(pr)),
                       "hours_share_min": rnd(min(hs)), "hours_share_max": rnd(max(hs)),
                       "P1_precision": rnd(y[a].mean()), "P1_hours_share": rnd(h[a].sum() / h.sum())}
    return out


def sweep(d: pd.DataFrame, name: str) -> pd.DataFrame:
    """Point estimates over a finer grid of budget fractions (post hoc), to
    state the boundary of any effect as a number."""
    y = d.y.to_numpy(float); h = d.upm_labour_next.to_numpy(float)
    ns = d.state.to_numpy() != "supported"
    rows = []
    for q in SWEEP:
        f = policies(d, q)
        a = f["P1"].to_numpy() > 0
        r = {"design": name, "q": q, "B": int(a.sum()),
             "P1_precision": rnd(y[a].mean()), "P1_hours_share": rnd(h[a].sum() / h.sum()),
             "P3_verification_flags": int((a & ns).sum()),
             "P3_verification_precision": rnd(y[a & ns].mean()) if (a & ns).any() else None,
             "P3_engineer_precision": rnd(y[a & ~ns].mean()),
             "P3_verification_hours_per_flag": rnd(h[a & ns].mean(), 2) if (a & ns).any() else None,
             "P3_engineer_hours_per_flag": rnd(h[a & ~ns].mean(), 2)}
        for p in ("P2", "P4", "P5"):
            b = f[p].to_numpy() > 0
            rem, add = a & ~b, ~a & b
            r[f"{p}_d_precision"] = rnd(y[b].mean() - y[a].mean(), 5)
            r[f"{p}_d_hours_share"] = rnd((h[b].sum() - h[a].sum()) / h.sum(), 5)
            r[f"{p}_hours_forgone_per_100_flags"] = rnd(100 * (h[a].sum() - h[b].sum()) / a.sum(), 2)
            r[f"{p}_n_swapped"] = int(rem.sum())
            r[f"{p}_swap_d_precision"] = rnd(y[add].mean() - y[rem].mean()) if rem.any() else None
            r[f"{p}_swap_d_hours_per_flag"] = rnd(h[add].mean() - h[rem].mean(), 2) if rem.any() else None
        rows.append(r)
    return pd.DataFrame(rows)


def run_design(name: str, cfg: dict, panel: pd.DataFrame, n_boot: int, label: str) -> dict:
    t0 = time.time()
    d, v, files = load_design(cfg, panel)
    print(f"[77] {name}: {len(d)} units, states {d.state.value_counts().to_dict()}", flush=True)
    res = {"config": cfg, "inputs": files, "n_units": int(len(d)),
           "units_by_state": d.state.value_counts().to_dict(),
           "n_campuses": int(d.university.nunique()), "n_buildings": int(d.building.nunique())}
    fs = {q: policies(d, q) for q in CUTS}
    if name == "spatial":
        res["reproduction"] = check_spatial(d, v, fs[MAIN_Q])
    elif name == "forward":
        res["reproduction"] = check_forward(d, v)
    print(f"[77] {name}: reproduction {res.get('reproduction')}", flush=True)

    # pair-level attributes for the cuts
    lift_col, eval_col = cfg.get("lift_col"), cfg.get("eval_col")
    shortfall = set()
    if lift_col and lift_col in v.columns and eval_col in v.columns:
        sv = v[v[eval_col].astype(bool) & (v[lift_col] < 2.0)]
        shortfall = set(zip(sv.campus, sv.system.astype(str)))
    res["shortfall_pairs"] = sorted(f"{c}/{s}" for c, s in shortfall)
    cold = set()
    if name == "forward":
        dl = pd.read_csv(C.TABLES / "direct_local_validation.csv", dtype={"campus": str})
        cold = set((c, s) for c, s, a in zip(dl.campus, dl.system, dl.all_verdict)
                   if a == "no local evaluation")
    size = (d.groupby(["university", "period_q"]).size().groupby("university").mean())
    med = float(size.median())
    res["campus_units_per_quarter"] = {c: rnd(x, 1) for c, x in size.items()}
    res["campus_size_median_units_per_quarter"] = med

    pol_rows, camp_rows, search_rows, cost_rows = [], [], [], []
    metrics_main = []
    for p in POL:
        metrics_main += [f"{p}_flags", f"{p}_precision", f"{p}_capture", f"{p}_hours_share",
                         f"{p}_high_burden_captured", f"{p}_high_burden_missed",
                         f"{p}_hours_captured", f"{p}_hours_missed", f"{p}_hours_per_100_flags"]
        if p != "P1":
            metrics_main += [f"{p}_d_precision", f"{p}_d_capture", f"{p}_d_hours_share",
                             f"{p}_hours_forgone_per_100_flags"]
    for p in ("P3", "P5"):
        metrics_main += [f"{p}_verification_flags", f"{p}_engineer_flags",
                         f"{p}_verification_precision", f"{p}_engineer_precision",
                         f"{p}_verification_hours", f"{p}_verification_share_of_flags",
                         f"{p}_verification_share_of_captured_high_burden",
                         f"{p}_verification_share_of_captured_hours"]
    metrics_main += ["units", "pos", "hours", "base_rate"]

    res["by_budget"] = {}
    for q, f in fs.items():
        cells = cell_table(d, f)
        boot = Boot(cells, n_boot, int(round(q * 1000)))
        blk = {"B_total": f.attrs["B_total"], "n_campus_quarters": f.attrs["n_cq"],
               "P2_unspent_flags": f.attrs["P2_unspent"],
               "P2_campus_quarters_short": f.attrs["P2_cq_short"]}
        s_all = summarize(cells, boot)
        blk["overall"] = s_all
        pol_rows.append(flat({"design": name, "q": q, "split": "all", "value": "all"}, s_all, metrics_main))
        # by assessment state of the unit's system
        blk["by_state"] = {}
        for st in STATES:
            sub = cells[cells.state == st]
            if len(sub) == 0:
                continue
            ss = summarize(sub, boot)
            blk["by_state"][st] = ss
            pol_rows.append(flat({"design": name, "q": q, "split": "state", "value": st}, ss, metrics_main))
        blk["displaced_added"] = {p: displaced_added(d, f, p) for p in ("P2", "P4", "P5")}
        blk["swap"] = {p: swap_ci(d, f, boot, p) for p in ("P2", "P4", "P5")}
        blk["queue_vs_base_rate_routing_post_hoc"] = queue_compare(d, f, boot)
        # by campus (building-cluster intervals)
        for c in sorted(cells.university.unique(), key=lambda z: int(z)):
            sc = summarize(cells[cells.university == c], boot, kinds=("building",))
            row = flat({"design": name, "q": q, "campus": c,
                        "units_per_quarter": rnd(size[c], 1),
                        "size_class": "large" if size[c] > med else "small"},
                       sc, metrics_main, kinds=("building",))
            camp_rows.append(row)
        # ---- search cuts ----
        def add_cut(cut, value, sub, status):
            if len(sub) == 0 or sub["P1_f"].sum() == 0:
                return
            ss = summarize(sub, boot, kinds=("building",) if cut in ("campus",) else ("campus", "building"))
            search_rows.append(flat({"design": name, "q": q, "cut": cut, "value": value,
                                     "status": status}, ss,
                                    ["P1_flags", "P1_precision", "P1_hours_share", "P1_hours_per_100_flags",
                                     "P2_d_precision", "P2_d_hours_share", "P2_hours_forgone_per_100_flags",
                                     "P4_d_precision", "P4_d_hours_share", "P4_hours_forgone_per_100_flags",
                                     "P5_d_precision", "P5_d_hours_share", "P5_hours_forgone_per_100_flags",
                                     "P6_d_hours_share", "P3_verification_flags", "P5_verification_flags",
                                     "P3_verification_precision", "P3_engineer_precision",
                                     "P3_verification_share_of_flags",
                                     "P3_verification_share_of_captured_high_burden",
                                     "P3_verification_share_of_captured_hours"],
                                    kinds=("building",) if cut in ("campus",) else ("campus", "building")))
        add_cut("budget", f"q={q}", cells, "pre-specified")
        for sc_ in ("small", "large"):
            cs = [c for c in size.index if (size[c] > med) == (sc_ == "large")]
            add_cut("campus_size", f"{sc_} (units per quarter {'>' if sc_ == 'large' else '<='} {med:.0f})",
                    cells[cells.university.isin(cs)], "pre-specified")
        for g in sorted(cells.group.unique()):
            add_cut("system_group", GROUP.get(g, g), cells[cells.group == g], "pre-specified")
        pair_key = list(zip(cells.university, cells.system))
        if shortfall:
            m = np.array([k in shortfall for k in pair_key])
            add_cut("shortfall_pairs", "pairs below two-fold on the target (outcome-defined)",
                    cells[m], "pre-specified; defined by target outcomes")
            for st in ("supported", "withheld"):
                add_cut("shortfall_pairs", f"shortfall and {st}", cells[m & (cells.state == st).to_numpy()],
                        "pre-specified; defined by target outcomes")
            ev = set(zip(v[v[eval_col].astype(bool)].campus, v[v[eval_col].astype(bool)].system.astype(str)))
            m2 = np.array([(k in ev) and (k not in shortfall) for k in pair_key])
            add_cut("shortfall_pairs", "pairs reaching two-fold on the target", cells[m2],
                    "pre-specified; defined by target outcomes")
        if cold:
            m = np.array([k in cold for k in pair_key])
            add_cut("cold_start", "pairs without direct local validation before 2017", cells[m],
                    "added before results (intended use)")
            add_cut("cold_start", "pairs with direct local validation before 2017", cells[~m],
                    "added before results (intended use)")
        res["by_budget"][str(q)] = blk
        cost_rows += cost_table(s_all, name, q)
        print(f"[77] {name} q={q}: B={f.attrs['B_total']} "
              f"P1 prec {s_all['point']['P1_precision']:.4f} hours {s_all['point']['P1_hours_share']:.4f} | "
              f"P2 dH {s_all['point']['P2_d_hours_share']:+.4f} | P4 dH {s_all['point']['P4_d_hours_share']:+.4f} | "
              f"P5 dH {s_all['point']['P5_d_hours_share']:+.4f} | ver {s_all['point']['P3_verification_flags']:.0f}",
              flush=True)
    wp = withheld_precision(d, fs[MAIN_Q], Boot(cell_table(d, fs[MAIN_Q]), n_boot, 10))
    wp.insert(0, "design", name)
    res["withheld_precision_q010"] = wp.to_dict(orient="records")
    sw = sweep(d, name)
    res["P4_tie_break_seeds"] = p4_tie_seeds(d)
    res["sweep_post_hoc"] = sw.to_dict(orient="records")
    res["runtime_seconds"] = round(time.time() - t0, 1)
    return {"sweep": sw, "json": res, "policies": pd.DataFrame(pol_rows), "by_campus": pd.DataFrame(camp_rows),
            "search": pd.DataFrame(search_rows), "cost": pd.DataFrame(cost_rows),
            "withheld": wp, "frame": d, "flags": fs}


def cross_checks(res: dict) -> dict:
    """Each candidate effect read in both designs, so that one design checks
    the other.  The candidate list was fixed after a first look at the results
    (post hoc), except C1 (precision of P1's flags by assessment state, pre-specified)."""
    out = {}

    def wp(name):
        w = res[name]["withheld"]; r = w[w.campus == "all"].iloc[0]
        return {"precision_supported": r.precision_supported,
                "precision_not_supported_or_no_score": r.precision_not_supported_or_no_score,
                "hours_per_flag_supported": r.hours_per_flag_supported,
                "hours_per_flag_not_supported_or_no_score": r.hours_per_flag_not_supported_or_no_score,
                "d_precision": r.d_precision_ns_minus_s,
                "ci_campus": [r.d_lo_campus, r.d_hi_campus], "ci_building": [r.d_lo_building, r.d_hi_building]}
    out["C1_flags_outside_supported_systems_lower_precision_q010"] = {
        "status": "pre-specified", **{n: wp(n) for n in res}}
    for cid, p, q, m in (("C2_P2_swap_gains_hours_per_flag_q010", "P2", "0.1", "d_hours_per_flag"),
                         ("C3_P2_swap_gains_precision_q005", "P2", "0.05", "d_precision"),
                         ("C3b_P2_swap_gains_hours_per_flag_q005", "P2", "0.05", "d_hours_per_flag"),
                         ("C4_P5_swap_gains_hours_per_flag_q010", "P5", "0.1", "d_hours_per_flag"),
                         ("C4b_P5_swap_gains_precision_q005", "P5", "0.05", "d_precision"),
                         ("C8_P4_count_rule_gains_hours_per_flag_q010", "P4", "0.1", "d_hours_per_flag"),
                         ("C8b_P4_count_rule_loses_precision_q010", "P4", "0.1", "d_precision")):
        out[cid] = {"status": "post hoc"}
        for n in res:
            sw = res[n]["json"]["by_budget"][q]["swap"][p]
            out[cid][n] = {"n_swapped": sw["n_swapped"], "point": sw["point"][m],
                           "ci_campus": sw.get("ci_campus", {}).get(m),
                           "ci_building": sw.get("ci_building", {}).get(m)}
    out["C5_shortfall_withheld_flags_low_precision_q010"] = {"status": "pre-specified (cut); outcome-defined"}
    out["C7_large_campuses_gain_more_hours_from_P2_q010"] = {"status": "pre-specified (cut)"}
    out["C6_assessment_queue_vs_base_rate_queue_q010"] = {"status": "post hoc"}
    for n in res:
        s = res[n]["search"]; s = s[s.q == 0.1]
        sf = {}
        for val in ("shortfall and supported", "shortfall and withheld"):
            r = s[(s.cut == "shortfall_pairs") & (s.value == val)]
            if len(r):
                r = r.iloc[0]
                sf[val] = {"P1_flags": r.P1_flags, "P1_precision": r.P1_precision,
                           "P1_hours_per_100_flags": r.P1_hours_per_100_flags}
        out["C5_shortfall_withheld_flags_low_precision_q010"][n] = sf
        cs = {}
        for _, r in s[s.cut == "campus_size"].iterrows():
            cs[r.value] = {"P1_flags": r.P1_flags, "P3_verification_flags": r.P3_verification_flags,
                           "P2_d_hours_share": r.P2_d_hours_share,
                           "ci_campus": [r.P2_d_hours_share_lo_campus, r.P2_d_hours_share_hi_campus],
                           "ci_building": [r.P2_d_hours_share_lo_building, r.P2_d_hours_share_hi_building],
                           "P2_d_precision": r.P2_d_precision}
        out["C7_large_campuses_gain_more_hours_from_P2_q010"][n] = cs
        out["C6_assessment_queue_vs_base_rate_queue_q010"][n] = \
            res[n]["json"]["by_budget"]["0.1"]["queue_vs_base_rate_routing_post_hoc"]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--designs", default="spatial,forward",
                    help="comma list of built-in designs to run (spatial, forward)")
    ap.add_argument("--pred-dir", default=None, help="custom design: prediction folder")
    ap.add_argument("--verdicts", default=None, help="custom design: verdict table")
    ap.add_argument("--verdict-col", default="certified")
    ap.add_argument("--scored-col", default=None)
    ap.add_argument("--year-min", type=int, default=None)
    ap.add_argument("--year-max", type=int, default=None)
    ap.add_argument("--eval-col", default=None)
    ap.add_argument("--lift-col", default=None)
    ap.add_argument("--label", default="")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--scratch-out", default=None,
                    help="write every output into this folder instead of results/ (test runs)")
    args = ap.parse_args()
    t0 = time.time()
    suf = f"_{args.label}" if args.label else ""
    mdir = Path(args.scratch_out) if args.scratch_out else C.METRICS
    tdir = Path(args.scratch_out) if args.scratch_out else C.TABLES
    out_json = mdir / f"worklist_budget{suf}.json"
    outs = {k: tdir / f"worklist_budget{suf}_{k}.csv"
            for k in ("policies", "by_campus", "withheld_precision", "search", "cost", "sweep")}
    for p in [out_json, *outs.values()]:
        assert not p.exists(), f"{p.name} exists; this script does not overwrite stored results"

    designs = {k: DESIGNS[k] for k in args.designs.split(",") if k}
    if args.pred_dir:
        assert args.verdicts and args.label, "a custom design needs --verdicts and --label"
        designs[args.label] = {"pred_dir": args.pred_dir, "verdicts": args.verdicts,
                               "verdict_col": args.verdict_col, "scored_col": args.scored_col,
                               "year_min": args.year_min, "year_max": args.year_max,
                               "eval_col": args.eval_col, "lift_col": args.lift_col}
    panel = load_panel()
    results = {k: run_design(k, cfg, panel, args.n_boot, args.label) for k, cfg in designs.items()}

    cross = None
    if "spatial" in results and "forward" in results:
        cross = cross_checks({k: results[k] for k in ("spatial", "forward")})
    hashed = sorted({f for r in results.values() for f in r["json"]["inputs"]} |
                    {"data/processed/panel_quarter.parquet",
                     "results/metrics/route_yield_corrected.json",
                     "results/metrics/route_aligned_evaluation.json",
                     "results/tables/direct_local_validation.csv"})
    out = {
        "script": "scripts/77_worklist_budget.py",
        "definitions": {
            "unit": "building system of a building in a quarter (one row of the prediction files)",
            "budget": "B(c,t) = number of units of campus c in quarter t with R >= 1 - q, R the Eq. (1) "
                      "percentile within campus and quarter over all building systems, ties averaged; "
                      "q = 0.10 is Eq. (1) as written",
            "policies": {
                "P1": "Eq. (1): flag R >= 1 - q",
                "P2": "the B(c,t) highest scores among units of supported systems; unspent when fewer",
                "P3": "P1's flags; engineer review for supported systems, condition verification for "
                      "not supported or no score",
                "P4": "the B(c,t) highest upm_cnt_w4 over all units, ties at random (seed 42)",
                "P5": "merged percentile: R for units of supported systems, percentile of upm_cnt_w4 within "
                      "campus and quarter (ties averaged) for the others; top B(c,t), ties at random (seed 42); "
                      "flags outside supported systems go to verification",
                "P6": "expectation of B(c,t) units drawn at random within campus and quarter"},
            "high_burden": "y = 1, next-quarter reactive labor above the system-specific p75 threshold",
            "hours": "upm_labour_next, the next-quarter reactive labor hours of the unit",
            "precision": "flagged high-burden quarters / flags",
            "capture": "flagged high-burden quarters / all high-burden quarters",
            "hours_share": "flagged next-quarter reactive hours / all next-quarter reactive hours",
            "hours_forgone_per_100_flags": "100 (hours captured by P1 - hours captured by P) / flags of P1",
            "verification_workload": "flags of P3 or P5 in systems that are not supported or have no score",
            "bootstrap": (f"{args.n_boot} replicates; campus-cluster (campuses with replacement) for pooled "
                          "contrasts, building-cluster (buildings with replacement within campus) for "
                          "per-campus quantities and beside the campus bootstrap for pooled ones; flags held "
                          "at their values; 95% percentile intervals"),
            "states": "supported (verdict S >= 0.67), withheld (verdict, S < 0.67), noscore (no verdict)",
        },
        "input_sha256": {f: sha256(ROOT / f) for f in hashed},
        "designs": {k: r["json"] for k, r in results.items()},
        "cross_design_checks": cross,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    json.dump(jsonable(out), open(out_json, "w"), indent=2)
    for k, key in (("policies", "policies"), ("by_campus", "by_campus"),
                   ("withheld_precision", "withheld"), ("search", "search"), ("cost", "cost"),
                   ("sweep", "sweep")):
        tab = pd.concat([r[key] for r in results.values()], ignore_index=True)
        for c in tab.columns:
            if tab[c].dtype == float:
                tab[c] = tab[c].round(5)
        tab.to_csv(outs[k], index=False)
    print(f"[77] wrote {out_json.name} and {', '.join(p.name for p in outs.values())} "
          f"in {out['runtime_seconds']} s", flush=True)


if __name__ == "__main__":
    main()
