#!/usr/bin/env python
"""
76_campus_entry_forward.py -- forward tests of the source-campus assessment at
the quarter a campus enters the records, and at several decision dates, with
every label used for a decision observed before that decision.

DECISION-DATE CONVENTION
  strict  A decision taken at the start of quarter t may use a training row of
          quarter q only if its label (the burden of quarter q+1) had been
          observed before t, i.e. q <= t - 2.  Severity thresholds, reactive
          premiums, peer evidence and the prior-record-trace table use only such
          rows.  The ranking is applied to target rows of quarter q >= t.
  legacy  The convention of scripts/60_local_history_baseline.py: training rows
          of year <= HIST_END (2016), evaluation in 2017 to 2019.  Used here
          only for the reproduction guard.

DEPLOYED CONFIGURATION (as script 60): severity_labour | p75 | M1 | gbdt on CPU,
through fmscreen.engine.evaluate_split; thresholds fitted on the training rows
of each split.  Gates: script 45's gates_for (double nesting, decision-time
ranking R_quarter, capped transfer gate).  A stratum with < 20 positives or
< 200 rows receives no verdict; supported means S >= S_CUT.  Outcome: top-decile
lift of the target-scoring model within (campus, system) over the evaluation
window, evaluable with >= 10 positives and >= 100 rows; holds when lift >= 2.
Lift intervals: building-cluster bootstrap, 1000 draws, seed 42.  The prior-year
reactive count rule (upm_cnt_w4) is scored on the same rows.

FITS.  A fit is identified by (feature layer, decision quarter t, training
campus set).  It is trained on the strict rows of its training campuses and
scores every row of every campus outside that set, so one fit serves every
target and every peer that it may legitimately read.  Asserted in every fit:
no training row has q > t - 2, and no scored campus is in the training set.

DESIGNS (run in this order; each writes its outputs when it completes)
  0  Reproduction guard: legacy mode, HIST_END 2016, must reproduce script 60's
     stored single-fit scores (pred_single_pre2017) and pair-fit scores
     (pred_pair_pre2017) exactly, and its peer-arm verdicts, S, gate states
     and realized lifts in results/tables/local_history_baseline.csv.  Abort
     otherwise.
  1  ENTRY.  Targets: campuses whose first panel year is >= 2012.  Decision
     quarter t_c under two rules, reported side by side:
       first  the first quarter with any panel row of c;
       n100   the first quarter with >= 100 panel rows of c (PRIMARY, fixed
              before any outcome was computed: the screen ranks units within
              a campus, 100 rows is the evaluability floor of a ranking, and
              the first quarters of campuses 1, 4, 7 and 2 hold 1 to 51 rows,
              the start of a data migration rather than a portfolio).
     Sources: every other campus with rows q <= t_c - 2.  Peer evidence for
     source d through the fit on the sources other than d, scoring d's strict
     rows (double nesting; c is never in any training set).  Target ranking:
     the fit on all sources, scoring c's rows in [t_c, t_c + W), W = 12
     (primary) and 8, truncated at the campus's data end.
  2  ORIGIN.  t = 2015Q1, 2016Q1, 2017Q1, 2018Q1.  Every campus with rows in
     [t, t + 8) is a target; peers are the other campuses with strict rows.
     Each target pair is flagged cold start when the campus's own strict rows
     before t give no local verdict (script 60's local construction: years as
     contexts, < 20 positives or < 200 rows means no verdict).
  3  LABOR.  ENTRY with a feature layer that drops every labor and cost
     feature (LABOUR_COST_FEATURES below); counts, recency, density, timing,
     weather and system type are kept.  The outcome is unchanged (it is
     defined on next-quarter labor).
  4  AT-RISK.  ENTRY with the target evaluation rows of buildings that go
     dormant kept at risk through the campus's last observed quarter: the
     panel is rebuilt with each cell's grid extended from building_last_q to
     the campus's last quarter (zero activity, features updated causally by
     the same panel code), and the original rows are kept byte for byte.
     Training and peer evidence are unchanged.

Outputs -> data/processed/pred_entry_legacy_check/, pred_entry_strict/,
           pred_entry_nolabour/, pred_entry_atrisk/, pred_origin_strict/
           results/metrics/campus_entry_forward.json
           results/tables/campus_entry_forward_{entry,origin,entry_nolabour,
                                                 entry_atrisk}.csv
"""
from __future__ import annotations
import os

# CPU only; three single-thread jobs on the three pinned cores (taskset -c 2-4)
THREADS = "1"
N_JOBS = 3
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["FMSCREEN_DEVICE"] = "cpu"
os.environ["FMSCREEN_THREADS"] = THREADS
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = THREADS

import sys, json, time, hashlib, itertools, importlib.util
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmscreen import config as C
from fmscreen import engine as E
from fmscreen import metrics as MET
from fmscreen import features as FE

_spec = importlib.util.spec_from_file_location(
    "cert_corrected", ROOT / "scripts" / "45_certification_corrected.py")
cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cc)

MODEL, TARGET, PCTL = "gbdt", "severity_labour", 75
LAYER = "M1"
LAYER_NOLAB = "M1_nolabour"
LABOUR_COST_FEATURES = ["upm_labour_y1", "ppm_labour_y1", "upm_cost_y1",
                        "upm_labour_cum", "ppm_labour_cum", "react_burden_trend",
                        "prem_labour_sys", "prem_cost_sys"]
HIST_END = 2016
EVAL_YEARS = (2017, 2018, 2019)
MIN_POS, MIN_ROWS = 10, 100
R_CUT, S_CUT = cc.R_CUT, cc.S_CUT
ENTRY_FIRST_YEAR = 2012
ENTRY_MIN_ROWS = 100
PRIMARY_RULE = "n100"
ENTRY_WINDOWS = (12, 8)
PRIMARY_WINDOW = 12
ORIGINS = (2015 * 4, 2016 * 4, 2017 * 4, 2018 * 4)     # Q1 of each year
ORIGIN_WINDOW = 8
N_BOOT, SEED = 1000, 42
KEYS = ["university", "building", "system", "period_q"]

PANEL_FILE = C.DATA_PROCESSED / "panel_quarter.parquet"
D_LEGACY = C.DATA_PROCESSED / "pred_entry_legacy_check"
D_ENTRY = C.DATA_PROCESSED / "pred_entry_strict"
D_NOLAB = C.DATA_PROCESSED / "pred_entry_nolabour"
D_ATRISK = C.DATA_PROCESSED / "pred_entry_atrisk"
D_ORIGIN = C.DATA_PROCESSED / "pred_origin_strict"
ATRISK_PANEL = D_ATRISK / "panel_atrisk.parquet"
OUT_JSON = C.METRICS / "campus_entry_forward.json"
OUT_TAB = {k: C.TABLES / f"campus_entry_forward_{k}.csv"
           for k in ("entry", "origin", "entry_nolabour", "entry_atrisk")}
OWN_DIRS = (D_LEGACY, D_ENTRY, D_NOLAB, D_ATRISK, D_ORIGIN)


def qlab(q) -> str | None:
    return None if q is None else f"{int(q) // 4}Q{int(q) % 4 + 1}"


def _register_layers() -> None:
    num, cat = FE.LAYERS["M1"]
    FE.LAYERS[LAYER_NOLAB] = ([c for c in num if c not in LABOUR_COST_FEATURES], cat)


_register_layers()


def _panel(which: str = "main") -> pd.DataFrame:
    """Per-process cache, kept on an importable module so that pickled worker
    functions share it across tasks."""
    cache = C.__dict__.setdefault("_PANEL_CACHE_76", {})
    if which not in cache:
        f = PANEL_FILE if which == "main" else ATRISK_PANEL
        p = pd.read_parquet(f)
        assert (p["period_q"] // 4 == p["year"]).all(), "calendar year does not match period_q"
        cache[which] = p
    return cache[which]


# --------------------------------------------------------------------------
# one fit
# --------------------------------------------------------------------------
def fit_name(layer: str, mode: str, t: int | None, train: tuple, test_panel: str) -> str:
    tag = f"t{qlab(t)}" if mode == "strict" else f"hist{HIST_END}"
    tp = "" if test_panel == "main" else f"__{test_panel}"
    return f"{layer}__{tag}__train-{'-'.join(sorted(train, key=int))}{tp}.parquet"


def run_fit(spec: dict) -> dict:
    """Train on the strict (or legacy) rows of spec['train'] and score every row
    of spec['score'] campuses (scope 'all') or their history rows (scope
    'history', legacy only)."""
    _register_layers()
    t0 = time.time()
    mode, t, layer = spec["mode"], spec["t"], spec["layer"]
    train_set, score_set = tuple(spec["train"]), tuple(spec["score"])
    assert not (set(train_set) & set(score_set)), "a scored campus is in the training set"
    panel = _panel("main")
    u = panel[C.COL_UNIV].astype(str).to_numpy()
    q = panel["period_q"].to_numpy()
    in_train = np.isin(u, list(train_set))
    if mode == "strict":
        train = panel[in_train & (q <= t - 2)]
    else:
        train = panel[in_train & (q // 4 <= HIST_END)]
    tpan = _panel(spec.get("test_panel", "main"))
    tu = tpan[C.COL_UNIV].astype(str).to_numpy()
    tmask = np.isin(tu, list(score_set))
    if spec.get("scope", "all") == "history":
        tmask &= (tpan["period_q"].to_numpy() // 4 <= HIST_END)
    test = tpan[tmask]

    rec = {"name": spec["name"], "mode": mode, "t": qlab(t), "layer": layer,
           "train_campuses": sorted(set(train[C.COL_UNIV].astype(str)), key=int),
           "n_train": int(len(train)), "n_test": int(len(test))}
    if len(train):
        # the guarantees the design rests on
        if mode == "strict":
            assert int(train["period_q"].max()) <= t - 2, "training row violates the strict rule"
            assert int(train["period_q"].max()) + 1 < t, "a training label is not observed before t"
        else:
            assert int((train["period_q"] // 4).max()) <= HIST_END, "training row after HIST_END"
        assert not (set(train[C.COL_UNIV].astype(str)) & set(score_set)), "held-out campus in training"
        rec["train_max_q"] = qlab(int(train["period_q"].max()))
    if len(train) == 0 or len(test) == 0:
        rec["skipped"] = "no training rows" if len(train) == 0 else "no rows to score"
        return rec
    r = E.evaluate_split(train, test, layer, MODEL, TARGET, pctl=PCTL,
                         compute_ci=False, return_scores=True)
    if r is None:
        rec["skipped"] = "degenerate split (no positives to learn or to score)"
        return rec
    assert np.array_equal(np.asarray(r["_test_univ"]).astype(str),
                          test[C.COL_UNIV].astype(str).to_numpy()), "test row order not preserved"
    df = pd.DataFrame({
        "university": np.asarray(r["_test_univ"]).astype(str),
        "building": np.asarray(r["_test_building"]).astype(str),
        "system": np.asarray(r["_test_system"]).astype(str),
        "period_q": test["period_q"].to_numpy(),
        "y": np.asarray(r["_y"]).astype(np.int8),
        "score": np.asarray(r["_scores"], dtype=np.float32),
        "upm_cnt_w4": test["upm_cnt_w4"].to_numpy(float),
    })
    df.to_parquet(Path(spec["dir"]) / spec["name"], index=False)
    rec.update({"n_train_pos": int(round(r["n_train"] * r["train_base_rate"])),
                "n_test_pos": int(df["y"].sum()), "secs": round(time.time() - t0, 1)})
    return rec


def run_fits(specs: list[dict], label: str) -> tuple[list[dict], float]:
    uniq = {}
    for s in specs:
        uniq.setdefault(s["name"], s)
    specs = list(uniq.values())
    for s in specs:
        Path(s["dir"]).mkdir(parents=True, exist_ok=True)
        assert Path(s["dir"]) in OWN_DIRS, "writing outside this script's own folders"
    print(f"[76] {label}: {len(specs)} fits on CPU (n_jobs={N_JOBS}, threads={THREADS})", flush=True)
    t0 = time.time()
    if os.environ.get("REUSE_FITS") == "1":      # debugging only; the reported run refits
        todo = [s for s in specs if not (Path(s["dir"]) / s["name"]).exists()]
        print(f"[76] REUSE_FITS: {len(specs) - len(todo)} fits reused", flush=True)
        specs = todo
    recs = Parallel(n_jobs=N_JOBS, verbose=0)(delayed(run_fit)(s) for s in specs)
    secs = round(time.time() - t0, 1)
    sk = [(r["name"], r["skipped"]) for r in recs if "skipped" in r]
    print(f"[76] {label}: fits done in {secs} s; skipped {sk}", flush=True)
    return recs, secs


def load_fit(d: Path, name: str) -> pd.DataFrame | None:
    f = d / name
    return pd.read_parquet(f) if f.exists() else None


# --------------------------------------------------------------------------
# certificates and outcomes
# --------------------------------------------------------------------------
TRACE_COLS = ["campus", "system", "n_events", "n_zero"]


def trace_table(p: pd.DataFrame) -> pd.DataFrame:
    """Script 60's prior-record-trace table on a panel subset."""
    if len(p) == 0:
        return pd.DataFrame({c: pd.Series(dtype=t) for c, t in
                             zip(TRACE_COLS, (str, str, int, int))})
    p = p.copy()
    thr90 = p[p["upm_labour"] > 0].groupby(C.COL_SYSTEM, observed=True)["upm_labour"].quantile(0.90)
    p["p90"] = (p["upm_labour"] > p[C.COL_SYSTEM].map(thr90).astype(float).fillna(np.inf)).astype(int)
    p = p.sort_values(cc.CELL + ["period_q"]).reset_index(drop=True)
    g = p.groupby(cc.CELL, observed=True)["upm_count"]
    p["prior_total"] = g.shift(1).rolling(2, min_periods=2).sum() + \
                       g.shift(3).rolling(2, min_periods=2).sum()
    p["has_history"] = (p["period_q"] - 4 >= p["cell_first_q"]).astype(int)
    ev = p[(p["p90"] == 1) & (p["has_history"] == 1)].copy()
    ev["zero_prior"] = (ev["prior_total"] == 0).astype(int)
    t = (ev.groupby([C.COL_UNIV, C.COL_SYSTEM], observed=True)
           .agg(n_events=("zero_prior", "size"), n_zero=("zero_prior", "sum")).reset_index())
    t.columns = TRACE_COLS
    t["campus"] = t["campus"].astype(str)
    return t


def _same_trace(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    k = ["campus", "system"]
    a = a.assign(system=a.system.astype(str)).sort_values(k).reset_index(drop=True)
    b = b.assign(system=b.system.astype(str)).sort_values(k).reset_index(drop=True)
    return a[k + ["n_events", "n_zero"]].equals(b[k + ["n_events", "n_zero"]])


def peer_certificate(dev_frames: list[pd.DataFrame], trace_rows: pd.DataFrame) -> dict:
    frames = [f for f in dev_frames if f is not None and len(f)]
    if not frames:
        return {}
    dev = cc._add_ranks(pd.concat(frames, ignore_index=True))
    return cc.gates_for(dev, trace_table(trace_rows), "R_quarter", True)


def local_certificate(own: pd.DataFrame, trace_rows: pd.DataFrame) -> dict:
    """Script 60's local construction: the campus's own scored rows with calendar
    years as contexts."""
    if own is None or len(own) == 0:
        return {}
    d = cc._add_ranks(own)
    d["university"] = (d["period_q"] // 4).astype(str)
    return cc.gates_for(d, trace_table(trace_rows), "R_quarter", True)


def _lift(y, s) -> float:
    return float(MET.lift_at_topk(np.asarray(y), np.asarray(s, dtype=float), C.TOPK_BUDGET))


def _ci(y, s, clusters, boot: bool):
    if not boot:
        return None, None
    b = MET.bootstrap_ci(np.asarray(y), np.asarray(s, dtype=float), np.asarray(clusters),
                         metric="lift_top10", k=C.TOPK_BUDGET, n_boot=N_BOOT, seed=SEED)
    return (None if np.isnan(b["ci_lo"]) else round(b["ci_lo"], 3),
            None if np.isnan(b["ci_hi"]) else round(b["ci_hi"], 3))


def _r(x, n=3):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), n)


def stratum_rows(ev: pd.DataFrame, cert: dict, local: dict, boot: bool = True,
                 systems=None) -> list[dict]:
    """One row per system present in the evaluation rows of one campus (or per
    system in `systems`)."""
    rows = []
    for k in (sorted(ev.system.unique()) if systems is None else sorted(systems)):
        e = ev[ev.system == k]
        evaluable = bool(e.y.sum() >= MIN_POS and len(e) >= MIN_ROWS)
        lm = _lift(e.y, e.score) if evaluable else None
        lr = _lift(e.y, e.upm_cnt_w4) if evaluable else None
        mlo, mhi = _ci(e.y, e.score, e.building, boot and evaluable)
        rlo, rhi = _ci(e.y, e.upm_cnt_w4, e.building, boot and evaluable)
        g, gl = cert.get(k), local.get(k)
        row = {"system": k, "n_eval_rows": int(len(e)), "n_eval_pos": int(e.y.sum()),
               "n_eval_buildings": int(e.building.nunique()), "evaluable": evaluable,
               "lift_model": _r(lm), "lift_model_ci_lo": mlo, "lift_model_ci_hi": mhi,
               "holds_model": None if lm is None else bool(lm >= 2.0),
               "lift_rule": _r(lr), "lift_rule_ci_lo": rlo, "lift_rule_ci_hi": rhi,
               "holds_rule": None if lr is None else bool(lr >= 2.0),
               "verdict": g is not None, "S": None if g is None else g["S"],
               "supported": bool(g is not None and g["S"] >= S_CUT)}
        for x in cc.GATES:
            row[f"gate_{x}"] = None if g is None else g["scores"][x]
        row["peer_n_contexts"] = None if g is None else g["n_campuses"]
        row["peer_n_pos"] = None if g is None else g["n_pos"]
        row["peer_pooled_lift"] = None if g is None else g["pooled_lift"]
        row["local_verdict"] = gl is not None
        row["S_local"] = None if gl is None else gl["S"]
        row["local_supported"] = bool(gl is not None and gl["S"] >= S_CUT)
        row["cold_start"] = gl is None
        rows.append(row)
    return rows


# --------------------------------------------------------------------------
# summaries
# --------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959963984540054) -> list:
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(float(centre - half), 4), round(float(centre + half), 4)]


def share_block(h: pd.Series) -> dict:
    h = h.astype(bool)
    n, k = int(len(h)), int(h.sum())
    return {"n": n, "n_hold": k, "share_hold": round(k / n, 4) if n else None,
            "wilson_95": wilson(k, n)}


def dist(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "min": _r(x.min()), "q25": _r(x.quantile(.25)),
            "median": _r(x.median()), "q75": _r(x.quantile(.75)), "max": _r(x.max()),
            "mean": _r(x.mean())}


def status_of(t: pd.DataFrame) -> np.ndarray:
    return np.where(t["supported"], "supported", np.where(t["verdict"], "withheld", "no_score"))


def auc_sup(ev: pd.DataFrame) -> float | None:
    """P(lift of a supported pair > lift of a not-supported pair), ties count half."""
    a = ev[ev.supported].lift_model.to_numpy(float)
    b = ev[~ev.supported].lift_model.to_numpy(float)
    if len(a) == 0 or len(b) == 0:
        return None
    d = a[:, None] - b[None, :]
    return round(float(((d > 0).sum() + 0.5 * (d == 0).sum()) / d.size), 4)


def summarize(tab: pd.DataFrame) -> dict:
    ev = tab[tab.evaluable].copy()
    st = status_of(ev)
    out = {"n_pairs": int(len(tab)), "n_evaluable": int(len(ev)),
           "all_evaluable": {**share_block(ev.holds_model), "lift": dist(ev.lift_model),
                             "rule": share_block(ev.holds_rule), "rule_lift": dist(ev.lift_rule)},
           "by_status": {}, "auc_lift_supported_vs_not": auc_sup(ev)}
    for s in ("supported", "withheld", "no_score"):
        e = ev[st == s]
        out["by_status"][s] = {
            "model": share_block(e.holds_model), "lift_model": dist(e.lift_model),
            "rule": share_block(e.holds_rule), "lift_rule": dist(e.lift_rule),
            "model_minus_rule_lift": dist(e.lift_model - e.lift_rule),
            "share_model_above_rule": (round(float((e.lift_model > e.lift_rule).mean()), 4)
                                       if len(e) else None),
            "ci_lower_ge_2": share_block(e.lift_model_ci_lo.fillna(-1) >= 2.0)}
    out["by_status"]["not_supported"] = {
        "model": share_block(ev[st != "supported"].holds_model),
        "lift_model": dist(ev[st != "supported"].lift_model)}
    return out


def per_campus(tab: pd.DataFrame) -> dict:
    out = {}
    for c, t in tab.groupby("campus", sort=False):
        e = t[t.evaluable]
        out[str(c)] = {"n_strata": int(len(t)), "n_verdict": int(t.verdict.sum()),
                       "n_supported": int(t.supported.sum()), "n_evaluable": int(len(e)),
                       "n_evaluable_hold": int(e.holds_model.astype(bool).sum()),
                       "n_evaluable_supported": int(e.supported.sum()),
                       "n_evaluable_supported_hold": int((e.supported & e.holds_model.astype(bool)).sum()),
                       "median_lift": _r(e.lift_model.median()) if len(e) else None,
                       "median_lift_rule": _r(e.lift_rule.median()) if len(e) else None}
    return out


def sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


RESULTS: dict = {}


def dump() -> None:
    json.dump(RESULTS, open(OUT_JSON, "w"), indent=2, default=str)


# --------------------------------------------------------------------------
# design 0: reproduction guard
# --------------------------------------------------------------------------
def design_legacy(panel: pd.DataFrame, campuses: list[str]) -> dict:
    t0 = time.time()
    u = panel["university"].to_numpy()
    yr = (panel["period_q"] // 4).to_numpy()
    assert _same_trace(trace_table(panel), cc.trace_for(None)), "trace_table != trace_for(None)"
    specs = []
    for c in campuses:
        specs.append({"dir": str(D_LEGACY), "mode": "legacy", "t": None, "layer": LAYER,
                      "train": tuple(x for x in campuses if x != c), "score": (c,),
                      "name": fit_name(LAYER, "legacy", None, tuple(x for x in campuses if x != c), "main")})
    for a, b in itertools.combinations(campuses, 2):
        tr = tuple(x for x in campuses if x not in (a, b))
        # scores every row of a and b (a superset of script 60's history-only scope),
        # so the comparison also shows that the test set's extent does not move a score
        specs.append({"dir": str(D_LEGACY), "mode": "legacy", "t": None, "layer": LAYER,
                      "train": tr, "score": (a, b), "name": fit_name(LAYER, "legacy", None, tr, "main")})
    recs, secs = run_fits(specs, "legacy reproduction")

    max_d, n_rows = 0.0, 0
    single = {}
    for c in campuses:
        tr = tuple(x for x in campuses if x != c)
        mine = load_fit(D_LEGACY, fit_name(LAYER, "legacy", None, tr, "main"))
        ref = pd.read_parquet(C.DATA_PROCESSED / "pred_single_pre2017" / f"{c}.parquet")
        assert len(mine) == len(ref) and (mine[KEYS].astype(str).values == ref[KEYS].astype(str).values).all(), c
        assert (mine.y.to_numpy() == ref.y.to_numpy()).all(), f"labels differ for single {c}"
        d = float(np.max(np.abs(mine.score.to_numpy(float) - ref.score.to_numpy(float))))
        max_d, n_rows = max(max_d, d), n_rows + len(ref)
        single[c] = mine
    pair, legacy_skipped = {}, []
    for a, b in itertools.combinations(campuses, 2):
        tr = tuple(x for x in campuses if x not in (a, b))
        mine = load_fit(D_LEGACY, fit_name(LAYER, "legacy", None, tr, "main"))
        mine = mine[(mine.period_q // 4) <= HIST_END].reset_index(drop=True)
        rf = C.DATA_PROCESSED / "pred_pair_pre2017" / f"{a}__{b}.parquet"
        if not rf.exists():
            # script 60 skipped this pair as degenerate: its history rows hold no positive,
            # so evaluate_split returned None and the peer evidence read an empty frame
            assert int(mine.y.sum()) == 0, f"script 60 skipped {a},{b} but history positives exist"
            legacy_skipped.append({"pair": f"{a}+{b}", "n_history_rows": int(len(mine))})
            pair[frozenset((a, b))] = mine.iloc[0:0]
            continue
        ref = pd.read_parquet(rf)
        assert len(mine) == len(ref) and (mine[KEYS].astype(str).values == ref[KEYS].astype(str).values).all(), (a, b)
        assert (mine.y.to_numpy() == ref.y.to_numpy()).all(), f"labels differ for pair {a},{b}"
        d = float(np.max(np.abs(mine.score.to_numpy(float) - ref.score.to_numpy(float))))
        max_d, n_rows = max(max_d, d), n_rows + len(ref)
        pair[frozenset((a, b))] = mine
    assert max_d <= 1e-12, f"scores differ from script 60 by {max_d}"
    print(f"[76] legacy fits reproduce script 60's stored scores: max |diff| = {max_d} over {n_rows} rows",
          flush=True)

    # verdicts, S, gate states and realized lifts against local_history_baseline.csv
    ref = pd.read_csv(C.TABLES / "local_history_baseline.csv", dtype={"campus": str, "system": str})
    got = []
    for c in campuses:
        dev = [pair[frozenset((c, d))].pipe(lambda f: f[f.university == d]) for d in campuses if d != c]
        cert = peer_certificate(dev, panel[(u != c) & (yr <= HIST_END)])
        own = single[c][(single[c].period_q // 4) <= HIST_END]
        loc = local_certificate(own, panel[(u == c) & (yr <= HIST_END)])
        ev = single[c][(single[c].period_q // 4).isin(EVAL_YEARS)]
        for r in stratum_rows(ev, cert, loc, boot=False, systems=single[c].system.unique()):
            got.append({"campus": c, **r})
    got = pd.DataFrame(got)
    got = got.rename(columns={c: f"g_{c}" for c in got.columns if c not in ("campus", "system")})
    m = ref.merge(got, on=["campus", "system"], how="outer", indicator=True, validate="one_to_one")
    assert (m["_merge"] == "both").all(), "campus-system rows differ from script 60"
    num = lambda x: pd.to_numeric(x, errors="coerce").astype(float).fillna(-9).to_numpy()
    checks = {
        "verdict_peer": (m.verdict_peer.astype(bool) == m.g_verdict.astype(bool)).all(),
        "cert_peer": (m.cert_peer.astype(bool) == m.g_supported.astype(bool)).all(),
        "S_peer": np.allclose(num(m.S_peer), num(m.g_S)),
        "verdict_local": (m.verdict_local.astype(bool) == m.g_local_verdict.astype(bool)).all(),
        "cert_local": (m.cert_local.astype(bool) == m.g_local_supported.astype(bool)).all(),
        "S_local": np.allclose(num(m.S_local), num(m.g_S_local)),
        "evaluable": (m.evaluable.astype(bool) == m.g_evaluable.astype(bool)).all(),
        "lift_eval_model": np.allclose(num(m.lift_eval_model), num(m.g_lift_model)),
        "lift_eval_rule": np.allclose(num(m.lift_eval_rule), num(m.g_lift_rule)),
    }
    for x in cc.GATES:
        checks[f"peer_{x}"] = np.allclose(num(m[f"peer_{x}"]), num(m[f"g_gate_{x}"]))
    checks = {k: (None if v is None else bool(v)) for k, v in checks.items()}
    bad = [k for k, v in checks.items() if v is False]
    assert not bad, f"reproduction failed on {bad}"
    print(f"[76] peer-arm verdicts, S, gate states, local verdicts and realized lifts reproduce "
          f"local_history_baseline.csv on {len(m)} campus-system rows", flush=True)
    return {"status": "passed", "n_fits": len(recs), "fit_seconds": secs,
            "max_abs_score_diff": max_d, "n_score_rows_compared": n_rows,
            "n_table_rows_compared": int(len(m)), "checks": checks,
            "script60_skipped_pairs_matched": legacy_skipped,
            "n_evaluable": int(m.g_evaluable.astype(bool).sum()),
            "peer_supported_evaluable_hold": share_block(
                m[m.g_evaluable.astype(bool) & m.g_supported.astype(bool)].g_holds_model),
            "note": ("pair fits scored every row of both held-out campuses and were compared on "
                     "script 60's history rows, so the extent of the scored set does not move a score"),
            "seconds": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------
# helpers shared by the strict designs
# --------------------------------------------------------------------------
def strict_sources(panel: pd.DataFrame, t: int, exclude: set) -> list[str]:
    s = panel[panel.period_q <= t - 2].university.unique()
    return sorted((x for x in s if x not in exclude), key=int)


def strict_specs(d: Path, layer: str, t: int, train: list[str], campuses: list[str],
                 test_panel: str = "main") -> dict:
    tr = tuple(sorted(train, key=int))
    return {"dir": str(d), "mode": "strict", "t": t, "layer": layer, "train": tr,
            "score": tuple(x for x in campuses if x not in tr), "test_panel": test_panel,
            "name": fit_name(layer, "strict", t, tr, test_panel)}


def assess_target(panel, campuses, d: Path, layer: str, t: int, c: str, sources: list[str],
                  window: list[int], boot=True, test_dir: Path | None = None,
                  test_panel: str = "main") -> tuple[list[dict], dict]:
    """Peer certificate (double nesting over `sources`), local certificate from
    c's strict rows, and outcomes on c's rows in each window (list of lengths)."""
    u, q = panel["university"].to_numpy(), panel["period_q"].to_numpy()
    info = {"campus": c, "t": qlab(t), "sources": sources, "missing_peer_fits": []}
    dev = []
    for dd in sources:
        f = load_fit(d, fit_name(layer, "strict", t, tuple(x for x in sources if x != dd), "main"))
        if f is None:
            info["missing_peer_fits"].append(dd)
            continue
        dev.append(f[(f.university == dd) & (f.period_q <= t - 2)])
    for f in dev:
        assert (f.university != c).all() and int(f.period_q.max()) <= t - 2
    cert = peer_certificate(dev, panel[np.isin(u, sources) & (q <= t - 2)])
    info["n_source_strict_rows"] = int(sum(len(f) for f in dev))
    tf = load_fit(test_dir or d, fit_name(layer, "strict", t, tuple(sources), test_panel))
    if tf is None:
        info["target_fit"] = "missing"
        return [], info
    tc = tf[tf.university == c]
    own = tc[tc.period_q <= t - 2]
    loc = local_certificate(own, panel[(u == c) & (q <= t - 2)])
    info["n_own_rows_before_t"] = int((tc.period_q < t).sum())
    info["n_own_strict_rows"] = int(len(own))
    last = int(tc.period_q.max())
    info["campus_last_q"] = qlab(last)
    rows = []
    for w in window:
        ev = tc[(tc.period_q >= t) & (tc.period_q < t + w)]
        for r in stratum_rows(ev, cert, loc, boot=boot):
            rows.append({"campus": c, "t": qlab(t), "window_q": w,
                         "window_end": qlab(min(t + w - 1, last)),
                         "n_window_quarters": int(min(t + w - 1, last) - t + 1), **r})
    return rows, info


# --------------------------------------------------------------------------
# design 1/3/4: ENTRY
# --------------------------------------------------------------------------
def entry_targets(panel: pd.DataFrame) -> dict:
    out = {}
    for c in sorted(panel.university.unique(), key=int):
        s = panel[panel.university == c].groupby("period_q").size()
        if int(s.index.min()) // 4 < ENTRY_FIRST_YEAR:
            continue
        out[c] = {"first": int(s.index.min()),
                  "n100": int(s[s >= ENTRY_MIN_ROWS].index.min()) if (s >= ENTRY_MIN_ROWS).any() else None,
                  "rows_first_quarter": int(s.iloc[0]), "last": int(s.index.max())}
    return out


def design_entry(panel, campuses, layer: str, d: Path, label: str,
                 test_panel: str = "main", test_dir: Path | None = None,
                 cert_dir: Path | None = None) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    tg = entry_targets(panel)
    specs, plan = [], []
    for rule in ("n100", "first"):
        for c, v in tg.items():
            t = v[rule]
            if t is None:
                continue
            src = strict_sources(panel, t, {c})
            plan.append((rule, c, t, src))
            if test_panel == "main":
                specs.append(strict_specs(d, layer, t, src, campuses))
                for dd in src:
                    specs.append(strict_specs(d, layer, t, [x for x in src if x != dd], campuses))
            else:   # at-risk: only the target ranking is refit, on the extended target rows
                s = strict_specs(test_dir, layer, t, src, campuses, test_panel)
                s["score"] = (c,)
                s["name"] = s["name"].replace(".parquet", f"__target-{c}.parquet")
                specs.append(s)
    recs, secs = run_fits(specs, label)
    rows, infos = [], []
    for rule, c, t, src in plan:
        if test_panel == "main":
            r, info = assess_target(panel, campuses, d, layer, t, c, src, list(ENTRY_WINDOWS))
        else:
            # rename the per-target file to the name assess_target expects
            src_name = fit_name(layer, "strict", t, tuple(src), test_panel).replace(
                ".parquet", f"__target-{c}.parquet")
            tmp = load_fit(test_dir, src_name)
            r, info = _assess_with_frame(panel, campuses, cert_dir, layer, t, c, src, tmp)
        infos.append({"rule": rule, **info, "t_first": qlab(tg[c]["first"]),
                      "t_n100": qlab(tg[c]["n100"]), "rows_first_quarter": tg[c]["rows_first_quarter"]})
        rows += [{"rule": rule, **x} for x in r]
    tab = pd.DataFrame(rows)
    res = {"targets": {c: {k: (qlab(v) if k in ("first", "n100", "last") else v) for k, v in x.items()}
                       for c, x in tg.items()},
           "per_target": infos, "n_fits": len(recs), "fit_seconds": secs,
           "fits": recs, "summary": {}, "per_campus": {}}
    for rule in ("n100", "first"):
        for w in ENTRY_WINDOWS:
            t = tab[(tab.rule == rule) & (tab.window_q == w)]
            key = f"{rule}_w{w}"
            res["summary"][key] = summarize(t)
            res["per_campus"][key] = per_campus(t)
            res["summary"][key]["n_local_verdicts"] = int(t.local_verdict.sum())
    res["seconds"] = round(time.time() - t0, 1)
    return tab, res


def _assess_with_frame(panel, campuses, cert_dir, layer, t, c, src, tf):
    """At-risk variant: peer certificate from the main entry fits, outcomes on the
    extended target rows scored by a refit of the same target model."""
    u, q = panel["university"].to_numpy(), panel["period_q"].to_numpy()
    dev = []
    for dd in src:
        f = load_fit(cert_dir, fit_name(layer, "strict", t, tuple(x for x in src if x != dd), "main"))
        if f is not None:
            dev.append(f[(f.university == dd) & (f.period_q <= t - 2)])
    cert = peer_certificate(dev, panel[np.isin(u, src) & (q <= t - 2)])
    info = {"campus": c, "t": qlab(t), "sources": src}
    if tf is None:
        info["target_fit"] = "missing"
        return [], info
    tc = tf[tf.university == c]
    own = tc[tc.period_q <= t - 2]
    loc = local_certificate(own, panel[(u == c) & (q <= t - 2)])
    last = int(tc.period_q.max())
    rows = []
    for w in ENTRY_WINDOWS:
        ev = tc[(tc.period_q >= t) & (tc.period_q < t + w)]
        info[f"n_eval_rows_w{w}"] = int(len(ev))
        for r in stratum_rows(ev, cert, loc, boot=True):
            rows.append({"campus": c, "t": qlab(t), "window_q": w,
                         "window_end": qlab(min(t + w - 1, last)),
                         "n_window_quarters": int(min(t + w - 1, last) - t + 1), **r})
    return rows, info


# --------------------------------------------------------------------------
# design 2: ORIGIN
# --------------------------------------------------------------------------
def design_origin(panel, campuses) -> tuple[pd.DataFrame, dict]:
    t0 = time.time()
    specs, plan = [], []
    for t in ORIGINS:
        S = strict_sources(panel, t, set())
        T = sorted(panel[(panel.period_q >= t) & (panel.period_q < t + ORIGIN_WINDOW)]
                   .university.unique(), key=int)
        for c in T:
            P = [x for x in S if x != c]
            plan.append((t, c, P))
            specs.append(strict_specs(D_ORIGIN, LAYER, t, P, campuses))
            for dd in P:
                specs.append(strict_specs(D_ORIGIN, LAYER, t, [x for x in P if x != dd], campuses))
    recs, secs = run_fits(specs, "origin")
    rows, infos = [], []
    for t, c, P in plan:
        r, info = assess_target(panel, campuses, D_ORIGIN, LAYER, t, c, P, [ORIGIN_WINDOW])
        infos.append(info)
        rows += [{"origin": qlab(t), **x} for x in r]
    tab = pd.DataFrame(rows)
    res = {"per_target": infos, "n_fits": len(recs), "fit_seconds": secs, "fits": recs,
           "summary": {}, "per_campus": {}}
    for t in ORIGINS:
        x = tab[tab.origin == qlab(t)]
        res["summary"][qlab(t)] = summarize(x)
        res["summary"][qlab(t)]["cold_start"] = summarize(x[x.cold_start])
        res["summary"][qlab(t)]["with_local_verdict"] = summarize(x[~x.cold_start])
        res["per_campus"][qlab(t)] = per_campus(x)
    res["summary"]["pooled_over_origins"] = summarize(tab)
    res["summary"]["pooled_cold_start"] = summarize(tab[tab.cold_start])
    res["summary"]["pooled_with_local_verdict"] = summarize(tab[~tab.cold_start])
    ev = tab[tab.evaluable & ~tab.cold_start]
    res["summary"]["pooled_with_local_verdict"]["local_supported"] = share_block(
        ev[ev.local_supported].holds_model)
    res["summary"]["pooled_with_local_verdict"]["local_withheld"] = share_block(
        ev[~ev.local_supported].holds_model)
    res["seconds"] = round(time.time() - t0, 1)
    return tab, res


# --------------------------------------------------------------------------
# design 4 prep: the at-risk panel
# --------------------------------------------------------------------------
def build_atrisk_panel(panel_main: pd.DataFrame) -> dict:
    from fmscreen import panel as P
    orig = P.build_grid

    def grid_to_campus_end(agg: pd.DataFrame) -> pd.DataFrame:
        g = orig(agg)
        last = agg.groupby(C.COL_UNIV, observed=True)["period_q"].max().astype(int)
        cells = (g.groupby([C.COL_UNIV, C.COL_BUILDING, C.COL_SYSTEM], observed=True)
                  .agg(cell_first_q=("cell_first_q", "first"),
                       building_last_q=("building_last_q", "first")).reset_index())
        cells["campus_last_q"] = cells[C.COL_UNIV].map(last).astype(int)
        lo, hi = cells.cell_first_q.to_numpy(), cells.campus_last_q.to_numpy()
        L = (hi - lo + 1).clip(min=0)
        rep = np.repeat(np.arange(len(cells)), L)
        per = np.concatenate([np.arange(a, b + 1) for a, b in zip(lo, hi)])
        return pd.DataFrame({
            C.COL_UNIV: cells[C.COL_UNIV].to_numpy()[rep],
            C.COL_BUILDING: cells[C.COL_BUILDING].to_numpy()[rep],
            C.COL_SYSTEM: cells[C.COL_SYSTEM].to_numpy()[rep],
            "period_q": per,
            "cell_first_q": cells["cell_first_q"].to_numpy()[rep],
            "building_last_q": cells["building_last_q"].to_numpy()[rep]})

    P.build_grid = grid_to_campus_end
    try:
        ext = P.build()
    finally:
        P.build_grid = orig
    ext = ext[ext["occurrence_next"].notna()].copy()
    ext["occurrence_next"] = ext["occurrence_next"].astype("int8")
    ext = ext[panel_main.columns]
    k = [C.COL_UNIV, C.COL_BUILDING, C.COL_SYSTEM, "period_q"]
    m = ext.merge(panel_main[k].assign(_orig=1), on=k, how="left")
    is_orig = m["_orig"].notna().to_numpy()
    # the original rows of the rebuild must equal the stored panel
    a = ext[is_orig].sort_values(k).reset_index(drop=True)
    b = panel_main.sort_values(k).reset_index(drop=True)
    assert len(a) == len(b), "rebuild lost or gained original rows"
    diffs = {}
    for col in panel_main.columns:
        x, y = a[col], b[col]
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            ne = ~np.isclose(x.to_numpy(float), y.to_numpy(float), equal_nan=True, rtol=0, atol=1e-9)
        else:
            ne = (x.astype(str).to_numpy() != y.astype(str).to_numpy())
        if ne.any():
            diffs[col] = int(ne.sum())
    new = ext[~is_orig]
    # new rows: dormant tails only (after the building's last active quarter, or its last anchor)
    assert (new["period_q"] >= new["building_last_q"]).all()
    tail = new["period_q"] > new["building_last_q"]
    assert (new.loc[tail, "active"] == 0).all(), "a dormant-tail row carries activity"
    out = pd.concat([panel_main, new], ignore_index=True)
    out = out.sort_values(k, kind="stable").reset_index(drop=True)
    out.to_parquet(ATRISK_PANEL, index=False)
    return {"n_rows_main": int(len(panel_main)), "n_rows_added": int(len(new)),
            "n_added_by_campus": {str(c): int(v) for c, v in
                                  new[C.COL_UNIV].astype(str).value_counts().items()},
            "n_added_positive_labels": int((new["upm_labour_next"] > 0).sum()),
            "original_rows_columns_differing_in_rebuild": diffs,
            "note": ("the stored panel rows are kept as stored; only the dormant-tail rows come "
                     "from the rebuild")}


# --------------------------------------------------------------------------
def main() -> None:
    t_start = time.time()
    for d in OWN_DIRS:
        d.mkdir(parents=True, exist_ok=True)
    panel = _panel("main").copy()
    panel["university"] = panel[C.COL_UNIV].astype(str)
    campuses = sorted(panel.university.unique())          # string order, as script 60
    RESULTS.update({
        "design": __doc__.split("DESIGNS")[0].strip(),
        "panel_file": str(PANEL_FILE.relative_to(ROOT)), "panel_sha256": sha256(PANEL_FILE),
        "config": {"layer": LAYER, "model": MODEL, "target": TARGET, "pctl": PCTL, "device": "cpu",
                   "n_jobs": N_JOBS, "threads_per_job": int(THREADS),
                   "S_CUT": S_CUT, "min_pos": MIN_POS, "min_rows": MIN_ROWS,
                   "n_boot": N_BOOT, "seed": SEED, "primary_entry_rule": PRIMARY_RULE,
                   "primary_entry_window_q": PRIMARY_WINDOW, "entry_windows_q": list(ENTRY_WINDOWS),
                   "origins": [qlab(t) for t in ORIGINS], "origin_window_q": ORIGIN_WINDOW,
                   "labour_cost_features_dropped": LABOUR_COST_FEATURES,
                   "nolabour_features_kept": FE.LAYERS[LAYER_NOLAB][0] + FE.LAYERS[LAYER_NOLAB][1]},
        "status": {}})
    dump()

    stages = os.environ.get("STAGES", "legacy,entry,origin,labour,atrisk").split(",")
    if "legacy" in stages:
        RESULTS["reproduction"] = design_legacy(panel, campuses)
        RESULTS["status"]["legacy"] = "passed"
        dump()

    if "entry" in stages:
        tab, res = design_entry(panel, campuses, LAYER, D_ENTRY, "entry")
        tab.to_csv(OUT_TAB["entry"], index=False)
        RESULTS["entry"] = res
        RESULTS["status"]["entry"] = "done"
        dump()
        _print(res["summary"], "ENTRY")

    if "origin" in stages:
        tab, res = design_origin(panel, campuses)
        tab.to_csv(OUT_TAB["origin"], index=False)
        RESULTS["origin"] = res
        RESULTS["status"]["origin"] = "done"
        dump()
        _print(res["summary"], "ORIGIN")

    if "labour" in stages:
        tab, res = design_entry(panel, campuses, LAYER_NOLAB, D_NOLAB, "entry without labor/cost features")
        tab.to_csv(OUT_TAB["entry_nolabour"], index=False)
        RESULTS["entry_nolabour"] = res
        RESULTS["status"]["labour"] = "done"
        dump()
        _print(res["summary"], "ENTRY, no labor/cost features")

    if "atrisk" in stages:
        t0 = time.time()
        info = build_atrisk_panel(_panel("main"))
        print(f"[76] at-risk panel: {info}", flush=True)
        C.__dict__.get("_PANEL_CACHE_76", {}).pop("atrisk", None)
        tab, res = design_entry(panel, campuses, LAYER, D_ENTRY, "entry, at-risk target rows",
                                test_panel="atrisk", test_dir=D_ATRISK, cert_dir=D_ENTRY)
        tab.to_csv(OUT_TAB["entry_atrisk"], index=False)
        res["panel"] = info
        res["panel_sha256"] = sha256(ATRISK_PANEL)
        res["seconds_with_panel"] = round(time.time() - t0, 1)
        RESULTS["entry_atrisk"] = res
        RESULTS["status"]["atrisk"] = "done"
        dump()
        _print(res["summary"], "ENTRY, at-risk")

    RESULTS["runtime_seconds"] = round(time.time() - t_start, 1)
    dump()
    print(f"[76] done in {RESULTS['runtime_seconds']} s", flush=True)


def _print(summ: dict, label: str) -> None:
    print(f"\n=== {label} ===", flush=True)
    for k, s in summ.items():
        if not isinstance(s, dict) or "by_status" not in s:
            continue
        b = s["by_status"]
        print(f"  {k:24s} eval={s['n_evaluable']:3d} hold={s['all_evaluable']['share_hold']} | "
              f"sup {b['supported']['model']['n']}/{b['supported']['model']['n_hold']} "
              f"| withheld {b['withheld']['model']['n']}/{b['withheld']['model']['n_hold']} "
              f"| no score {b['no_score']['model']['n']}/{b['no_score']['model']['n_hold']} "
              f"| AUC {s['auc_lift_supported_vs_not']}", flush=True)


if __name__ == "__main__":
    main()
