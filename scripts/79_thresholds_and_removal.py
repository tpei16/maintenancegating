#!/usr/bin/env python
"""
79_thresholds_and_removal.py -- (A) how much of the held-out evidence depends on
which campuses define the high-burden label, and (B) the held-out maps and the
historical forward test rebuilt with campus 7 removed from the whole pipeline.

PART A (no fits; the stored main-analysis predictions of scripts 44/45).
A source campus d enters two kinds of fit.  The outer fit f^(-d), which scores
d as a target, labels d's units with the system-specific 75th percentile of
positive next-quarter reactive labour fitted on C\\{d}.  Each inner fit
f^(-{c,d}), which scores d as a source for target c, labels the same units with
the percentile fitted on C\\{c,d}.  For every target c, source d and building
system k the script reports the three thresholds below, the share of d's units
whose label differs, and Cohen's kappa, on exactly the same units:
  inner      fitted on C\\{c,d}   (the main analysis)
  outer      fitted on C\\{d}     (the fit that scores d as a target; it uses the
                                  outcomes of target c, so it is a diagnostic,
                                  not an admissible alternative)
  nest       fitted on C\\{c}     (one threshold per nest, fitted once on the
                                  source campuses of target c and applied
                                  identically to every source campus and to the
                                  target; this is the threshold of f^(-c), so the
                                  target's held-out labels do not change)
  fixed      a fixed operational threshold of 8 labour hours (one working day),
             the same for every system, campus and nest, sources and targets
             alike; nothing is fitted (exploratory; it changes the outcome)
Scores, ranks, units and the prior-record-trace table stay as stored; under the
outer and nest labels only the labels of the source campuses change, under the
fixed labels those of the targets too.  The gates are recomputed under each set,
and the verdicts, the gate statistics and the held-out check are compared with
the stored ones.  On the pooled map the nest-type reference is the percentile
fitted on all nine campuses.

PART B (refits on the CPU).  Campus 7 is removed from every training set,
every source pool and every threshold fit:
  held-out maps   outer fits f^(-{c,7}) scoring c (8) and inner fits
                  f^(-{c,d,7}) scoring c and d (28), full period;
  forward test    the same 8 + 28 fits trained on rows anchored in 2016 or
                  earlier (script 60's calendar), the outer fit scoring every
                  row of c, the inner fit the history rows of c and d.
The comparator is the CPU replicate with campus 7 present, restricted to the
eight targets: V0 of script 72 (data/processed/pred_outcome_sensitivity/V0) for
the held-out maps and the CPU fits of script 60 (pred_*_pre2017) for the
forward test.  CPU fits are deterministic here, and f^(-{c,7}) of this script
has the training set of the comparator's pair fit {c,7}; the runner asserts the
two give identical scores and labels, so the comparison differs only in campus
7's presence.  The prior-record-trace table of target c is built from the
campuses other than c and 7 (and, in the forward test, from their rows
anchored in 2016 or earlier).

Outputs -> data/processed/pred_no7_heldout/{single,pair}/*.parquet, fits.json
           data/processed/pred_no7_forward/{single,pair}/*.parquet, fits.json
           results/metrics/thresholds_and_removal.json
           results/tables/thresholds_and_removal_A_labels.csv
           results/tables/thresholds_and_removal_A_verdicts.csv
           results/tables/thresholds_and_removal_B_heldout.csv
           results/tables/thresholds_and_removal_B_forward.csv

Usage: CUDA_VISIBLE_DEVICES="" taskset -c 5-6 python scripts/79_thresholds_and_removal.py
       [--part A|B|all] [--reuse]   (--reuse reads existing no-7 prediction files)
"""
from __future__ import annotations
import os

N_THREADS = os.environ.get("FMSCREEN_THREADS", "2")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["FMSCREEN_DEVICE"] = "cpu"
os.environ["FMSCREEN_THREADS"] = N_THREADS
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = N_THREADS

import sys, json, time, argparse, hashlib, itertools, importlib.util
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmscreen import config as C
from fmscreen import features as FE
from fmscreen import engine as E
from fmscreen import metrics as MET
from fmscreen import models as M


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cc = _load("cert_corrected", "45_certification_corrected.py")
sr = _load("fold_verdicts", "56_fold_verdicts_and_simple_rule.py")

LAYER, MODEL, TARGET, PCTL = "M1", "gbdt", "severity_labour", 75
RCOL = "R_quarter"
GATES = cc.GATES
S_CUT = cc.S_CUT
LEVEL = sr.LEVEL
MIN_POS, MIN_ROWS = sr.CTX_MIN_POS, sr.CTX_MIN_ROWS
PROVISIONAL = list(sr.PROVISIONAL)
REMOVED = "7"
FIXED_HOURS = 8.0      # one working day; set before any result of this script was seen
HIST_END = 2016
EVAL_YEARS = (2017, 2018, 2019)
KEYS = ["university", "building", "system", "period_q"]
STAT_KEYS = ["n_campuses", "n_pos", "pooled_lift", "frac_2x", "top_band", "rho",
             "zero_prior_share"]

OUT_DIR = {"heldout": C.DATA_PROCESSED / "pred_no7_heldout",
           "forward": C.DATA_PROCESSED / "pred_no7_forward"}
V0_DIR = C.DATA_PROCESSED / "pred_outcome_sensitivity" / "V0"
PRE_SINGLE = C.DATA_PROCESSED / "pred_single_pre2017"
PRE_PAIR = C.DATA_PROCESSED / "pred_pair_pre2017"
OUT_JSON = C.METRICS / "thresholds_and_removal.json"
T_A_LAB = C.TABLES / "thresholds_and_removal_A_labels.csv"
T_A_VER = C.TABLES / "thresholds_and_removal_A_verdicts.csv"
T_B_HO = C.TABLES / "thresholds_and_removal_B_heldout.csv"
T_B_FW = C.TABLES / "thresholds_and_removal_B_forward.csv"


def rel(p: Path) -> str:
    return str(Path(p).resolve().relative_to(ROOT))


def sha256(f: Path) -> str:
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def stored_inputs() -> list[Path]:
    fs = [C.DATA_PROCESSED / "panel_quarter.parquet",
          C.METRICS / "cert_corrected.json", C.TABLES / "fold_gate_verdicts.csv",
          C.METRICS / "outcome_definition_sensitivity.json",
          C.TABLES / "local_history_baseline.csv", C.TABLES / "direct_local_validation.csv"]
    for d in (C.DATA_PROCESSED / "pred_single", C.DATA_PROCESSED / "pred_pair",
              V0_DIR / "single", V0_DIR / "pair", PRE_SINGLE, PRE_PAIR):
        fs += sorted(d.glob("*.parquet"))
    return fs


def checksums() -> dict:
    return {rel(f): sha256(f) for f in stored_inputs()}


_PANEL: pd.DataFrame | None = None


def panel() -> pd.DataFrame:
    global _PANEL
    if _PANEL is None:
        p = pd.read_parquet(C.DATA_PROCESSED / "panel_quarter.parquet")
        assert (p["period_q"] // 4 == p["year"]).all()
        _PANEL = p
    return _PANEL


_U: np.ndarray | None = None
_SLICE: dict = {}


def univ() -> np.ndarray:
    global _U
    if _U is None:
        _U = panel()[C.COL_UNIV].astype(str).to_numpy()
    return _U


def year() -> np.ndarray:
    return (panel()["period_q"] // 4).to_numpy()


def campus_rows(x: str) -> pd.DataFrame:
    if x not in _SLICE:
        _SLICE[x] = panel()[univ() == x]
    return _SLICE[x]


def group_of(s: str, stable: list) -> str:
    return "stable" if s in stable else ("provisional" if s in PROVISIONAL else "other")


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


# --------------------------------------------------------------------------
# thresholds and labels (Part A)
# --------------------------------------------------------------------------
_THR: dict = {}


def thresholds(exclude: tuple) -> tuple[pd.Series, float]:
    """System 75th percentile of positive next-quarter reactive labour fitted on
    every campus outside `exclude` (all rows), as fmscreen.features does for a
    fit trained on those campuses."""
    key = tuple(sorted(exclude))
    if key not in _THR:
        tr = panel()[~np.isin(univ(), list(key))]
        _THR[key] = FE.severity_thresholds(tr, target="labour", pctl=PCTL)
    return _THR[key]


_LAB: dict = {}


def labels_for(x: str, exclude: tuple) -> np.ndarray:
    """Labels of campus x's units (panel order) under the threshold fitted on
    the campuses outside `exclude`."""
    key = (x, tuple(sorted(exclude)))
    if key not in _LAB:
        thr, g = thresholds(exclude)
        _LAB[key] = FE.apply_severity(campus_rows(x), thr, g, target="labour")
    return _LAB[key]


def thr_value(exclude: tuple, system: str) -> tuple[float, bool]:
    thr, g = thresholds(exclude)
    if system in thr.index:
        return float(thr[system]), False
    return float(g), True


def rows_of(frame: pd.DataFrame, x: str) -> np.ndarray:
    return (frame.university == x).to_numpy()


def assert_panel_order(frame: pd.DataFrame, x: str) -> None:
    """The rows of campus x in a prediction frame are the panel rows of x, in
    panel order."""
    p = campus_rows(x)
    f = frame[frame.university == x]
    assert len(f) == len(p), (x, len(f), len(p))
    assert np.array_equal(f.system.to_numpy(), p[C.COL_SYSTEM].astype(str).to_numpy())
    assert np.array_equal(f.period_q.to_numpy(), p["period_q"].to_numpy())
    b = (p[C.COL_UNIV].astype(str) + "/" + p[C.COL_BUILDING].astype(str)).to_numpy()
    assert np.array_equal(f.building.astype(str).to_numpy(), b)


# --------------------------------------------------------------------------
# verdict maps
# --------------------------------------------------------------------------
def held_out_maps(single, pairs, campuses, targets, trace_fn) -> dict:
    return {j: cc.gates_for(cc.dev_corpus(j, campuses, single, pairs, "double"),
                            trace_fn(j), RCOL, True) for j in targets}


def flat(maps: dict) -> dict:
    return {(j, s): v for j, m in maps.items() for s, v in m.items()}


def sup(v) -> bool:
    return bool(v is not None and v["S"] >= S_CUT)


def compare_verdicts(ref: dict, new: dict, stable: list) -> dict:
    """Verdict agreement over the union of pairs; a pair without a verdict
    counts as not supported, as in the routing."""
    keys = sorted(set(ref) | set(new))
    out = {}
    for name, ks in (("all", keys),
                     ("stable", [k for k in keys if group_of(k[1], stable) == "stable"]),
                     ("provisional", [k for k in keys if group_of(k[1], stable) == "provisional"]),
                     ("other", [k for k in keys if group_of(k[1], stable) == "other"])):
        a = [sup(ref.get(k)) for k in ks]
        b = [sup(new.get(k)) for k in ks]
        out[name] = {**sr.agreement(a, b), "n_supported_reference": int(sum(a)),
                     "n_supported_variant": int(sum(b))} if ks else {"n": 0}
    changes = []
    for k in keys:
        a, b = ref.get(k), new.get(k)
        if sup(a) != sup(b):
            changes.append({"campus": k[0], "system": k[1], "group": group_of(k[1], stable),
                            "S_reference": None if a is None else a["S"],
                            "S_variant": None if b is None else b["S"],
                            "gates_changed": ([] if (a is None or b is None) else
                                              [f"{g}: {LEVEL[a['scores'][g]]} -> "
                                               f"{LEVEL[b['scores'][g]]}"
                                               for g in GATES if a["scores"][g] != b["scores"][g]])})
    gch = {}
    both = [k for k in keys if k in ref and k in new]
    for g in GATES:
        tr = {}
        for k in both:
            x, y = ref[k]["scores"][g], new[k]["scores"][g]
            if x != y:
                t = f"{LEVEL[x]} -> {LEVEL[y]}"
                tr[t] = tr.get(t, 0) + 1
        gch[g] = {"n_changed": int(sum(tr.values())), "transitions": tr}
    out.update({
        "n_pairs_union": len(keys), "n_pairs_both": len(both),
        "reference_only": [list(k) for k in keys if k not in new],
        "variant_only": [list(k) for k in keys if k not in ref],
        "n_S_changed": int(sum(abs(ref[k]["S"] - new[k]["S"]) > 1e-12 for k in both)),
        "gate_changes": gch, "verdict_changes": changes})
    return out


def supported_maps_by_system(maps: dict) -> dict:
    per = {}
    for (j, s), v in flat(maps).items():
        n, k = per.get(s, (0, 0))
        per[s] = (n + 1, k + int(sup(v)))
    return {s: f"{k}/{n}" for s, (n, k) in sorted(per.items())}


def heldout_table(single: pd.DataFrame, maps: dict) -> dict:
    """Top-decile lift of the outer fit on system k of target c (labels of the
    outer fit), for every pair with a verdict."""
    held = {}
    for (j, s), g in single.groupby(["university", "system"], observed=True):
        if j in maps and s in maps[j]:
            y, sc = g["y"].to_numpy(), g["score"].to_numpy()
            ev = bool(y.sum() >= MIN_POS and len(y) >= MIN_ROWS)
            held[(j, s)] = {"rows": int(len(y)), "pos": int(y.sum()), "evaluable": ev,
                            "lift": (round(float(MET.lift_at_topk(y, sc, C.TOPK_BUDGET)), 3)
                                     if ev else None)}
    for j in maps:
        for s in maps[j]:
            held.setdefault((j, s), {"rows": 0, "pos": 0, "evaluable": False, "lift": None})
    return held


def heldout_check(maps: dict, held: dict, keys: list | None = None) -> dict:
    fm = flat(maps)
    ks = [k for k in (keys if keys is not None else held) if held[k]["evaluable"] and k in fm]
    s = [held[k]["lift"] for k in ks if sup(fm[k])]
    n = [held[k]["lift"] for k in ks if not sup(fm[k])]
    short = sorted(k for k in ks if held[k]["lift"] < 2.0)
    ok = [k for k in ks if held[k]["lift"] >= 2.0]
    return {"n_evaluable": len(ks), "supported": sr.lift_summary(s),
            "not_supported": sr.lift_summary(n),
            "difference_share_points": (None if not s or not n else
                                        round(100 * (np.mean(np.array(s) >= 2) -
                                                     np.mean(np.array(n) >= 2)), 2)),
            "shortfalls": [{"campus": k[0], "system": k[1], "lift": held[k]["lift"],
                            "S": fm[k]["S"], "withheld": not sup(fm[k])} for k in short],
            "n_shortfalls": len(short),
            "n_shortfalls_withheld": int(sum(not sup(fm[k]) for k in short)),
            "n_two_fold_withheld": int(sum(not sup(fm[k]) for k in ok)),
            "spearman_S_vs_lift": (sr.spearman([fm[k]["S"] for k in ks],
                                               [held[k]["lift"] for k in ks])
                                   if len(ks) > 2 else None)}


def stable_systems_from_stored(stored_maps: dict) -> list:
    per = {}
    for (j, s), v in flat(stored_maps).items():
        per.setdefault(s, []).append(sup(v))
    st = sorted(s for s, v in per.items() if len(v) == 9 and all(v))
    assert st == ["B20", "C10", "C30", "D20", "D30", "D40", "D50", "E10", "E20"], st
    return st


# --------------------------------------------------------------------------
# PART A
# --------------------------------------------------------------------------
def kappa_or_none(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if len(a) == 0:
        return None
    return sr.cohen_kappa(a, b)


def part_a() -> dict:
    t0 = time.time()
    single, pairs = cc.load_single(), cc.load_pairs()
    campuses = sorted(single.university.unique())
    assert len(campuses) == 9

    # ---- the stored labels are the thresholds of this script ----
    for x in campuses:
        assert_panel_order(single, x)
        assert np.array_equal(single.loc[rows_of(single, x), "y"].to_numpy(),
                              labels_for(x, (x,))), f"outer labels of {x}"
    for fs, f in pairs.items():
        a, b = sorted(fs)
        for x, other in ((a, b), (b, a)):
            assert_panel_order(f, x)
            assert np.array_equal(f.loc[rows_of(f, x), "y"].to_numpy(),
                                  labels_for(x, (a, b))), f"inner labels of {x} in {a},{b}"

    # ---- stored verdicts reproduced ----
    trace = cc.trace_for
    maps_in = held_out_maps(single, pairs, campuses, campuses, trace)
    pooled_in = cc.gates_for(single, cc.trace_for(None), RCOL, True)
    routing = cc.route(single, maps_in, campuses, RCOL)
    repro = sr.check_reference(maps_in, pooled_in, routing)
    stable = stable_systems_from_stored(maps_in)

    # ---- label comparison on common records ----
    rows = []
    sysdesc = (panel()[[C.COL_SYSTEM, C.COL_SYSTEM_DESC]].astype(str)
               .drop_duplicates(C.COL_SYSTEM).set_index(C.COL_SYSTEM)[C.COL_SYSTEM_DESC]
               .str.strip().to_dict())
    for c in campuses:
        for d in campuses:
            if d == c:
                continue
            sysd = campus_rows(d)[C.COL_SYSTEM].astype(str).to_numpy()
            y_in = labels_for(d, (c, d))
            y_out = labels_for(d, (d,))
            y_nest = labels_for(d, (c,))
            for k in sorted(np.unique(sysd)):
                m = sysd == k
                ti, fi = thr_value((c, d), k)
                to, fo = thr_value((d,), k)
                tn, fn = thr_value((c,), k)
                a, b, n_ = y_in[m], y_out[m], y_nest[m]
                rows.append({
                    "target": c, "source": d, "system": k, "system_desc": sysdesc.get(k, k),
                    "group": group_of(k, stable), "n_units": int(m.sum()),
                    "thr_inner": round(ti, 4), "thr_outer": round(to, 4),
                    "thr_nest": round(tn, 4),
                    "thr_global_fallback": bool(fi or fo or fn),
                    "pos_inner": int(a.sum()), "pos_outer": int(b.sum()), "pos_nest": int(n_.sum()),
                    "n_diff_inner_outer": int((a != b).sum()),
                    "share_diff_inner_outer": round(float((a != b).mean()), 6),
                    "kappa_inner_outer": kappa_or_none(a, b),
                    "n_diff_inner_nest": int((a != n_).sum()),
                    "share_diff_inner_nest": round(float((a != n_).mean()), 6),
                    "kappa_inner_nest": kappa_or_none(a, n_)})
    lab = pd.DataFrame(rows)
    lab.to_csv(T_A_LAB, index=False)

    # share of differing labels and kappa over all units of a set of cells
    def exact_pooled(sub_keys: list, a: str, b: str) -> dict:
        A, B = [], []
        for c, d, k in sub_keys:
            sysd = campus_rows(d)[C.COL_SYSTEM].astype(str).to_numpy()
            m = sysd == k
            ex = {"inner": (c, d), "outer": (d,), "nest": (c,)}
            A.append(labels_for(d, ex[a])[m]); B.append(labels_for(d, ex[b])[m])
        A, B = np.concatenate(A), np.concatenate(B)
        union = int((A.astype(bool) | B.astype(bool)).sum())
        return {"n_units": int(len(A)), "n_diff": int((A != B).sum()),
                "n_high_under_either": union,
                "share_diff_among_high_under_either": round(float((A != B).sum() / union), 4)
                if union else None,
                "share_diff": round(float((A != B).mean()), 6),
                "kappa": kappa_or_none(A, B), f"pos_{a}": int(A.sum()), f"pos_{b}": int(B.sum()),
                "n_pos_only_" + a: int((A & ~B.astype(bool)).sum()),
                "n_pos_only_" + b: int((B & ~A.astype(bool)).sum())}

    allkeys = list(zip(lab.target, lab.source, lab.system))
    overall = {"inner_vs_outer": exact_pooled(allkeys, "inner", "outer"),
               "inner_vs_nest": exact_pooled(allkeys, "inner", "nest")}
    by_group = {}
    for g in ("stable", "provisional", "other"):
        ks = [k for k, gg in zip(allkeys, lab.group) if gg == g]
        by_group[g] = {"inner_vs_outer": exact_pooled(ks, "inner", "outer"),
                       "inner_vs_nest": exact_pooled(ks, "inner", "nest")}

    per_sys = {}
    for k, s in lab.groupby("system"):
        # threshold per fit, independent of which campus's units it labels
        inner_vals = sorted({round(thr_value(tuple(sorted(p)), k)[0], 4)
                             for p in itertools.combinations(campuses, 2)})
        outer_vals = sorted({round(thr_value((x,), k)[0], 4) for x in campuses})
        big = s.loc[(s.thr_inner - s.thr_outer).abs().idxmax()]
        ks = list(zip(s.target, s.source, s.system))
        per_sys[k] = {
            "system_desc": sysdesc.get(k, k), "group": group_of(k, stable),
            "thr_all_nine": round(thr_value((), k)[0], 4),
            "thr_outer_fits_range": [outer_vals[0], outer_vals[-1]],
            "thr_pair_fits_range": [inner_vals[0], inner_vals[-1]],
            "largest_inner_outer_gap": {"target": big.target, "source": big.source,
                                        "thr_inner": big.thr_inner, "thr_outer": big.thr_outer},
            "inner_vs_outer": exact_pooled(ks, "inner", "outer"),
            "inner_vs_nest": exact_pooled(ks, "inner", "nest"),
            "share_diff_inner_outer_median_over_nests": round(float(s.share_diff_inner_outer.median()), 5),
            "share_diff_inner_outer_max_over_nests": round(float(s.share_diff_inner_outer.max()), 5),
            "kappa_inner_outer_min_over_nests": (None if s.kappa_inner_outer.isna().all()
                                                 else round(float(s.kappa_inner_outer.min()), 4)),
            "n_nest_source_cells": int(len(s))}

    # ---- gates under the outer and the nest labels ----
    def fixed_labels(x: str) -> np.ndarray:
        v = campus_rows(x)["upm_labour_next"].to_numpy()
        return ((v > FIXED_HOURS) & (v > 0)).astype(np.int8)

    def relabel(kind: str) -> dict:
        out = {}
        for fs, f in pairs.items():
            a, b = sorted(fs)
            g = f.copy()
            for x, other in ((a, b), (b, a)):
                if kind == "fixed":
                    g.loc[rows_of(g, x), "y"] = fixed_labels(x)
                    continue
                ex = (x,) if kind == "outer" else (other,)
                g.loc[rows_of(g, x), "y"] = labels_for(x, ex).astype(np.int8)
            out[fs] = g
        return out

    maps_out = held_out_maps(single, relabel("outer"), campuses, campuses, trace)
    maps_nest = held_out_maps(single, relabel("nest"), campuses, campuses, trace)
    # pooled map: nest-type reference = the threshold fitted on all nine campuses
    single_all9 = single.copy()
    for x in campuses:
        single_all9.loc[rows_of(single_all9, x), "y"] = labels_for(x, ()).astype(np.int8)
    pooled_nest = cc.gates_for(single_all9, cc.trace_for(None), RCOL, True)
    # fixed operational threshold: the same labels for sources, targets and the pooled map
    single_fx = single.copy()
    for x in campuses:
        single_fx.loc[rows_of(single_fx, x), "y"] = fixed_labels(x)
    maps_fx = held_out_maps(single, relabel("fixed"), campuses, campuses, trace)
    pooled_fx = cc.gates_for(single_fx, cc.trace_for(None), RCOL, True)
    held_fx = heldout_table(single_fx, maps_fx)

    fin, fout, fnest = flat(maps_in), flat(maps_out), flat(maps_nest)
    cmp_out = compare_verdicts(fin, fout, stable)
    cmp_nest = compare_verdicts(fin, fnest, stable)
    cmp_pool = compare_verdicts({("pooled", s): v for s, v in pooled_in.items()},
                                {("pooled", s): v for s, v in pooled_nest.items()}, stable)
    ffx = flat(maps_fx)
    cmp_fx = compare_verdicts(fin, ffx, stable)
    cmp_pool_fx = compare_verdicts({("pooled", s): v for s, v in pooled_in.items()},
                                   {("pooled", s): v for s, v in pooled_fx.items()}, stable)

    # target labels are those of f^(-c), fitted on C\{c}: identical under nest labels
    held = heldout_table(single, maps_in)
    hc = {"stored": heldout_check(maps_in, held),
          "outer_labels": heldout_check(maps_out, held),
          "nest_labels": heldout_check(maps_nest, held),
          "fixed_hours_labels": heldout_check(maps_fx, held_fx)}
    assert hc["stored"]["supported"]["n_lift_ge_2"] == 74 and hc["stored"]["supported"]["n"] == 77
    assert hc["stored"]["not_supported"]["n_lift_ge_2"] == 14 and hc["stored"]["not_supported"]["n"] == 18

    def changed_success(new_maps):
        fm = flat(new_maps)
        out = []
        for k, h in held.items():
            if h["evaluable"] and sup(fin.get(k)) != sup(fm.get(k)):
                out.append({"campus": k[0], "system": k[1], "lift": h["lift"],
                            "reaches_two_fold": h["lift"] >= 2.0,
                            "supported_stored": sup(fin.get(k)), "supported_variant": sup(fm.get(k))})
        return out

    # per-pair gate statistics under the three label sets
    vrows = []
    for k in sorted(set(fin) | set(fout) | set(fnest) | set(ffx)):
        r = {"campus": k[0], "system": k[1], "group": group_of(k[1], stable),
             "heldout_evaluable": held.get(k, {}).get("evaluable"),
             "heldout_lift": held.get(k, {}).get("lift")}
        r["heldout_evaluable_fixed"] = held_fx.get(k, {}).get("evaluable")
        r["heldout_lift_fixed"] = held_fx.get(k, {}).get("lift")
        for name, fm in (("inner", fin), ("outer", fout), ("nest", fnest), ("fixed", ffx)):
            v = fm.get(k)
            r[f"S_{name}"] = None if v is None else v["S"]
            r[f"supported_{name}"] = sup(v)
            for g in GATES:
                r[f"{g}_{name}"] = None if v is None else v["scores"][g]
            for st in STAT_KEYS:
                r[f"{st}_{name}"] = None if v is None else v.get(st)
        vrows.append(r)
    ver = pd.DataFrame(vrows)
    ver.to_csv(T_A_VER, index=False)

    def stat_shift(a: str, b: str) -> dict:
        both = ver[ver[f"S_{a}"].notna() & ver[f"S_{b}"].notna()]
        out = {"n_pairs": int(len(both))}
        for st in ("n_pos", "pooled_lift", "frac_2x", "top_band"):
            x = pd.to_numeric(both[f"{st}_{a}"], errors="coerce")
            y = pd.to_numeric(both[f"{st}_{b}"], errors="coerce")
            dlt = (y - x).dropna()
            rel_ = ((y - x) / x).replace([np.inf, -np.inf], np.nan).dropna()
            out[st] = {"n_changed": int((dlt.abs() > 1e-12).sum()),
                       "median_abs_change": r4(dlt.abs().median()),
                       "max_abs_change": r4(dlt.abs().max()),
                       "median_relative_change": r4(rel_.median()),
                       "range_relative_change": [r4(rel_.min()), r4(rel_.max())]}
        nc = (both[f"n_campuses_{a}"] != both[f"n_campuses_{b}"]).sum()
        out["n_campuses_changed"] = int(nc)
        return out

    res = {
        "reproduction_of_stored_verdicts": repro,
        "stable_systems": stable,
        "label_agreement_overall": overall,
        "label_agreement_by_group": by_group,
        "label_agreement_by_system": per_sys,
        "gates_under_outer_labels": {"verdicts_vs_stored": cmp_out,
                                     "gate_statistics_shift": stat_shift("inner", "outer"),
                                     "supported_maps_by_system": supported_maps_by_system(maps_out),
                                     "heldout_pairs_with_changed_verdict": changed_success(maps_out)},
        "gates_under_nest_labels": {"verdicts_vs_stored": cmp_nest,
                                    "gate_statistics_shift": stat_shift("inner", "nest"),
                                    "supported_maps_by_system": supported_maps_by_system(maps_nest),
                                    "heldout_pairs_with_changed_verdict": changed_success(maps_nest),
                                    "pooled_map_vs_stored": cmp_pool,
                                    "pooled_map_supported": sorted(s for s, v in pooled_nest.items() if sup(v)),
                                    "pooled_map_n_scored": len(pooled_nest)},
        "gates_under_fixed_hours_labels": {
            "threshold_hours": FIXED_HOURS,
            "definition": ("reactive labour in quarter t+1 above a fixed number of hours, the "
                           "same for every system, campus and nest, applied to source campuses, "
                           "targets and the pooled map; no threshold is fitted"),
            "base_rate_all_units": r4(float(np.mean(np.concatenate([fixed_labels(x) for x in campuses])))),
            "base_rate_study_labels_outer": r4(float(single.y.mean())),
            "verdicts_vs_stored": cmp_fx,
            "gate_statistics_shift": stat_shift("inner", "fixed"),
            "supported_maps_by_system": supported_maps_by_system(maps_fx),
            "pooled_map_vs_stored": cmp_pool_fx,
            "pooled_map_supported": sorted(s for s, v in pooled_fx.items() if sup(v)),
            "pooled_map_n_scored": len(pooled_fx),
            "heldout_lift_by_campus": {x: r4(MET.lift_at_topk(
                single_fx.loc[rows_of(single_fx, x), "y"].to_numpy(),
                single_fx.loc[rows_of(single_fx, x), "score"].to_numpy(), C.TOPK_BUDGET))
                for x in campuses}},
        "supported_maps_by_system_stored": supported_maps_by_system(maps_in),
        "heldout_check": hc,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    return res


# --------------------------------------------------------------------------
# PART B: fits
# --------------------------------------------------------------------------
def fit_no7(kind: str, held_out: tuple) -> dict:
    """kind 'heldout': train on every row of the campuses outside held_out and 7.
    kind 'forward': the same campuses, rows anchored in 2016 or earlier.
    A single campus is scored on all its rows; a pair on all its rows
    (held-out) or its rows anchored in 2016 or earlier (forward)."""
    t0 = time.time()
    p, u, yr = panel(), univ(), year()
    excl = list(held_out) + [REMOVED]
    tmask = ~np.isin(u, excl)
    if kind == "forward":
        tmask &= yr <= HIST_END
    train = p[tmask]
    tu = set(train[C.COL_UNIV].astype(str))
    assert REMOVED not in tu, "campus 7 in a training set"
    assert not (tu & set(held_out)), "held-out campus in a training set"
    if kind == "forward":
        assert int(train["period_q"].max() // 4) <= HIST_END
    smask = np.isin(u, list(held_out))
    if kind == "forward" and len(held_out) == 2:
        smask &= yr <= HIST_END
    test = p[smask]
    assert REMOVED not in set(test[C.COL_UNIV].astype(str))
    sub = "single" if len(held_out) == 1 else "pair"
    name = "__".join(held_out) + ".parquet"
    rec = {"held_out": "+".join(held_out), "excluded": "+".join(excl), "kind": kind,
           "n_train": int(len(train)), "train_campuses": sorted(tu), "n_test": int(len(test)),
           "file": f"{sub}/{name}"}
    if len(test) == 0:
        rec["skipped"] = "no rows to score"
        return rec
    r = E.evaluate_split(train, test, LAYER, MODEL, TARGET, pctl=PCTL,
                         compute_ci=False, return_scores=True)
    if r is None:
        rec["skipped"] = "degenerate split"
        return rec
    assert np.array_equal(np.asarray(r["_test_univ"]).astype(str),
                          test[C.COL_UNIV].astype(str).to_numpy())
    df = pd.DataFrame({
        "held_out": "+".join(excl), "n_held_out": len(excl),
        "university": np.asarray(r["_test_univ"]).astype(str),
        "building": np.asarray(r["_test_building"]).astype(str),
        "system": np.asarray(r["_test_system"]).astype(str),
        "period_q": test["period_q"].to_numpy(),
        "y": np.asarray(r["_y"]).astype(np.int8),
        "score": np.asarray(r["_scores"], dtype=np.float32)})
    (OUT_DIR[kind] / sub).mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT_DIR[kind] / sub / name, index=False)
    rec.update({"n_train_pos": int(round(r["n_train"] * r["train_base_rate"])),
                "n_test_pos": int(df.y.sum()), "secs": round(time.time() - t0, 1)})
    return rec


def run_fits(campuses8: list, reuse: bool) -> dict:
    recs = {}
    for kind in ("heldout", "forward"):
        OUT_DIR[kind].mkdir(parents=True, exist_ok=True)
        recfile = OUT_DIR[kind] / "fits.json"
        old = json.load(open(recfile)) if (reuse and recfile.exists()) else {}
        splits = [(c,) for c in campuses8] + list(itertools.combinations(campuses8, 2))
        rk, t0 = {}, time.time()
        for i, ho in enumerate(splits):
            key = "+".join(ho)
            f = OUT_DIR[kind] / ("single" if len(ho) == 1 else "pair") / ("__".join(ho) + ".parquet")
            if reuse and key in old and (f.exists() or "skipped" in old[key]):
                rk[key] = old[key]
            else:
                rk[key] = fit_no7(kind, ho)
            if (i + 1) % 6 == 0 or i + 1 == len(splits):
                print(f"[79] {kind}: {i + 1}/{len(splits)} fits ({time.time() - t0:.0f} s)",
                      flush=True)
        json.dump(rk, open(recfile, "w"), indent=1)
        recs[kind] = rk
    return recs


def pair_file(d: Path, a: str, b: str) -> Path | None:
    for n in (f"{a}__{b}.parquet", f"{b}__{a}.parquet"):
        if (d / n).exists():
            return d / n
    return None


def empty_pred() -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(dtype=t) for k, t in
                         [("held_out", str), ("n_held_out", int), ("university", str),
                          ("building", str), ("system", str), ("period_q", int),
                          ("y", np.int8), ("score", np.float32)]})


def load_set(single_dir: Path, pair_dir: Path, campuses: list) -> tuple[dict, dict]:
    single = {c: pd.read_parquet(single_dir / f"{c}.parquet") for c in campuses}
    pairs = {}
    for a, b in itertools.combinations(campuses, 2):
        f = pair_file(pair_dir, a, b)
        pairs[frozenset((a, b))] = pd.read_parquet(f) if f is not None else empty_pred()
    return single, pairs


def check_against_comparator(campuses8: list) -> dict:
    """f^(-{c,7}) of this script has the training set of the comparator's pair
    fit {c,7}: identical scores and labels are required."""
    out = {"heldout": {}, "forward": {}}
    for c in campuses8:
        mine = pd.read_parquet(OUT_DIR["heldout"] / "single" / f"{c}.parquet")
        ref = pd.read_parquet(pair_file(V0_DIR / "pair", c, REMOVED))
        ref = ref[ref.university == c].reset_index(drop=True)
        for k in KEYS + ["y"]:
            assert np.array_equal(mine[k].to_numpy(), ref[k].to_numpy()), (c, k)
        d = float(np.max(np.abs(mine.score.to_numpy(np.float64) - ref.score.to_numpy(np.float64))))
        assert d == 0.0, f"held-out outer fit of {c} differs from V0 pair {c},7 by {d}"
        out["heldout"][c] = {"rows": int(len(mine)), "max_abs_score_diff": d}
        mine = pd.read_parquet(OUT_DIR["forward"] / "single" / f"{c}.parquet")
        mine = mine[(mine.period_q // 4) <= HIST_END].reset_index(drop=True)
        f = pair_file(PRE_PAIR, c, REMOVED)
        if f is None:
            out["forward"][c] = {"rows": int(len(mine)), "comparator": "no stored pair file"}
            continue
        ref = pd.read_parquet(f)
        ref = ref[ref.university == c].reset_index(drop=True)
        for k in KEYS + ["y"]:
            assert np.array_equal(mine[k].to_numpy(), ref[k].to_numpy()), (c, k, "forward")
        d = float(np.max(np.abs(mine.score.to_numpy(np.float64) - ref.score.to_numpy(np.float64)))) \
            if len(mine) else 0.0
        assert d == 0.0, f"forward outer fit of {c} differs from stored pre-2017 pair {c},7 by {d}"
        out["forward"][c] = {"rows_history": int(len(mine)), "max_abs_score_diff": d}
    return out


# --------------------------------------------------------------------------
# prior-record-trace table on a panel subset (script 60's construction)
# --------------------------------------------------------------------------
def trace_table(p: pd.DataFrame) -> pd.DataFrame:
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
    t.columns = ["campus", "system", "n_events", "n_zero"]
    t["campus"] = t["campus"].astype(str)
    return t


_TT: dict = {}


def trace_excl(excl: tuple, history_only: bool) -> pd.DataFrame:
    key = (tuple(sorted(excl)), history_only)
    if key not in _TT:
        m = ~np.isin(univ(), list(excl))
        if history_only:
            m &= year() <= HIST_END
        _TT[key] = trace_table(panel()[m])
    return _TT[key]


def same_trace(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    k = ["campus", "system"]
    a = a.assign(system=a.system.astype(str)).sort_values(k).reset_index(drop=True)
    b = b.assign(system=b.system.astype(str)).sort_values(k).reset_index(drop=True)
    return a[k + ["n_events", "n_zero"]].equals(b[k + ["n_events", "n_zero"]])


# --------------------------------------------------------------------------
# PART B: held-out maps
# --------------------------------------------------------------------------
def part_b_heldout(campuses9: list, campuses8: list, stable: list) -> dict:
    # reference: V0 CPU, campus 7 present
    s9, p9 = load_set(V0_DIR / "single", V0_DIR / "pair", campuses9)
    single9 = cc._add_ranks(pd.concat([s9[c] for c in campuses9], ignore_index=True))
    for c in campuses9:
        assert same_trace(trace_excl((c,), False), cc.trace_for(c))
    maps9 = held_out_maps(single9, p9, campuses9, campuses9, lambda j: trace_excl((j,), False))
    pooled9 = cc.gates_for(single9, cc.trace_for(None), RCOL, True)
    # V0 CPU must reproduce script 72's reference numbers
    v0 = json.load(open(C.METRICS / "outcome_definition_sensitivity.json"))["results"]["V0"]
    n_sup9 = int(sum(sup(v) for v in flat(maps9).values()))
    assert len(flat(maps9)) == 141 and n_sup9 == v0["held_out_maps"]["n_supported"], n_sup9
    held9 = heldout_table(single9, maps9)
    hc9 = heldout_check(maps9, held9)
    assert hc9["supported"]["n_lift_ge_2"] == v0["heldout_check"]["supported"]["n_lift_ge_2"]
    assert hc9["supported"]["n"] == v0["heldout_check"]["supported"]["n"]
    assert hc9["not_supported"]["n"] == v0["heldout_check"]["not_supported"]["n"]
    assert sorted(s for s, v in pooled9.items() if sup(v)) == v0["pooled_map"]["supported"]
    ref8 = {j: maps9[j] for j in campuses8}

    # campus 7 removed
    s8, p8 = load_set(OUT_DIR["heldout"] / "single", OUT_DIR["heldout"] / "pair", campuses8)
    for c, f in s8.items():
        assert REMOVED not in set(f.university)
        assert np.array_equal(f.y.to_numpy(), labels_for(c, (c, REMOVED)))
    for fs, f in p8.items():
        a, b = sorted(fs)
        for x in (a, b):
            assert np.array_equal(f.loc[rows_of(f, x), "y"].to_numpy(),
                                  labels_for(x, (a, b, REMOVED)))
    single8 = cc._add_ranks(pd.concat([s8[c] for c in campuses8], ignore_index=True))
    maps8 = held_out_maps(single8, p8, campuses8, campuses8,
                          lambda j: trace_excl((j, REMOVED), False))
    pooled8 = cc.gates_for(single8, trace_excl((REMOVED,), False), RCOL, True)
    for j in campuses8:      # no campus-7 row in any source pool
        assert REMOVED not in set(cc.dev_corpus(j, campuses8, single8, p8, "double").university)

    held_ref = heldout_table(single9, ref8)
    held_no7 = heldout_table(single8, maps8)
    fr, fn = flat(ref8), flat(maps8)
    cmpv = compare_verdicts(fr, fn, stable)
    both_ev = sorted(k for k in set(held_ref) & set(held_no7)
                     if held_ref[k]["evaluable"] and held_no7[k]["evaluable"])

    rows = []
    for k in sorted(set(fr) | set(fn)):
        a, b = fr.get(k), fn.get(k)
        hr, hn = held_ref.get(k, {}), held_no7.get(k, {})
        r = {"campus": k[0], "system": k[1], "group": group_of(k[1], stable),
             "S_ref": None if a is None else a["S"], "supported_ref": sup(a),
             "S_no7": None if b is None else b["S"], "supported_no7": sup(b),
             "verdict_changed": sup(a) != sup(b),
             "heldout_evaluable_ref": hr.get("evaluable"), "heldout_lift_ref": hr.get("lift"),
             "heldout_evaluable_no7": hn.get("evaluable"), "heldout_lift_no7": hn.get("lift")}
        for g in GATES:
            r[f"{g}_ref"] = None if a is None else a["scores"][g]
            r[f"{g}_no7"] = None if b is None else b["scores"][g]
        for st in ("n_campuses", "n_pos", "pooled_lift", "frac_2x"):
            r[f"{st}_ref"] = None if a is None else a.get(st)
            r[f"{st}_no7"] = None if b is None else b.get(st)
        rows.append(r)
    pd.DataFrame(rows).to_csv(T_B_HO, index=False)

    lift_shift = [held_no7[k]["lift"] - held_ref[k]["lift"] for k in both_ev]
    return {
        "reference_9_targets_V0_cpu": {"n_pairs": 141, "n_supported": n_sup9,
                                       "heldout_check": hc9,
                                       "pooled_map_supported": sorted(s for s, v in pooled9.items() if sup(v))},
        "reference_8_targets": {"n_pairs": len(fr),
                                "n_supported": int(sum(sup(v) for v in fr.values())),
                                "supported_maps_by_system": supported_maps_by_system(ref8),
                                "heldout_check": heldout_check(ref8, held_ref)},
        "campus7_removed": {"n_pairs": len(fn),
                            "n_supported": int(sum(sup(v) for v in fn.values())),
                            "supported_maps_by_system": supported_maps_by_system(maps8),
                            "heldout_check": heldout_check(maps8, held_no7),
                            "pooled_map_supported": sorted(s for s, v in pooled8.items() if sup(v)),
                            "pooled_map_n_scored": len(pooled8)},
        "verdicts_vs_reference": cmpv,
        "pooled_map_vs_reference_9": compare_verdicts(
            {("pooled", s): v for s, v in pooled9.items()},
            {("pooled", s): v for s, v in pooled8.items()}, stable),
        "matched_evaluable_pairs": {
            "n": len(both_ev),
            "reference": heldout_check(ref8, held_ref, both_ev),
            "campus7_removed": heldout_check(maps8, held_no7, both_ev),
            "heldout_lift_change_median": r4(np.median(lift_shift)) if lift_shift else None,
            "heldout_lift_change_range": [r4(min(lift_shift)), r4(max(lift_shift))] if lift_shift else None,
            "n_crossing_two_fold": int(sum((held_ref[k]["lift"] >= 2) != (held_no7[k]["lift"] >= 2)
                                           for k in both_ev))},
        # which side moves the held-out contrast: the verdicts or the held-out lifts
        "decomposition_on_matched_pairs": {
            "reference_verdicts_reference_lifts": heldout_check(ref8, held_ref, both_ev),
            "no7_verdicts_reference_lifts": heldout_check(maps8, held_ref, both_ev),
            "reference_verdicts_no7_lifts": heldout_check(ref8, held_no7, both_ev),
            "no7_verdicts_no7_lifts": heldout_check(maps8, held_no7, both_ev)},
    }


# --------------------------------------------------------------------------
# PART B: forward test
# --------------------------------------------------------------------------
def forward_rows(single: dict, pairs: dict, campuses: list, targets: list, excl_extra: tuple):
    rows, cert = [], {}
    for c in targets:
        dev = cc.dev_corpus(c, campuses, None, pairs, "double")
        assert (dev.university != c).all()
        if REMOVED in excl_extra:
            assert REMOVED not in set(dev.university)
        if len(dev):
            assert int((dev.period_q // 4).max()) <= HIST_END
        cert[c] = cc.gates_for(dev, trace_excl((c,) + excl_extra, True), RCOL, True)
        s = single[c]
        yr = s.period_q // 4
        for k in sorted(s.system.unique()):
            e = s[(s.system == k) & yr.isin(EVAL_YEARS)]
            h = s[(s.system == k) & (yr <= HIST_END)]
            ev = bool(e.y.sum() >= MIN_POS and len(e) >= MIN_ROWS)
            hev = bool(h.y.sum() >= MIN_POS and len(h) >= MIN_ROWS)
            g = cert[c].get(k)
            rows.append({
                "campus": c, "system": k, "evaluable": ev,
                "lift_eval": (round(float(MET.lift_at_topk(e.y.to_numpy(), e.score.to_numpy(),
                                                           C.TOPK_BUDGET)), 3) if ev else None),
                "local_evaluable": hev,
                "local_lift": (round(float(MET.lift_at_topk(h.y.to_numpy(), h.score.to_numpy(),
                                                            C.TOPK_BUDGET)), 3) if hev else None),
                "S_peer": None if g is None else g["S"], "verdict_peer": g is not None,
                "supported_peer": sup(g)})
    t = pd.DataFrame(rows)
    t["holds"] = t.lift_eval >= 2.0
    t["validated_locally"] = t.local_evaluable & (t.local_lift >= 2.0)
    return t, cert


def forward_summary(t: pd.DataFrame) -> dict:
    ev = t[t.evaluable]
    h = ev.holds.astype(bool)

    def blk(m):
        return sr.lift_summary(ev.loc[m, "lift_eval"].tolist())

    cold = ~ev.local_evaluable
    out = {"n_evaluable": int(len(ev)),
           "all": blk(ev.index == ev.index),
           "supported": blk(ev.supported_peer),
           "not_supported": blk(ev.verdict_peer & ~ev.supported_peer),
           "no_score": blk(~ev.verdict_peer),
           "validated_locally": blk(ev.validated_locally),
           "local_evaluable_not_validated": blk(ev.local_evaluable & ~ev.validated_locally),
           "cold_start_all": blk(cold),
           "cold_start_supported": blk(cold & ev.supported_peer),
           "cold_start_not_supported_or_no_score": blk(cold & ~ev.supported_peer),
           "supported_short": [{"campus": r.campus, "system": r.system, "lift": r.lift_eval,
                                "cold_start": not r.local_evaluable}
                               for r in ev[ev.supported_peer & ~h].itertuples()],
           "n_pairs_with_peer_verdict": int(t.verdict_peer.sum()),
           "n_supported_peer_all_pairs": int(t.supported_peer.sum())}
    s, n = out["supported"], out["not_supported"]
    if s["n"] and (n["n"] + out["no_score"]["n"]):
        k_ns = n["n_lift_ge_2"] + out["no_score"]["n_lift_ge_2"]
        n_ns = n["n"] + out["no_score"]["n"]
        out["difference_supported_minus_rest_points"] = round(100 * (s["share_lift_ge_2"] - k_ns / n_ns), 2)
    if n["n"]:
        out["difference_supported_minus_not_supported_points"] = round(
            100 * (s["share_lift_ge_2"] - n["share_lift_ge_2"]), 2)
    cs, cn = out["cold_start_supported"], out["cold_start_not_supported_or_no_score"]
    if cs["n"] and cn["n"]:
        out["cold_start_difference_points"] = round(100 * (cs["share_lift_ge_2"] - cn["share_lift_ge_2"]), 2)
    return out


def part_b_forward(campuses9: list, campuses8: list, stable: list) -> dict:
    # reference: the stored CPU pre-2017 fits of script 60, campus 7 present
    s9, p9 = load_set(PRE_SINGLE, PRE_PAIR, campuses9)
    t9, cert9 = forward_rows(s9, p9, campuses9, campuses9, ())
    lh = pd.read_csv(C.TABLES / "local_history_baseline.csv", dtype={"campus": str})
    dl = pd.read_csv(C.TABLES / "direct_local_validation.csv", dtype={"campus": str})
    m = t9.merge(lh, on=["campus", "system"], how="left", validate="one_to_one")
    assert len(m) == len(lh) == len(t9)
    assert (m.evaluable_x == m.evaluable_y).all()
    assert np.allclose(m.S_peer_x.astype(float).fillna(-1), m.S_peer_y.astype(float).fillna(-1))
    ev = m[m.evaluable_x]
    assert np.allclose(ev.lift_eval.astype(float), ev.lift_eval_model.astype(float), atol=1e-9)
    m2 = t9.merge(dl, on=["campus", "system"], how="inner", validate="one_to_one")
    assert len(m2) == len(dl)
    assert ((m2.all_verdict == "validated") == m2.validated_locally).all()
    assert ((m2.all_verdict == "no local evaluation") == ~m2.local_evaluable).all()
    f9 = forward_summary(t9)
    assert (f9["supported"]["n"], f9["supported"]["n_lift_ge_2"]) == (61, 54), f9["supported"]
    assert (f9["cold_start_supported"]["n"], f9["cold_start_supported"]["n_lift_ge_2"]) == (22, 15)

    s8, p8 = load_set(OUT_DIR["forward"] / "single", OUT_DIR["forward"] / "pair", campuses8)
    for c, f in s8.items():
        assert REMOVED not in set(f.university)
    t8, cert8 = forward_rows(s8, p8, campuses8, campuses8, (REMOVED,))
    for j in campuses8:
        assert REMOVED not in set(cc.dev_corpus(j, campuses8, None, p8, "double").university)

    tr8 = t9[t9.campus.isin(campuses8)].reset_index(drop=True)
    mm = tr8.merge(t8, on=["campus", "system"], how="outer", suffixes=("_ref", "_no7"),
                   indicator=True)
    mm["group"] = [group_of(s, stable) for s in mm.system]
    mm.to_csv(T_B_FW, index=False)
    fref = {(r.campus, r.system): ({"S": r.S_peer} if r.verdict_peer else None)
            for r in tr8.itertuples()}
    fno7 = {(r.campus, r.system): ({"S": r.S_peer} if r.verdict_peer else None)
            for r in t8.itertuples()}
    keys = sorted(k for k in set(fref) | set(fno7) if (fref.get(k) or fno7.get(k)))
    changes = [{"campus": k[0], "system": k[1], "group": group_of(k[1], stable),
                "S_ref": None if fref.get(k) is None else fref[k]["S"],
                "S_no7": None if fno7.get(k) is None else fno7[k]["S"]}
               for k in keys if sup(fref.get(k)) != sup(fno7.get(k))]
    a = [sup(fref.get(k)) for k in keys]
    b = [sup(fno7.get(k)) for k in keys]
    both_ev = mm[(mm.evaluable_ref == True) & (mm.evaluable_no7 == True)]  # noqa: E712
    # which side moves the comparison: peer verdicts or outcomes (and local evaluation)
    vcols = ["S_peer", "verdict_peer", "supported_peer"]
    ocols = ["evaluable", "lift_eval", "holds", "local_evaluable", "local_lift", "validated_locally"]
    mix_v = tr8[["campus", "system"] + ocols].merge(t8[["campus", "system"] + vcols],
                                                    on=["campus", "system"], how="inner")
    mix_o = t8[["campus", "system"] + ocols].merge(tr8[["campus", "system"] + vcols],
                                                   on=["campus", "system"], how="inner")
    assert len(mix_v) == len(tr8) == len(t8) == len(mix_o)
    return {"reference_9_targets": f9,
            "reference_8_targets": forward_summary(tr8),
            "campus7_removed": forward_summary(t8),
            "peer_verdicts_vs_reference": {**sr.agreement(a, b),
                                           "n_supported_reference": int(sum(a)),
                                           "n_supported_no7": int(sum(b)),
                                           "verdict_changes": changes},
            "local_validation_changes": int(((both_ev.validated_locally_ref !=
                                              both_ev.validated_locally_no7)).sum()),
            "cold_start_membership_changes": int(((mm.local_evaluable_ref != mm.local_evaluable_no7)
                                                  & (mm._merge == "both")).sum()),
            "decomposition": {"no7_verdicts_reference_outcomes": forward_summary(mix_v),
                              "reference_verdicts_no7_outcomes": forward_summary(mix_o)},
            "matched_evaluable_pairs": {
                "n": int(len(both_ev)),
                "n_crossing_two_fold": int((both_ev.holds_ref != both_ev.holds_no7).sum()),
                "lift_change_median": r4((both_ev.lift_eval_no7 - both_ev.lift_eval_ref).median()),
                "lift_change_range": [r4((both_ev.lift_eval_no7 - both_ev.lift_eval_ref).min()),
                                      r4((both_ev.lift_eval_no7 - both_ev.lift_eval_ref).max())]}}


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all", choices=["A", "B", "all"])
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    sums_before = checksums()
    panel_sha = sums_before[rel(C.DATA_PROCESSED / "panel_quarter.parquet")]
    campuses9 = sorted(set(univ()))
    campuses8 = [c for c in campuses9 if c != REMOVED]
    num, cat = FE.LAYERS[LAYER]
    params = M.MODEL_FACTORY[MODEL](num, cat).get_params()
    assert params["device"] == "cpu"

    out = json.load(open(OUT_JSON)) if OUT_JSON.exists() else {}
    out.update({"script": "scripts/79_thresholds_and_removal.py",
                "panel_sha256": panel_sha,
                "fit_configuration": {"layer": LAYER, "model": MODEL, "target": TARGET,
                                      "pctl": PCTL, "device": params["device"],
                                      "n_jobs_xgboost": params["n_jobs"],
                                      "n_estimators": params["n_estimators"],
                                      "max_depth": params["max_depth"],
                                      "learning_rate": params["learning_rate"],
                                      "seed": params["random_state"]}})

    stored = None
    if args.part in ("A", "all"):
        print("[79] part A", flush=True)
        out["part_A"] = part_a()
        print(f"[79] part A done in {out['part_A']['runtime_seconds']} s", flush=True)
    stable = ["B20", "C10", "C30", "D20", "D30", "D40", "D50", "E10", "E20"]
    if args.part in ("B", "all"):
        print("[79] part B fits", flush=True)
        tb = time.time()
        recs = run_fits(campuses8, args.reuse)
        n_fit = sum(1 for k in recs.values() for r in k.values() if "skipped" not in r)
        skipped = [(kind, r["held_out"], r["skipped"]) for kind, k in recs.items()
                   for r in k.values() if "skipped" in r]
        for kind, k in recs.items():
            for r in k.values():
                assert REMOVED not in r["train_campuses"]
        inv = check_against_comparator(campuses8)
        print(f"[79] fits done ({n_fit} fitted, skipped {skipped}); outer fits equal the "
              "comparator's pair fits with campus 7", flush=True)
        out["part_B"] = {
            "fits": {"n_fitted": n_fit, "skipped": skipped, "secs": round(time.time() - tb, 1),
                     "no_campus7_row_in_any_training_set": True,
                     "outer_fits_equal_comparator_pair_fits_with_campus7": inv},
            "heldout_maps": part_b_heldout(campuses9, campuses8, stable),
            "forward_test": part_b_forward(campuses9, campuses8, stable)}
    sums_after = checksums()
    assert sums_after == sums_before, "a stored input changed during the run"
    out["stored_inputs_unchanged_sha256"] = True
    out["n_stored_inputs_checked"] = len(sums_before)
    out["runtime_seconds_last_run"] = round(time.time() - t0, 1)
    json.dump(sr.jsonable(out), open(OUT_JSON, "w"), indent=1)
    print(f"[79] wrote {rel(OUT_JSON)} in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
