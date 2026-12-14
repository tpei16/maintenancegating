#!/usr/bin/env python
"""
78_gate_ablation.py -- the incremental value of each gate, and of the gates
together, against simpler rules that read the same source-campus evidence,
compared on the same units and at matched operating points.

UNITS OF COMPARISON (every rule is applied to the same records of each unit)
  permuted-score draws   the 33,543 draws of 66_deranged_ranking_transfer.py,
                         read from its per-draw table (gate scores and gate
                         quantities stored per draw); the partially pooled
                         rule is not available on these draws.
  graded draws           the 89,373 draws of 73_graded_transfer_loss.py
                         (partial permutation, rank mixing, reversal on a
                         quarter to all of the evaluable source campuses).
                         Script 73 stores one row per case and cell, so the
                         draws are regenerated here with its functions and
                         seeds (no model is fitted) and every stored per-cell
                         share is asserted equal to the regenerated one.
  held-out pairs         the 141 campus-system pairs of the nine held-out
                         maps (fold_gate_verdicts.csv), 95 evaluable on the
                         target campus, 7 shortfalls (held-out lift < 2);
                         P of the partially pooled rule from
                         partial_pooling_rule.csv.
  forward pairs          the peer arm of 60_local_history_baseline.py: gates
                         on the peers' records through 2016, each peer read
                         through the pre-2017 pair fit f_h^(-{c,d}); outcome
                         the top-decile lift in 2017 to 2019 (91 evaluable,
                         11 shortfalls).  The gates are recomputed from the
                         stored pre-2017 predictions (no refit) and asserted
                         equal to local_history_baseline.csv; P of the
                         partially pooled rule is computed here for the first
                         time on these pairs (post-protocol), with two
                         independent bootstrap seeds.
  search draws           new disruption types (post-protocol), held-out maps
                         only, generated with fresh seeds in two independent
                         seed blocks; see SEARCH below.

RULES (support = True)
  full                    S >= 2/3 (script 45)
  drop_<gate>             the same aggregation with one gate removed: mean of
                          the four remaining scores, prerequisite cap over the
                          remaining prerequisites
  pass_<gate>             the same aggregation with one gate's score set to
                          pass, so that the gate can no longer withhold
  count_only              data sufficiency not at fail (N_c >= 3, N_h >= 100)
  count_trace             data sufficiency and prior-record trace not at fail;
                          identical to the count-based rule of script 56
                          (asserted on every unit)
  count_transfer          data sufficiency and transfer stability not at fail
  prerequisites           no prerequisite gate at fail
  transfer_fail           transfer stability not at fail
  transfer_caution        transfer stability at pass
  gradient_only           risk-gradient reliability not at fail
  transfer_gradient       transfer stability and risk-gradient reliability not at fail
  mean                    unweighted mean of the five gate scores >= 2/3
  partially_pooled        P >= 0.8 (script 67)
  pooled_lift             pooled top-decile lift >= 2
  accept_all

MATCHED OPERATING POINTS.  Rules with a continuous score (S, mean gate score,
transfer share F, P, pooled lift L, top-band ratio Q, N_h) are swept over every
attainable cutoff (support when score >= cutoff; a missing score withholds).
  coverage-matched   the cutoff whose number of supported pairs is closest to
                     the full rule's (98 of the 141 held-out pairs; 70 of the
                     122 forward pairs with a peer verdict); reads no outcome,
                     so it compares the rules at equal review cost.
  cost-matched       post hoc: the cutoff with the highest detection of
                     shortfalls whose false withholding of successes does not
                     exceed the full rule's, and the cutoff with the lowest
                     false withholding whose detection is at least the full
                     rule's, on the held-out pairs and on the forward pairs.
                     These cutoffs are chosen on the outcomes they are scored
                     on (7 and 11 shortfalls), so they flatter the rule.
  controlled-cost    the highest cutoff at which the rule withholds no more
                     of the 84 unperturbed held-out cases and of the benign
                     weakening (half of the units permuted on every campus,
                     own lift about 2.75, still above two-fold) than the full
                     rule does; detection in the harmful disruption cells is
                     then compared at equal false alarm in the controlled
                     tests (the most favourable cutoff for the rival under
                     that constraint).
At every matched cutoff the rule is also applied to the unperturbed cases and
to every disruption cell of the held-out maps, beside the full rule.

SEARCH (post-protocol; held-out maps, 84 cases; 20 draws per cell and block,
blocks 1 and 2 with independent seeds [RANDOM_SEED, 78, block, ...]):
  reversal_k            reversal on exactly k = 1, 2, 3 evaluable campuses
  reversal_largest      reversal on the evaluable campus with most high-burden
                        quarters (deterministic campus choice)
  reversal_smallest     the same on the campus with fewest
  permutation_largest   full permutation on the largest campus
  mixture               reversal on one campus plus full permutation on
                        ceil(n/4) other campuses
  partial_reversal      on a share q of campuses, a random half of the units of
                        each quarter have their order reversed among themselves
  below_top_scramble    on a share q of campuses, units below the top fifth of
                        their quarter are permuted among themselves (top fifth
                        intact)
  top_band_inversion    on a share q of campuses, the top fifth of each quarter
                        is reversed among itself (rest intact)
  building_subset       on a share q of campuses, units of a random half of the
                        buildings are permuted among themselves within quarter

Usage:  python scripts/78_gate_ablation.py --stage regen73|forward|search|analyze

Outputs -> results/tables/gate_ablation_draws_graded.csv   (stage regen73, one row per draw)
           results/tables/gate_ablation_forward.csv        (stage forward, one row per pair)
           results/tables/gate_ablation_draws_search.csv   (stage search, one row per draw)
           results/metrics/gate_ablation.json              (stage analyze)
           results/tables/gate_ablation_units.csv          (rule-by-unit-type outcome table)
           results/tables/gate_ablation_disruptions.csv    (rule-by-disruption-cell table)
           results/tables/gate_ablation_matched.csv        (matched operating points)
           results/tables/gate_ablation_curve.csv          (detection against false withholding)
"""
from __future__ import annotations
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("FMSCREEN_DEVICE", "cpu")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "FMSCREEN_THREADS"):
    os.environ[_v] = "1"

import sys, json, time, math, hashlib, argparse, importlib.util
from pathlib import Path
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fmscreen import config as C
from fmscreen import metrics as MET


def _load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


g73 = _load("graded_transfer_loss", "73_graded_transfer_loss.py")
dr, pp, cc, sr, va = g73.dr, g73.pp, g73.cc, g73.sr, g73.va

GATES, HARD = cc.GATES, cc.HARD
FAIL, CAUTION, PASS = cc.FAIL, cc.CAUTION, cc.PASS
S_CUT = cc.S_CUT
RCOL = dr.RCOL
K = C.TOPK_BUDGET
SEED = C.RANDOM_SEED
P0 = pp.P0_PRINCIPAL
HIST_END = 2016

OUT_GRADED = C.TABLES / "gate_ablation_draws_graded.csv"
OUT_FORWARD = C.TABLES / "gate_ablation_forward.csv"
OUT_SEARCH = C.TABLES / "gate_ablation_draws_search.csv"
OUT_JSON = C.METRICS / "gate_ablation.json"
OUT_UNITS = C.TABLES / "gate_ablation_units.csv"
OUT_DISR = C.TABLES / "gate_ablation_disruptions.csv"
OUT_MATCH = C.TABLES / "gate_ablation_matched.csv"
OUT_CURVE = C.TABLES / "gate_ablation_curve.csv"

RULES = ["full"] + [f"drop_{g}" for g in GATES] + [f"pass_{g}" for g in GATES] + [
    "count_only", "count_trace", "count_transfer", "prerequisites", "transfer_fail",
    "transfer_caution", "gradient_only", "transfer_gradient", "mean", "partially_pooled",
    "pooled_lift", "accept_all"]
RULE_LABEL = {
    "full": "Full five-gate rule (S >= 2/3)",
    "drop_data_sufficiency": "Without data sufficiency",
    "drop_risk_concentration": "Without risk concentration",
    "drop_transfer_stability": "Without transfer stability",
    "drop_risk_gradient": "Without risk-gradient reliability",
    "drop_prior_record_trace": "Without prior-record trace",
    "pass_data_sufficiency": "Data sufficiency set to pass",
    "pass_risk_concentration": "Risk concentration set to pass",
    "pass_transfer_stability": "Transfer stability set to pass",
    "pass_risk_gradient": "Risk-gradient reliability set to pass",
    "pass_prior_record_trace": "Prior-record trace set to pass",
    "count_only": "Count only (data sufficiency not at fail)",
    "count_trace": "Count + trace (= count-based rule)",
    "count_transfer": "Count + transfer (neither at fail)",
    "prerequisites": "Three prerequisites, none at fail",
    "transfer_fail": "Transfer only, fail withholds",
    "transfer_caution": "Transfer only, caution or fail withholds",
    "gradient_only": "Risk gradient only, fail withholds",
    "transfer_gradient": "Transfer + gradient, a fail withholds",
    "mean": "Unweighted mean of gate scores >= 2/3",
    "partially_pooled": "Partially pooled, P >= 0.8",
    "pooled_lift": "Pooled lift >= 2",
    "accept_all": "Accept every system",
}
# continuous scores: higher means more support; support when score >= cutoff
SCORES = {"full": "S", "mean": "mean_score", "transfer_caution": "frac_2x",
          "partially_pooled": "P", "pooled_lift": "pooled_lift_raw",
          "gradient_only": "top_band", "count_only": "n_pos"}


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def assert_new(*paths):
    for p in paths:
        assert not Path(p).exists(), f"{Path(p).name} exists; this script writes new files only"


# ==========================================================================
# rules from gate scores
# ==========================================================================
def aggregate(sc: np.ndarray, use: list[int], hard: list[int]) -> np.ndarray:
    """S of eq. (S) on the gate columns `use`, with prerequisites `hard`."""
    m = sc[:, use].mean(axis=1)
    h = (sc[:, hard] == FAIL).sum(axis=1)
    return np.where(h >= 2, 0.0, np.where(h == 1, np.minimum(m, 0.5), m))


def apply_rules(df: pd.DataFrame) -> pd.DataFrame:
    """Support flags of every rule for the units of df (gate columns, quantities)."""
    sc = df[GATES].to_numpy(float)
    gi = {g: i for i, g in enumerate(GATES)}
    hard = [gi[g] for g in HARD]
    out = pd.DataFrame(index=df.index)
    S = aggregate(sc, list(range(5)), hard)
    out["full"] = S >= S_CUT
    for g in GATES:
        use = [i for i in range(5) if i != gi[g]]
        out[f"drop_{g}"] = aggregate(sc, use, [h for h in hard if h != gi[g]]) >= S_CUT
        sp = sc.copy(); sp[:, gi[g]] = PASS
        out[f"pass_{g}"] = aggregate(sp, list(range(5)), hard) >= S_CUT
    ds, rc, ts, rg, tr = (sc[:, gi[g]] for g in GATES)
    out["count_only"] = ds != FAIL
    out["count_trace"] = (ds != FAIL) & (tr != FAIL)
    out["count_transfer"] = (ds != FAIL) & (ts != FAIL)
    out["prerequisites"] = (ds != FAIL) & (ts != FAIL) & (rg != FAIL)
    out["transfer_fail"] = ts != FAIL
    out["transfer_caution"] = ts == PASS
    out["gradient_only"] = rg != FAIL
    out["transfer_gradient"] = (ts != FAIL) & (rg != FAIL)
    out["mean"] = sc.mean(axis=1) >= S_CUT
    if "P" in df:
        P = pd.to_numeric(df["P"], errors="coerce")
        pr = (P >= P0).astype(object)
        out["partially_pooled"] = pr.where(df.get("P_available", pd.Series(True, index=df.index)), None)
    else:
        out["partially_pooled"] = None
    out["pooled_lift"] = pd.to_numeric(df["pooled_lift_raw"], errors="coerce") >= 2.0
    out["accept_all"] = True
    # S stored with the unit must equal the recomputed S
    if "S" in df:
        assert np.allclose(np.round(S, 4), np.round(df["S"].to_numpy(float), 4), atol=1e-6), \
            "recomputed S differs from the stored S"
    return out


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["mean_score"] = df[GATES].mean(axis=1)
    if "pooled_lift_raw" not in df:
        df["pooled_lift_raw"] = df["pooled_lift"]
    return df


# ==========================================================================
# stage regen73: the graded draws of script 73, one row per draw
# ==========================================================================
def setup_cases(maps_kind: str = "all", check: bool = True) -> dict:
    """The cases of script 73, built with its functions and seeds."""
    t0 = time.time()
    single, pairs = cc.load_single(), cc.load_pairs()
    campuses = sorted(single.university.unique())
    systems = sorted(single.system.unique())
    outer = {c: cc.gates_for(cc.dev_corpus(c, campuses, single, pairs, "double"),
                             cc.trace_for(c), RCOL, True) for c in campuses}
    pooled = cc.gates_for(single, cc.trace_for(None), RCOL, True)
    ref = dr.check_reference(outer, pooled, campuses)
    stored_ho = pd.read_csv(C.TABLES / "partial_pooling_rule.csv", dtype={"campus": str})
    stored_pool = json.load(open(C.METRICS / "partial_pooling_rule.json"))["pooled_map"]
    ra = pd.read_csv(C.TABLES / "route_aligned_evaluation.csv", dtype={"campus": str})
    seeds = g73.pp_seed_table(campuses, systems, SEED)
    maps = [("pooled", "all", single, cc.trace_for(None), pooled)]
    for c in campuses:
        maps.append(("held_out", c, cc.dev_corpus(c, campuses, single, pairs, "double"),
                     cc.trace_for(c), outer[c]))
    pool_sys = va.scale_variant({}, va.with_system_percentile(single), [], {}, pooled, "R_system")[1]
    pool_R = va.scale_variant({}, va.with_system_percentile(single), [], {}, pooled, RCOL)[1]
    selection = {}
    for mi, (kind, tgt, frame, trace, res) in enumerate(maps):
        if maps_kind == "held_out" and kind != "held_out":
            continue
        chosen = [s for s in sorted(res) if res[s]["S"] >= S_CUT and res[s]["n_campuses"] >= dr.MIN_EVALUABLE]
        selection[tgt] = chosen
        corpus = "pooled" if kind == "pooled" else tgt
        for s in chosen:
            case = g73.build_case(kind, tgt, mi, s, systems.index(s), frame, trace, res[s], corpus, seeds)
            if kind == "pooled":
                Pst = stored_pool[s]["P"]
                ls, lR = pool_sys[s]["pooled_lift"], pool_R[s]["pooled_lift"]
            else:
                r = stored_ho[(stored_ho.campus == tgt) & (stored_ho.system == s)].iloc[0]
                Pst = float(r.P_lift_ge_2)
                rr = ra[(ra.campus == tgt) & (ra.system == s)].iloc[0]
                ls, lR = float(rr.pooled_lift_system_percentile), float(rr.pooled_lift_campus_percentile_R)
            assert round(case.P0, 4) == Pst, (kind, tgt, s, case.P0, Pst)
            assert abs(round(case.lift_sys0, 2) - ls) < 1e-9
            assert abs(round(case.lift_R0, 2) - lR) < 1e-9
            assert abs(round(case.lift_raw0, 2) - res[s]["pooled_lift"]) < 1e-9
            g73.CASES[(kind, tgt, s)] = case
        if chosen and check:
            for p, sts in g73.PERTURBATIONS.items():
                g73.check_transport(g73.CASES[(kind, tgt, chosen[0])], frame, p, sts[0])
    print(f"[78] {len(g73.CASES)} cases built, stored verdicts, P and lifts reproduced "
          f"({time.time() - t0:.0f} s)", flush=True)
    return {"ref": ref, "selection": selection, "campuses": campuses, "systems": systems}


def stage_regen73(args) -> None:
    assert_new(OUT_GRADED)
    t0 = time.time()
    info = setup_cases("all")
    tasks = []
    for key, case in g73.CASES.items():
        n = len(case.cell.evaluable)
        tasks.append((key, "none", 0.0, 0.0, 0, 0))
        for p, sts in g73.PERTURBATIONS.items():
            for st in sts:
                for q in g73.SHARES:
                    tasks += [(key, p, st, q, g73.k_for(q, n), j) for j in range(30)]
    if args.limit:
        tasks = tasks[:args.limit]
    recs = []
    tb = time.time()
    for i, t in enumerate(tasks, 1):
        recs.append(g73.draw(*t))
        if i % 2000 == 0:
            el = time.time() - tb
            print(f"[78] regen73 {i}/{len(tasks)} ({el:.0f} s, eta {el / i * (len(tasks) - i):.0f} s)",
                  flush=True)
    dd = (pd.DataFrame(recs)
          .sort_values(["map", "target_campus", "system", "perturbation", "strength", "q", "draw"])
          .reset_index(drop=True))
    if args.limit:
        print(f"[78] probe: {len(tasks)} draws in {time.time() - tb:.1f} s"); return

    # ---- reproduction: every per-case, per-cell share of script 73 ----
    stored = pd.read_csv(C.TABLES / "graded_transfer_loss.csv", dtype={"target_campus": str})
    pert = dd[dd.perturbation != "none"]
    tabs = []
    for kind in ("pooled", "held_out"):
        tab, _ = g73.cell_tables(pert[pert["map"] == kind], ["map", "target_campus", "system"])
        tabs.append(tab)
    tab = pd.concat(tabs, ignore_index=True)
    keys = ["map", "target_campus", "system", "perturbation", "strength", "q"]
    st = stored[stored.perturbation != "none"]
    m = tab.merge(st, on=keys, how="outer", suffixes=("", "_st"), indicator=True, validate="one_to_one")
    assert (m["_merge"] == "both").all(), "cells differ between the regenerated and stored tables"
    n_cols = 0
    for c in tab.columns:
        if c in keys or f"{c}_st" not in m:
            continue
        x, y = m[c], m[f"{c}_st"]
        if x.dtype.kind in "fi" or y.dtype.kind in "fi":
            x, y = pd.to_numeric(x, errors="coerce"), pd.to_numeric(y, errors="coerce")
            same = ((x - y).abs() < 1e-9) | (x.isna() & y.isna())
        else:
            same = (x.astype(str) == y.astype(str))
        assert same.all(), f"regenerated column {c} differs from graded_transfer_loss.csv"
        n_cols += 1
    z = dd[dd.perturbation == "none"]
    sz = stored[stored.perturbation == "none"]
    mz = z.merge(sz, on=["map", "target_campus", "system"], suffixes=("", "_st"), validate="one_to_one")
    assert len(mz) == len(z) == len(sz)
    for g in GATES + ["S"]:
        assert ((mz[g] - mz[f"{g}_st"]).abs() < 1e-9).all(), g
    # a = 1 equals script 66 draw by draw
    d66 = pd.read_csv(C.TABLES / "deranged_ranking_transfer.csv", dtype={"target_campus": str})
    a1 = dd[(dd.perturbation == "partial_permutation") & (dd.strength == 1.0)]
    mm = a1.merge(d66, left_on=["map", "target_campus", "system", "k", "draw"],
                  right_on=["map", "target_campus", "system", "k_deranged", "draw"],
                  how="left", suffixes=("", "_66"), validate="one_to_one")
    for g in GATES + ["S"]:
        assert ((mm[g] - mm[f"{g}_66"]).abs() < 1e-9).all(), f"a = 1 differs from script 66 in {g}"
    dd.to_csv(OUT_GRADED, index=False)
    meta = {"n_draws": int(len(dd)), "n_cells_compared": int(len(m)), "n_columns_compared": n_cols,
            "seconds": round(time.time() - t0, 1), "stored_checksum_md5": md5(C.TABLES / "graded_transfer_loss.csv")}
    json.dump(meta, open(OUT_GRADED.with_suffix(".meta.json"), "w"), indent=2)
    print(f"[78] regen73 reproduces graded_transfer_loss.csv: {meta}", flush=True)


# ==========================================================================
# stage forward: the peer arm of the historical forward test
# ==========================================================================
def trace_table(p: pd.DataFrame) -> pd.DataFrame:
    """trace_table of script 60 (copied: importing script 60 would load the
    fitting engine and reset the thread caps)."""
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


def stage_forward(args) -> None:
    assert_new(OUT_FORWARD)
    t0 = time.time()
    panel = pd.read_parquet(C.DATA_PROCESSED / "panel_quarter.parquet")
    univ = panel[C.COL_UNIV].astype(str).to_numpy()
    year = (panel["period_q"] // 4).to_numpy()
    campuses = sorted(np.unique(univ))
    # the trace construction equals that of script 45 on the full panel
    a, b = trace_table(panel), cc.trace_for(None)
    k = ["campus", "system"]
    a = a.assign(system=a.system.astype(str)).sort_values(k).reset_index(drop=True)
    b = b.assign(system=b.system.astype(str)).sort_values(k).reset_index(drop=True)
    assert a[k + ["n_events", "n_zero"]].equals(b[k + ["n_events", "n_zero"]])
    pdir = C.DATA_PROCESSED / "pred_pair_pre2017"
    pair_pred, files = {}, {}
    for x, y in __import__("itertools").combinations(campuses, 2):
        f = pdir / f"{x}__{y}.parquet"
        if f.exists():
            pair_pred[frozenset((x, y))] = pd.read_parquet(f)
            files[f.name] = md5(f)
        else:
            pair_pred[frozenset((x, y))] = pd.DataFrame(
                {c: pd.Series(dtype=t) for c, t in [("held_out", str), ("n_held_out", int),
                                                     ("university", str), ("building", str),
                                                     ("system", str), ("period_q", int),
                                                     ("y", np.int8), ("score", np.float32)]})
    lhb = pd.read_csv(C.TABLES / "local_history_baseline.csv", dtype={"campus": str})
    dlv = pd.read_csv(C.TABLES / "direct_local_validation.csv", dtype={"campus": str})
    systems = sorted(lhb.system.astype(str).unique())
    seed_keys = [(blk, c, d, s) for blk in (1, 2) for c in campuses for d in campuses for s in systems]
    arr = np.random.default_rng([SEED, 78, 3]).integers(0, 2**63 - 1, size=len(seed_keys))
    SEEDS = dict(zip(seed_keys, (int(s) for s in arr)))
    rows = []
    for c in campuses:
        tr_peer = trace_table(panel[(univ != c) & (year <= HIST_END)])
        dev = cc.dev_corpus(c, campuses, None, pair_pred, "double")
        assert (dev.university.astype(str) != c).all() and int((dev.period_q // 4).max()) <= HIST_END
        cert = cc.gates_for(dev, tr_peer, "R_quarter", True)
        for s, g in cert.items():
            r = lhb[(lhb.campus == c) & (lhb.system == s)]
            if len(r) == 0:          # the target holds no unit of the system: no pair
                continue
            assert len(r) == 1, (c, s)
            r = r.iloc[0]
            assert bool(r.verdict_peer) and abs(g["S"] - r.S_peer) < 1e-9, (c, s, g["S"], r.S_peer)
            for gt in GATES:
                assert g["scores"][gt] == r[f"peer_{gt}"], (c, s, gt)
            assert g["n_campuses"] == r.peer_n_contexts and g["n_pos"] == r.peer_n_pos
            Ps = []
            for blk in (1, 2):
                ev = pp.peer_evidence(dev, s, lambda d, s_, blk=blk, c=c:
                                      np.random.default_rng(SEEDS[(blk, c, d, s_)]))
                assert len(ev) == g["n_campuses"]
                yv = np.array([e["log_lift"] for e in ev]); vv = np.array([e["var_log_lift"] for e in ev])
                Ps.append(pp.random_effects(yv, vv, "REML")["P_lift_ge_2"])
            q = dlv[(dlv.campus == c) & (dlv.system == s)]
            rows.append({"campus": c, "system": s, **{gt: g["scores"][gt] for gt in GATES},
                         "S": g["S"], "n_campuses": g["n_campuses"], "n_pos": g["n_pos"],
                         "pooled_lift": g["pooled_lift"], "frac_2x": g["frac_2x"],
                         "top_band": g.get("top_band"), "rho": g.get("rho"),
                         "zero_prior_share": g["zero_prior_share"],
                         "P": Ps[0], "P_seed2": Ps[1],
                         "evaluable": bool(r.evaluable), "lift_eval": r.lift_eval_model,
                         "holds": r.holds_model,
                         "cold_start": (bool(q.iloc[0].all_verdict == "no local evaluation")
                                        if len(q) else None)})
        print(f"[78] forward: campus {c}, {len(cert)} pairs ({time.time() - t0:.0f} s)", flush=True)
    fw = pd.DataFrame(rows)
    n_ver = int(lhb.verdict_peer.sum())
    assert len(fw) == n_ver, (len(fw), n_ver)
    fw.to_csv(OUT_FORWARD, index=False)
    json.dump({"pred_pair_pre2017_md5": files, "seconds": round(time.time() - t0, 1),
               "n_pairs_with_verdict": int(len(fw))},
              open(OUT_FORWARD.with_suffix(".meta.json"), "w"), indent=2)
    print(f"[78] forward: {len(fw)} peer verdicts reproduce local_history_baseline.csv", flush=True)


# ==========================================================================
# stage search: new disruption types, post-protocol
# ==========================================================================
SEARCH_CELLS = (
    [("reversal_k", float(k), None) for k in (1, 2, 3)]
    + [("reversal_largest", 1.0, None), ("reversal_smallest", 1.0, None),
       ("permutation_largest", 1.0, None), ("mixture", 1.0, None)]
    + [(p, 1.0, q) for p in ("partial_reversal", "below_top_scramble", "top_band_inversion",
                             "building_subset") for q in (0.5, 1.0)]
)
SCODE = {"reversal_k": 11, "reversal_largest": 12, "reversal_smallest": 13,
         "permutation_largest": 14, "mixture": 15, "partial_reversal": 16,
         "below_top_scramble": 17, "top_band_inversion": 18, "building_subset": 19}
DETERMINISTIC = {"reversal_largest", "reversal_smallest"}
# the unperturbed cases and the cells of Table 3 of the manuscript (held-out maps)
TABLE3 = [("none", 0.0, 0.0), ("partial_permutation", 1.0, 0.25), ("partial_permutation", 1.0, 0.5),
          ("reversal", 1.0, 0.25), ("reversal", 1.0, 0.5),
          ("partial_permutation", 0.75, 0.5), ("partial_permutation", 0.5, 1.0)]


def _by_quarter(case, d):
    cell = case.cell
    pos, qs = cell.rows[d]
    starts, sizes = g73._groups(qs)
    return pos, qs, starts, sizes


def search_perturb(case, pert: str, strength: float, q, rng) -> tuple:
    """Returns (affected campuses, score, R)."""
    cell = case.cell
    n = len(cell.evaluable)
    pos_of = {d: int(cell.y[case.idx[d]].sum()) for d in cell.evaluable}
    score, R = cell.score.copy(), cell.R.copy()

    def assign(dst_pos, src_pos):
        score[dst_pos] = cell.score[src_pos]
        R[dst_pos] = cell.R[src_pos]

    if pert in ("reversal_k", "reversal_largest", "reversal_smallest", "permutation_largest", "mixture"):
        if pert == "reversal_k":
            idx = rng.choice(n, size=int(strength), replace=False)
            rev, perm = sorted(cell.evaluable[i] for i in idx), []
        elif pert == "reversal_largest":
            rev, perm = [max(cell.evaluable, key=lambda d: (pos_of[d], d))], []
        elif pert == "reversal_smallest":
            rev, perm = [min(cell.evaluable, key=lambda d: (pos_of[d], d))], []
        elif pert == "permutation_largest":
            rev, perm = [], [max(cell.evaluable, key=lambda d: (pos_of[d], d))]
        else:
            idx = rng.choice(n, size=1 + int(math.ceil(n / 4 - 1e-9)), replace=False)
            rev = [cell.evaluable[idx[0]]]
            perm = sorted(cell.evaluable[i] for i in idx[1:])
        if rev:
            s1, r1 = g73.perturb(case, rev, "reversal", 1.0, rng)
            for d in rev:
                score[case.idx[d]], R[case.idx[d]] = s1[case.idx[d]], r1[case.idx[d]]
        if perm:
            s2, r2 = g73.perturb(case, perm, "partial_permutation", 1.0, rng)
            for d in perm:
                score[case.idx[d]], R[case.idx[d]] = s2[case.idx[d]], r2[case.idx[d]]
        return sorted(rev + perm), score, R

    k = g73.k_for(q, n)
    idx = rng.choice(n, size=k, replace=False)
    picked = sorted(cell.evaluable[i] for i in idx)
    if pert == "building_subset":
        bld = np.full(len(cell.y), -1)
        for d in cell.evaluable:
            bld[case.idx[d]] = case.bld[d]
    for d in picked:
        pos, qs, starts, sizes = _by_quarter(case, d)
        sc = cell.score[pos]
        if pert == "building_subset":
            b = bld[pos]
            ub = np.unique(b)
            chosen = rng.choice(ub, size=int(math.ceil(len(ub) / 2)), replace=False)
            in_sel = np.isin(b, chosen)
        for st, sz in zip(starts, sizes):
            loc = np.arange(st, st + sz)
            o = loc[np.lexsort((rng.random(sz), sc[loc]))]      # ascending score, random ties
            if pert == "partial_reversal":
                sel = np.sort(rng.choice(sz, size=sz // 2, replace=False))
                part = o[sel]                                    # chosen units, ascending score
                assign(pos[part], pos[part[::-1]])
            elif pert == "below_top_scramble":
                cut = int(math.floor(0.8 * sz))
                part = o[:cut]
                assign(pos[part], pos[rng.permutation(part)])
            elif pert == "top_band_inversion":
                cut = int(math.floor(0.8 * sz))
                part = o[cut:]
                assign(pos[part], pos[part[::-1]])
            elif pert == "building_subset":
                part = loc[in_sel[loc]]
                assign(pos[part], pos[rng.permutation(part)])
            else:
                raise ValueError(pert)
    return picked, score, R


def evaluate_draw(case, pert, strength, q, block, j, picked, score, R) -> dict:
    """Record of one draw, with the quantities of script 73's draw()."""
    cell = case.cell
    frame = cell.frame.assign(score=score, **{RCOL: R})
    v = cc.gates_for(frame, cell.trace, RCOL, True)[cell.system]
    sc, S = v["scores"], v["S"]
    assert v["n_campuses"] == cell.base["n_campuses"] and v["n_pos"] == cell.base["n_pos"]
    rng_b = np.random.default_rng([SEED, 78, block, cell.map_i, cell.sys_i, SCODE[pert],
                                   int(round(100 * strength)), int(round(100 * (q or 0))), j, 7])
    P = g73.partially_pooled_P(case, score, picked, rng_b) if picked else case.P0
    own = {d: float(MET.lift_at_topk(cell.y[case.idx[d]], score[case.idx[d]], K)) for d in cell.evaluable}
    aff = [own[d] for d in picked]
    return {"map": cell.map_kind, "target_campus": cell.target, "system": cell.system,
            "n_evaluable": len(cell.evaluable), "perturbation": pert, "strength": strength,
            "q": q, "block": block, "draw": j, "k": len(picked),
            "affected_campuses": ";".join(picked),
            "share_pos_affected": round(sum(int(cell.y[case.idx[d]].sum()) for d in picked) / v["n_pos"], 4),
            "mean_own_lift_affected": float(np.mean(aff)) if aff else None,
            "mean_own_lift_all": float(np.mean(list(own.values()))),
            "share_campuses_ge_2": float(np.mean([x >= 2 for x in own.values()])),
            "pooled_lift": v["pooled_lift"], "pooled_lift_raw": float(MET.lift_at_topk(cell.y, score, K)),
            "frac_2x": v["frac_2x"], "top_band": v.get("top_band"), "rho": v.get("rho"),
            "n_pos": v["n_pos"], "P": P, **{g: sc[g] for g in GATES}, "S": round(float(S), 4)}


def stage_search(args) -> None:
    assert_new(OUT_SEARCH)
    t0 = time.time()
    setup_cases("held_out", check=False)
    tasks = []
    for key in g73.CASES:
        for (p, st, q) in SEARCH_CELLS:
            for blk in (1, 2):
                nd = 1 if p in DETERMINISTIC else args.search_draws
                tasks += [(key, p, st, q, blk, j) for j in range(nd)]
    if args.limit:
        tasks = tasks[:args.limit]
    recs = []
    tb = time.time()
    for i, (key, p, st, q, blk, j) in enumerate(tasks, 1):
        case = g73.CASES[key]
        cell = case.cell
        rng = np.random.default_rng([SEED, 78, blk, cell.map_i, cell.sys_i, SCODE[p],
                                     int(round(100 * st)), int(round(100 * (q or 0))), j])
        picked, score, R = search_perturb(case, p, st, q, rng)
        # every campus-quarter keeps its set of scores
        if i <= 200:
            f0 = cell.frame.assign(s=cell.score).sort_values(["university", "period_q", "s"]).s.to_numpy()
            f1 = cell.frame.assign(s=score).sort_values(["university", "period_q", "s"]).s.to_numpy()
            assert np.array_equal(f0, f1), (key, p)
        recs.append(evaluate_draw(case, p, st, q, blk, j, picked, score, R))
        if i % 2000 == 0:
            el = time.time() - tb
            print(f"[78] search {i}/{len(tasks)} ({el:.0f} s, eta {el / i * (len(tasks) - i):.0f} s)",
                  flush=True)
    dd = pd.DataFrame(recs)
    if args.limit:
        print(f"[78] probe: {len(tasks)} draws in {time.time() - tb:.1f} s")
        print(dd.groupby(["perturbation", "q"])[["S", "frac_2x", "top_band", "rho", "mean_own_lift_affected"]]
              .mean().to_string()); return
    dd.to_csv(OUT_SEARCH, index=False)
    json.dump({"n_draws": int(len(dd)), "seconds": round(time.time() - t0, 1),
               "draws_per_cell_and_block": args.search_draws},
              open(OUT_SEARCH.with_suffix(".meta.json"), "w"), indent=2)
    print(f"[78] search: {len(dd)} draws ({time.time() - t0:.0f} s)", flush=True)


# ==========================================================================
# stage analyze
# ==========================================================================
def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(c - h, 4), round(c + h, 4)]


def cluster_ci(flags: np.ndarray, case_id: np.ndarray, rng, B: int = 1000):
    """95% interval of the mean of flags with cases resampled (draws of one case
    are correlated)."""
    codes, inv = np.unique(case_id, return_inverse=True)
    s = np.bincount(inv, weights=flags.astype(float), minlength=len(codes))
    n = np.bincount(inv, minlength=len(codes)).astype(float)
    pick = rng.integers(0, len(codes), size=(B, len(codes)))
    est = s[pick].sum(axis=1) / n[pick].sum(axis=1)
    return [round(float(np.quantile(est, 0.025)), 4), round(float(np.quantile(est, 0.975)), 4)]


def outcome_block(units: pd.DataFrame, flags: pd.DataFrame, ok_col: str) -> dict:
    """Per rule: supported, false withholding of successes, detection of shortfalls."""
    out = {}
    ok = units[ok_col].astype(bool).to_numpy()
    for r in RULES:
        f = flags[r]
        if f.isna().any():
            out[r] = None
            continue
        sup = f.astype(bool).to_numpy()
        n_s, n_f = int(ok.sum()), int((~ok).sum())
        fw, det = int((~sup & ok).sum()), int((~sup & ~ok).sum())
        out[r] = {"supported": int(sup.sum()), "n": int(len(sup)),
                  "false_withholding": fw, "n_successes": n_s,
                  "false_withholding_share": round(fw / n_s, 4) if n_s else None,
                  "false_withholding_wilson": wilson(fw, n_s),
                  "detected": det, "n_shortfalls": n_f,
                  "detection_share": round(det / n_f, 4) if n_f else None,
                  "detection_wilson": wilson(det, n_f),
                  "supported_two_fold": int((sup & ok).sum()),
                  "precision_supported": round(float(ok[sup].mean()), 4) if sup.any() else None,
                  "withheld_shortfalls": units.loc[~sup & ~ok, "unit"].tolist()}
    return out


def sweep(units: pd.DataFrame, score: str, ok_col: str) -> pd.DataFrame:
    """Every attainable cutoff of a continuous score: support when score >= cutoff;
    a missing score is withheld."""
    x = pd.to_numeric(units[score], errors="coerce").to_numpy(float)
    ok = units[ok_col].astype(bool).to_numpy()
    vals = np.unique(x[~np.isnan(x)])
    cuts = np.concatenate([[-np.inf], vals, [np.inf]])
    rows = []
    for c in cuts:
        sup = np.where(np.isnan(x), False, x >= c)
        rows.append({"cutoff": float(c), "supported": int(sup.sum()),
                     "false_withholding": int((~sup & ok).sum()),
                     "detected": int((~sup & ~ok).sum())})
    return pd.DataFrame(rows)


def matched_points(sw: pd.DataFrame, fw_ref: int, det_ref: int, sup_ref: int | None) -> dict:
    a = sw[sw.false_withholding <= fw_ref].sort_values(["detected", "false_withholding"],
                                                       ascending=[False, True])
    b = sw[sw.detected >= det_ref].sort_values(["false_withholding", "detected"], ascending=[True, False])
    out = {"at_full_false_withholding": (a.iloc[0].to_dict() if len(a) else None),
           "at_full_detection": (b.iloc[0].to_dict() if len(b) else None)}
    if sup_ref is not None:
        c = sw.iloc[(sw.supported - sup_ref).abs().argsort()[:1]]
        out["at_full_coverage"] = c.iloc[0].to_dict()
    return out


def stage_analyze(args) -> None:
    assert_new(OUT_JSON, OUT_UNITS, OUT_DISR, OUT_MATCH, OUT_CURVE)
    t0 = time.time()
    rng = np.random.default_rng([SEED, 78, 9])
    inputs = {p.name: md5(p) for p in [
        C.TABLES / "deranged_ranking_transfer.csv", C.TABLES / "graded_transfer_loss.csv",
        C.TABLES / "fold_gate_verdicts.csv", C.TABLES / "partial_pooling_rule.csv",
        C.TABLES / "local_history_baseline.csv", C.TABLES / "direct_local_validation.csv",
        C.METRICS / "heldout_rule_rows.json", C.METRICS / "graded_transfer_loss.json",
        C.METRICS / "deranged_ranking_transfer.json", C.METRICS / "cert_corrected.json",
        OUT_GRADED, OUT_FORWARD, OUT_SEARCH]}

    # ---------------- held-out pairs ----------------
    fv = pd.read_csv(C.TABLES / "fold_gate_verdicts.csv", dtype={"campus": str})
    ppr = pd.read_csv(C.TABLES / "partial_pooling_rule.csv", dtype={"campus": str})
    ho = fv.merge(ppr[["campus", "system", "P_lift_ge_2", "accepted_p0.8"]], on=["campus", "system"],
                  validate="one_to_one")
    assert len(ho) == 141
    ho = ho.rename(columns={"P_lift_ge_2": "P"})
    ho["unit"] = ho.campus + ":" + ho.system
    ho = add_scores(ho)
    hf = apply_rules(ho)
    assert (hf.full == ho.certified).all() and (hf["mean"] == ho.certified_by_mean).all()
    assert (hf.count_trace == ho.simple_rule_prespecified).all(), "count + trace != count-based rule"
    assert (hf.partially_pooled.astype(bool) == ho["accepted_p0.8"]).all()
    he = ho[ho.heldout_evaluable].copy()
    he["ok"] = he.heldout_lift >= 2.0
    hef = hf.loc[he.index]
    assert len(he) == 95 and int((~he.ok).sum()) == 7
    heldout = outcome_block(he, hef, "ok")
    # reproduce Table 5 rows
    ref = json.load(open(C.METRICS / "heldout_rule_rows.json"))["rules"]
    for mine, theirs in [("full", "evidence_score"), ("mean", "plain_mean"),
                         ("count_trace", "count_based_rule_prespecified"),
                         ("transfer_fail", "transfer_alone_fail_withholds"),
                         ("transfer_caution", "transfer_alone_caution_or_fail_withholds")]:
        assert heldout[mine]["supported"] == ref[theirs]["supported"]
        assert heldout[mine]["detected"] == ref[theirs]["shortfalls_withheld"]
        assert heldout[mine]["false_withholding"] == ref[theirs]["two_fold_withheld"]
    coverage_141 = {r: (None if hf[r].isna().any() else int(hf[r].astype(bool).sum())) for r in RULES}

    # ---------------- forward pairs ----------------
    fw = pd.read_csv(OUT_FORWARD, dtype={"campus": str})
    lhb = pd.read_csv(C.TABLES / "local_history_baseline.csv", dtype={"campus": str})
    dlv = pd.read_csv(C.TABLES / "direct_local_validation.csv", dtype={"campus": str})
    ev = lhb[lhb.evaluable].merge(fw.drop(columns=["evaluable", "holds"]), on=["campus", "system"],
                                  how="left", validate="one_to_one")
    ev = ev.merge(dlv[["campus", "system", "all_verdict"]], on=["campus", "system"], how="left",
                  validate="one_to_one")
    ev["has_verdict"] = ev.S.notna()
    ev["unit"] = ev.campus + ":" + ev.system
    ev["ok"] = ev.holds_model.astype(bool)
    ev["cold"] = ev.all_verdict == "no local evaluation"
    assert len(ev) == 91 and int((~ev.ok).sum()) == 11 and int(ev.cold.sum()) == 31
    vv = add_scores(ev[ev.has_verdict].copy())
    ff = apply_rules(vv)
    ffull = pd.DataFrame(False, index=ev.index, columns=RULES)   # no score: withheld by every rule
    ffull.loc[vv.index] = ff.astype(bool)
    ffull["accept_all"] = True
    assert int(ffull.full.sum()) == 61 and int(ev.loc[ffull.full, "ok"].sum()) == 54
    forward = outcome_block(ev, ffull, "ok")
    forward_verdict_only = outcome_block(vv, ff.astype(bool), "ok")
    cold = outcome_block(ev[ev.cold], ffull[ev.cold], "ok")
    assert cold["full"]["supported"] == 22 and cold["full"]["supported_two_fold"] == 15
    P_mc = {"max_abs_dP_two_seeds": round(float((fw.P - fw.P_seed2).abs().max()), 4),
            "verdict_changes_at_0.8": int(((fw.P >= P0) != (fw.P_seed2 >= P0)).sum()),
            "n": int(len(fw))}

    # ---------------- disruption draws ----------------
    d66 = pd.read_csv(C.TABLES / "deranged_ranking_transfer.csv", dtype={"target_campus": str})
    d66 = add_scores(d66.assign(source="script66", perturbation="permutation_k",
                                strength=d66.k_deranged.astype(float), P=np.nan, P_available=False))
    f66 = apply_rules(d66)
    assert (f66.full == d66.supported).all()
    assert (f66.count_trace == d66.count_rule_supported).all()
    gr = pd.read_csv(OUT_GRADED, dtype={"target_campus": str})
    npos = {("held_out", r.campus, r.system): int(r.n_pos) for r in fv.itertuples()}
    for s_, v in json.load(open(C.METRICS / "cert_corrected.json"))["corrected"]["pooled"].items():
        npos[("pooled", "all", s_)] = int(v["n_pos"])
    gr["n_pos"] = [npos[(a, b, c)] for a, b, c in zip(gr["map"], gr.target_campus, gr.system)]
    gr = add_scores(gr.assign(source="script73"))
    fg = apply_rules(gr)
    assert (~fg.full == gr.withhold_evidence_gating).all()
    assert (~fg.transfer_fail == gr.withhold_transfer_only_fail).all()
    assert (~fg.transfer_caution == gr.withhold_transfer_only_fail_or_caution).all()
    assert (~fg.partially_pooled.astype(bool) == gr.withhold_partially_pooled).all()
    assert (~fg.pooled_lift == gr.withhold_pooled_lift_raw).all()
    assert (~fg.count_trace == gr.withhold_count_based).all()
    se = pd.read_csv(OUT_SEARCH, dtype={"target_campus": str})
    se = add_scores(se.assign(source="search"))
    fs = apply_rules(se)

    def cells(dd, flags, by, label):
        rows = []
        dd = dd.assign(case=dd["map"] + "/" + dd.target_campus.astype(str) + "/" + dd.system)
        for key, g in dd.groupby(by, dropna=False, sort=True):
            key = key if isinstance(key, tuple) else (key,)
            rec = {"source": label, **dict(zip(by, key)), "n_draws": int(len(g)),
                   "n_cases": int(g.case.nunique()),
                   "mean_own_lift_affected": (round(float(g.mean_own_lift_affected.mean()), 3)
                                              if "mean_own_lift_affected" in g and g.mean_own_lift_affected.notna().any()
                                              else None)}
            for r in RULES:
                f = flags.loc[g.index, r]
                if f.isna().any():
                    rec[f"withheld_{r}"] = None; rec[f"ci_{r}"] = None
                    continue
                w = ~f.astype(bool).to_numpy()
                rec[f"withheld_{r}"] = round(float(w.mean()), 4)
                rec[f"ci_{r}"] = cluster_ci(w, g.case.to_numpy(), rng)
            rows.append(rec)
        return rows

    # script 66 by share bin and at full derangement
    d66["bin"] = d66.share_deranged.map(dr._bin)
    d66.loc[d66.k_deranged == 0, "bin"] = "none"
    d66.loc[d66.k_deranged == d66.n_evaluable, "full_derangement"] = True
    disr = []
    disr += cells(d66, f66, ["map", "bin"], "permuted-score test (script 66), by share of campuses")
    fd = d66[d66.k_deranged == d66.n_evaluable]
    disr += cells(fd.assign(bin="all campuses"), f66.loc[fd.index], ["map", "bin"],
                  "permuted-score test (script 66), every campus")
    disr += cells(gr, fg, ["map", "perturbation", "strength", "q"], "graded test (script 73)")
    disr += cells(se.assign(blk=se.block), fs, ["map", "perturbation", "strength", "q", "blk"],
                  "search, post-protocol (by seed block)")
    disr += cells(se, fs, ["map", "perturbation", "strength", "q"], "search, post-protocol (both blocks)")
    rk = se[se.perturbation.isin(["reversal_k", "reversal_largest", "reversal_smallest",
                                  "permutation_largest"])]
    disr += cells(rk.assign(blk=rk.block), fs.loc[rk.index],
                  ["map", "perturbation", "strength", "n_evaluable", "blk"],
                  "search, post-protocol, by number of evaluable campuses (by seed block)")
    # the graded reversal and permutation of script 73 by number of evaluable campuses
    gk = gr[(gr["map"] == "held_out") & gr.perturbation.isin(["reversal", "partial_permutation"])
            & (gr.strength == 1.0)]
    disr += cells(gk, fg.loc[gk.index], ["map", "perturbation", "strength", "n_evaluable", "k"],
                  "graded test (script 73), full reversal or permutation by n and k")
    disr_df = pd.DataFrame(disr)

    # ---------------- matched operating points ----------------
    ev_sc = add_scores(ev.copy())   # forward pairs; scores missing when no verdict (withheld)
    ref_ho = heldout["full"]; ref_fw = forward["full"]
    cov_ho = coverage_141["full"]               # supported among the 141 held-out pairs
    fw_all = add_scores(fw.copy())              # all forward pairs with a peer verdict
    cov_fw = int(apply_rules(fw_all).full.sum())
    matched, curve = [], []
    gho = gr[gr["map"] == "held_out"]
    sho = se[se["map"] == "held_out"]

    def at_cut(units, sc, cut):
        x = pd.to_numeric(units[sc], errors="coerce").to_numpy(float)
        return np.where(np.isnan(x), False, x >= cut)

    def coverage_cut(pop, sc, target):
        """Cutoff whose number of supported units in pop is closest to target
        (ties: fewer supported).  Reads no outcome."""
        x = pd.to_numeric(pop[sc], errors="coerce").to_numpy(float)
        vals = np.unique(x[~np.isnan(x)])
        cuts = np.concatenate([[-np.inf], vals, [np.inf]])
        sup = np.array([int(np.where(np.isnan(x), False, x >= c).sum()) for c in cuts])
        d = np.abs(sup - target)
        best = np.flatnonzero(d == d.min())
        i = best[np.argmin(sup[best])]
        return float(cuts[i]), int(sup[i])

    g_none = gho[gho.perturbation == "none"]
    g_benign = gho[(gho.perturbation == "partial_permutation") & (gho.strength == 0.5) & (gho.q == 1.0)]
    BENIGN_REF = {"none": float((~fg.loc[g_none.index, "full"]).mean()),
                  "benign": float((~fg.loc[g_benign.index, "full"]).mean())}

    def benign_cut(sc):
        xn = pd.to_numeric(g_none[sc], errors="coerce").to_numpy(float)
        xb = pd.to_numeric(g_benign[sc], errors="coerce").to_numpy(float)
        best = -np.inf
        for c in np.unique(np.concatenate([xn[~np.isnan(xn)], xb[~np.isnan(xb)]])):
            wn = float(np.mean(np.where(np.isnan(xn), True, xn < c)))
            wb = float(np.mean(np.where(np.isnan(xb), True, xb < c)))
            if wn <= BENIGN_REF["none"] + 1e-12 and wb <= BENIGN_REF["benign"] + 1e-12:
                best = max(best, float(c))
        return best

    for rule, sc in SCORES.items():
        pts = []
        c, n = coverage_cut(ho, sc, cov_ho)
        pts.append(("held_out_coverage", c, f"{n}/141 (full {cov_ho}/141)"))
        c, n = coverage_cut(fw_all, sc, cov_fw)
        pts.append(("forward_coverage", c, f"{n}/{len(fw_all)} (full {cov_fw}/{len(fw_all)})"))
        # controlled cost: the highest cutoff that withholds no more of the
        # unperturbed cases and of the benign weakening (half of the units
        # permuted on every campus, lift about 2.75) than the full rule does
        c = benign_cut(sc)
        pts.append(("controlled_benign", c, f"benign {BENIGN_REF['benign']:.4f}, unperturbed {BENIGN_REF['none']:.4f}"))
        for unit_name, units, refb in (("held_out", he, ref_ho), ("forward", ev_sc, ref_fw)):
            sw = sweep(units, sc, "ok")
            for r in sw.itertuples():
                curve.append({"rule_score": rule, "score": sc, "units": unit_name, "cutoff": r.cutoff,
                              "supported": r.supported, "false_withholding": r.false_withholding,
                              "detected": r.detected})
            mp_ = matched_points(sw, refb["false_withholding"], refb["detected"], None)
            for how, pt in mp_.items():
                pts.append((f"{unit_name}_{how}_post_hoc", None if pt is None else float(pt["cutoff"]), ""))
        for how, cut, cov in pts:
            rec = {"rule_score": rule, "score": sc, "match": how, "cutoff": cut, "coverage": cov}
            if cut is None:
                matched.append(rec)
                continue
            rec["supported_of_141"] = int(at_cut(ho, sc, cut).sum())
            for nm, units in (("heldout", he), ("forward", ev_sc), ("coldstart", ev_sc[ev_sc.cold])):
                sup = at_cut(units, sc, cut)
                ok = units.ok.to_numpy(bool)
                rec[f"{nm}_false_withholding"] = f"{int((~sup & ok).sum())}/{int(ok.sum())}"
                rec[f"{nm}_detected"] = f"{int((~sup & ~ok).sum())}/{int((~ok).sum())}"
            for (p, st, q) in TABLE3:
                g = gho[(gho.perturbation == p) & (gho.strength == st) & (gho.q == q)]
                rec[f"withheld_{p}_{st:g}_{q:g}"] = round(float((~at_cut(g, sc, cut)).mean()), 4)
            for (p, st, q) in SEARCH_CELLS:
                g = sho[(sho.perturbation == p) & (sho.strength == st) &
                        ((sho.q == q) if q is not None else sho.q.isna())]
                rec[f"withheld_search_{p}_{st:g}_{'' if q is None else f'{q:g}'}"] = \
                    round(float((~at_cut(g, sc, cut)).mean()), 4)
            matched.append(rec)
    matched_df = pd.DataFrame(matched)
    curve_df = pd.DataFrame(curve)

    # ---------------- unit-type table ----------------
    urows = []
    for r in RULES:
        rec = {"rule": r, "label": RULE_LABEL[r], "supported_of_141": coverage_141[r]}
        for nm, blk in (("heldout", heldout), ("forward", forward), ("coldstart", cold)):
            b = blk[r]
            if b is None:
                continue
            rec[f"{nm}_supported"] = b["supported"]
            rec[f"{nm}_false_withholding"] = f"{b['false_withholding']}/{b['n_successes']}"
            rec[f"{nm}_detected"] = f"{b['detected']}/{b['n_shortfalls']}"
        for (p, st, q) in TABLE3:
            g = gho[(gho.perturbation == p) & (gho.strength == st) & (gho.q == q)]
            rec[f"withheld_{p}_{st:g}_{q:g}"] = round(float((~fg.loc[g.index, r].astype(bool)).mean()), 4)
        g = d66[(d66["map"] == "held_out") & (d66.k_deranged == d66.n_evaluable)]
        rec["withheld_permutation_all_campuses_66"] = round(float((~f66.loc[g.index, r].astype(bool)).mean()), 4) \
            if not f66.loc[g.index, r].isna().any() else None
        urows.append(rec)
    units_df = pd.DataFrame(urows)

    # ---------------- where the full rule and the simpler rules differ ----------------
    def differ(flags, idx):
        out = {}
        full = flags.loc[idx, "full"].astype(bool)
        for r in RULES:
            if r == "full" or flags.loc[idx, r].isna().any():
                continue
            o = flags.loc[idx, r].astype(bool)
            out[r] = {"full_withholds_rule_supports": int((~full & o).sum()),
                      "rule_withholds_full_supports": int((full & ~o).sum())}
        return out

    differences = {
        "held_out_141": differ(hf, ho.index),
        "forward_with_verdict": differ(ff, vv.index),
        "graded_draws_held_out": differ(fg, gho.index),
        "search_draws": differ(fs, se.index),
        "script66_draws_held_out": differ(f66, d66[d66["map"] == "held_out"].index),
    }
    mean_vs_full_ho = ho.loc[hf.full != hf["mean"], ["campus", "system"] + GATES].to_dict("records")

    # ---------------- search summary: boundaries ----------------
    sh = [x for x in disr if x["source"].startswith("search, post-protocol (by")]
    simpler = [r for r in RULES if r not in ("full", "accept_all") and not r.startswith(("drop_", "pass_"))]
    search_summary = []
    for (p, st, q) in SEARCH_CELLS:
        recs = [x for x in sh if x["perturbation"] == p and x["strength"] == st and
                ((x["q"] == q) if q is not None else pd.isna(x["q"]))]
        b = {int(x["blk"]): x for x in recs}
        both = [x for x in disr if x["source"] == "search, post-protocol (both blocks)" and
                x["perturbation"] == p and x["strength"] == st and
                ((x["q"] == q) if q is not None else pd.isna(x["q"]))][0]
        best_simple = max(simpler, key=lambda r: both[f"withheld_{r}"] or -1)
        search_summary.append({
            "perturbation": p, "strength": st, "q": q, "n_draws": both["n_draws"],
            "mean_own_lift_affected": both["mean_own_lift_affected"],
            "full_block1": b[1]["withheld_full"], "full_block2": b[2]["withheld_full"],
            "full_both": both["withheld_full"], "full_ci": both["ci_full"],
            **{f"{r}_both": both[f"withheld_{r}"] for r in simpler},
            **{f"{r}_block1": b[1][f"withheld_{r}"] for r in simpler},
            **{f"{r}_block2": b[2][f"withheld_{r}"] for r in simpler},
            "highest_simpler_rule": best_simple,
            "highest_simpler_withheld": both[f"withheld_{best_simple}"],
        })

    out = {
        "design": __doc__.split("Usage:")[0].strip(),
        "inputs_md5": inputs,
        "rules": RULE_LABEL,
        "reproduction": {
            "graded_draws": json.load(open(OUT_GRADED.with_suffix(".meta.json"))),
            "forward": json.load(open(OUT_FORWARD.with_suffix(".meta.json"))),
            "held_out_rules_equal_heldout_rule_rows_json": True,
            "count_trace_equals_count_based_rule": "asserted on the 141 pairs, every draw of scripts 66 and 73",
            "partially_pooled_P_forward_two_seeds": P_mc,
        },
        "held_out": {"n_pairs": 141, "n_evaluable": 95, "n_shortfalls": 7, "coverage_of_141": coverage_141,
                     "by_rule": heldout, "full_vs_mean_differ_on": mean_vs_full_ho},
        "forward": {"n_evaluable": 91, "n_shortfalls": 11, "n_without_verdict": int((~ev.has_verdict).sum()),
                    "note": "pairs without a peer verdict are withheld by every rule except accept_all",
                    "by_rule": forward, "with_verdict_only": forward_verdict_only},
        "cold_start": {"n": 31, "n_shortfalls": int((~ev[ev.cold].ok).sum()), "by_rule": cold},
        "differences_full_vs_rule": differences,
        "search_summary_post_protocol": search_summary,
        "seconds": round(time.time() - t0, 1),
    }
    json.dump(g73.jsonable(out), open(OUT_JSON, "w"), indent=2)
    units_df.to_csv(OUT_UNITS, index=False)
    dcols = [c for c in disr_df.columns if not c.startswith("ci_")]
    dd = disr_df[dcols].copy()
    for r in RULES:
        dd[f"ci_{r}"] = disr_df[f"ci_{r}"].map(lambda v: "" if v is None else f"{v[0]:.3f}-{v[1]:.3f}")
    dd.to_csv(OUT_DISR, index=False)
    matched_df.to_csv(OUT_MATCH, index=False)
    curve_df.to_csv(OUT_CURVE, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print(units_df.to_string(index=False))
    print(f"[78] analyze done ({time.time() - t0:.0f} s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["regen73", "forward", "search", "analyze"])
    ap.add_argument("--limit", type=int, default=0, help="probe: run only the first N draws, write nothing")
    ap.add_argument("--search-draws", type=int, default=20)
    args = ap.parse_args()
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    {"regen73": stage_regen73, "forward": stage_forward, "search": stage_search,
     "analyze": stage_analyze}[args.stage](args)


if __name__ == "__main__":
    main()
