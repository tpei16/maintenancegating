"""Held-out check of the decision rules, with the two transfer-only rules.

Reads the per-pair gate scores and held-out lifts of the 141 campus-system
pairs (results/tables/fold_gate_verdicts.csv, written by
scripts/56_fold_verdicts_and_simple_rule.py) and, over the 95 pairs evaluable on
the held-out campus, reports for each rule the pairs it supports, the share of
supported and not supported pairs reaching two-fold top-decile lift with Wilson
95% intervals, the shortfalls and two-fold pairs it withholds, and the median
held-out lift. Also reports the supported / not supported contrast of the
evidence score at a success cutoff of 1.75 instead of 2.0.

Rules: evidence score (S >= 2/3); plain mean of the five gate scores;
count-based rule set in advance; accept every system; transfer stability alone
with fail withholding support; transfer stability alone with caution or fail
withholding support. No model is fitted.

Output -> results/metrics/heldout_rule_rows.json
"""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "tables" / "fold_gate_verdicts.csv"
OUT = ROOT / "results" / "metrics" / "heldout_rule_rows.json"


def wilson(k, n, z=1.959964):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 1), round(100 * (c - h), 1), round(100 * (c + h), 1)]


def main():
    d = pd.read_csv(SRC)
    assert len(d) == 141, len(d)
    e = d[d.heldout_evaluable == True].copy()  # noqa: E712
    assert len(e) == 95, len(e)
    e["ok"] = e.heldout_lift >= 2.0
    rules = {
        "evidence_score": e.certified == True,  # noqa: E712
        "plain_mean": e.certified_by_mean == True,  # noqa: E712
        "count_based_rule_prespecified": e.simple_rule_prespecified == True,  # noqa: E712
        "accept_every_system": pd.Series(True, index=e.index),
        "transfer_alone_fail_withholds": e.transfer_stability > 0,
        "transfer_alone_caution_or_fail_withholds": e.transfer_stability >= 1,
    }
    out = {"source": str(SRC.relative_to(ROOT)), "n_pairs": int(len(d)),
           "n_evaluable": int(len(e)), "n_shortfalls": int((~e.ok).sum()),
           "n_two_fold": int(e.ok.sum()), "rules": {}}
    for name, sup in rules.items():
        s, n = e[sup], e[~sup]
        out["rules"][name] = {
            "supported": int(len(s)),
            "supported_two_fold": int(s.ok.sum()),
            "supported_share_wilson": wilson(int(s.ok.sum()), len(s)),
            "not_supported": int(len(n)),
            "not_supported_two_fold": int(n.ok.sum()),
            "not_supported_share_wilson": wilson(int(n.ok.sum()), len(n)),
            "shortfalls_withheld": int((~n.ok).sum()),
            "two_fold_withheld": int(n.ok.sum()),
            "median_lift_supported": round(float(s.heldout_lift.median()), 2),
            "median_lift_not_supported": (round(float(n.heldout_lift.median()), 2)
                                          if len(n) else None),
            "withheld_pairs": [f"{r.campus}:{r.system}:{r.heldout_lift:.3f}"
                               for r in n.itertuples()],
        }
    cut = {}
    s, n = e[rules["evidence_score"]], e[~rules["evidence_score"]]
    for t in (2.0, 1.75):
        a, b = int((s.heldout_lift >= t).sum()), int((n.heldout_lift >= t).sum())
        cut[str(t)] = {"supported": [a, len(s)], "not_supported": [b, len(n)],
                       "difference_points": round(100 * (a / len(s) - b / len(n)), 1)}
    out["success_cutoff_sensitivity"] = cut
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    for k, v in out["rules"].items():
        print(f"{k:42s} {v['supported']:3d} {v['supported_two_fold']}/{v['supported']} "
              f"{v['not_supported_two_fold']}/{v['not_supported']} "
              f"withheld {v['shortfalls_withheld']} / {v['two_fold_withheld']}")
    print(cut)


if __name__ == "__main__":
    main()
