"""Trace exact- and near-copy alerts to their known parents in the original generator."""
import argparse
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import payguard_revision_check as replay


def audit_seed(seed, generate):
    raw = generate(5600, seed)
    rows = replay.rolling_components(raw, seed)
    test = rows.loc[rows.fold.eq("test")].copy()
    test["score"] = replay.hybrid_score(test, .72)
    test["fixed_alert"] = test.score.ge(45)
    test["exact_review_alert"] = test.fixed_alert | test.match_kind.eq("exact")

    keys = ["supplier_id", "po_number", "invoice_amount"]
    pair_fields = keys + ["transaction_id", "payment_date", "anomaly_type"]
    copies = raw.loc[raw.anomaly_type.isin(["exact_duplicate", "near_duplicate"]), pair_fields]
    originals = raw.loc[raw.anomaly_type.eq("normal"), pair_fields]
    pairs = copies.merge(originals, on=keys, how="left", suffixes=("_copy", "_source"),
                         validate="many_to_one")
    if pairs.transaction_id_source.isna().any():
        raise ValueError(f"Missing source record in seed {seed}.")

    test_copies = test.loc[test.is_anomaly.eq(1) & test.anomaly_type.isin(
        ["exact_duplicate", "near_duplicate"])]
    matched = test_copies.merge(pairs, how="left", left_on="transaction_id",
                                right_on="transaction_id_copy", validate="one_to_one")
    day_difference = (pd.to_datetime(matched.payment_date_copy) -
                      pd.to_datetime(matched.payment_date_source)).dt.days
    matched["source_order"] = np.select(
        [day_difference.gt(0), day_difference.eq(0)],
        ["source earlier", "same day"], default="source later")
    matched["matched_record_is_source"] = matched.prior_id.eq(matched.transaction_id_source)
    case_fields = ["transaction_id", "anomaly_type", "transaction_id_source", "payment_date_copy",
                   "payment_date_source", "source_order", "match_kind", "prior_id",
                   "matched_record_is_source", "score", "fixed_alert", "exact_review_alert"]

    extra_normal = test.loc[test.is_anomaly.eq(0) & test.exact_review_alert & ~test.fixed_alert]
    extra = extra_normal.merge(pairs, how="left", left_on=["transaction_id", "prior_id"],
                               right_on=["transaction_id_source", "transaction_id_copy"],
                               validate="one_to_one")
    extra["matched_copy_of_this_payment"] = extra.transaction_id_source.notna()
    extra_fields = ["transaction_id", "prior_id", "payment_date", "payment_date_copy", "score",
                    "anomaly_type_copy", "matched_copy_of_this_payment"]
    return matched[case_fields].assign(seed=seed), extra[extra_fields].assign(seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 111)))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error("Use distinct nonnegative seeds.")
    root, target = args.repo.resolve(), args.out.resolve()
    if not (root / "payguard" / "data_generator.py").is_file():
        parser.error("Use --repo with the extracted PayGuard-AI source directory.")
    if target.exists():
        parser.error("Choose a new output folder.")
    sys.path.insert(0, str(root))
    from payguard.data_generator import generate_transactions
    cases, extra_alerts = [], []
    for seed in args.seeds:
        matched, extra = audit_seed(seed, generate_transactions)
        cases.append(matched)
        extra_alerts.append(extra)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        result = Path(temporary) / "results"
        result.mkdir()
        pd.concat(cases, ignore_index=True).to_csv(result / "test_duplicate_pairs.csv", index=False)
        pd.concat(extra_alerts, ignore_index=True).to_csv(result / "additional_false_alerts.csv", index=False)
        result.rename(target)
    print(f"Saved pair-level audit in {target}")


if __name__ == "__main__":
    main()
