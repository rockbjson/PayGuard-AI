"""Replay the public PayGuard benchmark without modifying its inputs or outputs.

Run from a PayGuard-AI checkout:
    python payguard_revision_check.py --repo . --out revision_check
The default uses the published CSV. Other seeds use the original data generator.
"""
import argparse
import json
import platform
import subprocess
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import binomtest, t
from sklearn.metrics import average_precision_score, roc_auc_score


def published_audit(root):
    data = pd.read_csv(root / "data/synthetic_payments.csv")
    held = pd.read_csv(root / "analysis/held_out_scores.csv")
    keys = ["supplier_id", "po_number", "invoice_amount"]
    children = data[data.anomaly_type.isin(["exact_duplicate", "near_duplicate"])]
    originals = data[data.anomaly_type.eq("normal")]
    pairs = children.merge(originals, on=keys, suffixes=("_copy", "_source"),
                           how="left", validate="many_to_one")
    if pairs.transaction_id_source.isna().any():
        raise ValueError("Expected a unique original for each planted duplicate in this release.")
    held_ids = set(held.transaction_id)
    pairs["copy_in_test"] = pairs.transaction_id_copy.isin(held_ids)
    pairs["source_in_test"] = pairs.transaction_id_source.isin(held_ids)
    pairs["payment_order"] = np.select(
        [pairs.payment_date_copy.lt(pairs.payment_date_source),
         pairs.payment_date_copy.eq(pairs.payment_date_source)], ["earlier", "same_day"], default="later")
    false_alerts = held[held.alert & held.is_anomaly.eq(0)].copy()
    false_alerts["is_linked_original"] = false_alerts.transaction_id.isin(pairs.transaction_id_source)
    print(f"Published holdout: {len(held)} payments, {held.is_anomaly.sum()} planted anomalies.")
    print(f"{false_alerts.is_linked_original.sum()} of {len(false_alerts)} false alerts link to genuine originals.")
    print(f"{(pairs.copy_in_test != pairs.source_in_test).sum()} of {len(pairs)} pairs cross the random split.")
    print(held.groupby("anomaly_type").alert.agg(["sum", "count"]).to_string())
    print(pairs.groupby(["anomaly_type_copy", "payment_order"]).size().to_string())
    return data, pairs, false_alerts


def history_matches(data):
    # Only payments completed before the current payment day enter the reference.
    # The file has dates without times, so a same-day match is unavailable.
    exact_index = {}
    near_index = defaultdict(list)
    matches = {}
    for _, today in data.groupby("payment_date", sort=True):
        waiting = []
        for row in today.itertuples():
            number = re.sub("[^A-Z0-9]", "", str(row.invoice_number).upper())
            group = (row.supplier_id, row.invoice_currency)
            amount = float(row.invoice_amount)
            key = (*group, number, round(amount, 2))
            invoice_day = row.invoice_date
            partner = exact_index.get(key)
            kind = "exact" if partner is not None else "none"
            if partner is None:
                for prior_id, prior_number, prior_amount, prior_day in reversed(near_index[group]):
                    if number == prior_number or abs((invoice_day - prior_day).days) > 60:
                        continue
                    if abs(amount - prior_amount) / max(abs(amount), abs(prior_amount), 1.0) > .01:
                        continue
                    if SequenceMatcher(None, number, prior_number).ratio() >= .90:
                        partner, kind = prior_id, "near"
                        break
            matches[row.Index] = (kind, partner)
            waiting.append((key, group, (row.transaction_id, number, amount, invoice_day)))
        for key, group, record in waiting:
            exact_index.setdefault(key, record[0])
            near_index[group].append(record)
    return pd.DataFrame.from_dict(matches, orient="index", columns=["match_kind", "prior_id"]).reindex(data.index)


def rolling_components(data, seed):
    from payguard.detector import (
        DuplicateEvidence, RULE_SCORE_CAP, RULE_WEIGHTS, _calculate_rule_flags,
        fit_anomaly_detector, score_with_fitted_detector,
    )
    data = data.copy()
    for col in ("payment_date", "invoice_date"):
        data[col] = pd.to_datetime(data[col])
    data = data.sort_values(["payment_date", "transaction_id"]).reset_index(drop=True)
    dates = data.payment_date
    validation_day = dates.iloc[int(len(data) * .6)]
    test_day = dates.iloc[int(len(data) * .8)]
    fold = np.select([dates.lt(validation_day), dates.lt(test_day)], ["train", "validation"], default="test")
    # Pair IDs and planted labels are never inputs to matching, scaling or forest fitting.
    match = history_matches(data)
    duplicate = match.match_kind.ne("none")
    flags = _calculate_rule_flags(data, DuplicateEvidence(flagged=duplicate, candidate=duplicate))
    rule_score = flags.mul(pd.Series(RULE_WEIGHTS), axis="columns").sum(axis=1).clip(upper=RULE_SCORE_CAP)
    fitted = fit_anomaly_detector(data.loc[fold == "train"], random_state=seed)
    scored = data[["transaction_id", "supplier_id", "payment_date", "anomaly_type", "is_anomaly"]].join(match)
    scored["fold"] = fold
    scored["rule"] = rule_score
    scored["forest"] = score_with_fitted_detector(data, fitted)
    return scored


def hybrid_score(rows, weight):
    # Match the original order of operations: round the combined score before thresholding.
    return (weight * rows.rule + (1.0 - weight) * rows.forest).round(1)


def threshold_grid(rows):
    rows_out = []
    for weight in sorted(set(np.round(np.arange(11) / 10, 2)) | {.72}):
        scores = hybrid_score(rows, weight).to_numpy()
        labels = rows.is_anomaly.to_numpy(dtype=bool)
        for exact_review in [False, True]:
            gate = rows.match_kind.eq("exact").to_numpy() if exact_review else np.zeros(len(rows), dtype=bool)
            for threshold in range(102):
                prediction = (scores >= threshold) | gate
                tp = int(np.sum(prediction & labels))
                alerts = int(prediction.sum())
                rows_out.append(dict(weight=weight, threshold=threshold, exact_review=exact_review, alerts=alerts, fp=alerts-tp,
                                     fpr=(alerts-tp)/max((~labels).sum(), 1),
                                     rate=alerts/len(rows), tp=tp, precision=tp/alerts if alerts else 0,
                                     recall=tp/max(labels.sum(), 1)))
    return pd.DataFrame(rows_out)


def choose_settings(grid, budget):
    feasible = grid[grid.rate <= budget].copy()
    if feasible.empty:
        raise ValueError("Exact matches alone exceed the validation capacity. Report the excess or predefine a different policy.")
    feasible["distance_from_prototype"] = (feasible.weight - .72).abs()
    # Highest recall within capacity, then best precision, then closest to the legacy weight,
    # then smallest threshold and weight. Threshold 101 permits an empty queue.
    return feasible.sort_values(["tp", "precision", "distance_from_prototype", "threshold", "weight"],
                                ascending=[False, False, True, True, True]).iloc[0]


def evaluate(test, name, weight, threshold, exact_review, budget):
    score = hybrid_score(test, weight)
    trigger = score.ge(threshold)
    ranking = score
    if exact_review:
        exact = test.match_kind.eq("exact")
        trigger = trigger | exact
        # Lexicographic order: exact matches first, then score within each tier.
        ranking = score + 101 * exact.astype(int)
    truth = test.is_anomaly.eq(1)
    tp = int((trigger & truth).sum())
    fp = int((trigger & ~truth).sum())
    k = max(1, int(np.floor(budget * len(test))))
    rank_table = pd.DataFrame({"rank_value": ranking, "id": test.transaction_id, "truth": truth})
    at_k = rank_table.sort_values(["rank_value", "id"], ascending=[False, True]).iloc[:k]
    summary = dict(policy=name, weight=weight, threshold=threshold, n=len(test), positives=int(truth.sum()),
                   tp=tp, fp=fp, fn=int((~trigger & truth).sum()), tn=int((~trigger & ~truth).sum()),
                   precision=tp/max(tp+fp, 1), recall=tp/max(truth.sum(), 1),
                   f1=2*tp/max(2*tp+fp+int((~trigger & truth).sum()),1),
                   false_positive_rate=fp/max((~truth).sum(), 1), alerts_per_1000=trigger.mean()*1000,
                   average_precision=average_precision_score(truth, ranking),
                   roc_auc=roc_auc_score(truth, ranking), budget_k=k,
                   tp_at_k=int(at_k.truth.sum()), precision_at_k=at_k.truth.mean())
    counts = test.assign(alert=trigger).groupby("anomaly_type").alert.agg(["sum", "count"]).reset_index()
    counts.insert(0, "policy", name)
    return summary, counts, trigger, ranking


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True, help="A new output directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--budget", type=float, default=.04, help="Validation capacity and fixed-K test fraction.")
    args = parser.parse_args()
    if not 0 < args.budget < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Enter a budget between 0 and 1 and unique seeds.")
    root = args.repo.resolve()
    sys.path.insert(0, str(root))
    from payguard.data_generator import generate_transactions
    data, pairs, false_alerts = published_audit(root)
    # Preserve published files and previous runs.
    args.out.mkdir(parents=True, exist_ok=False)
    pairs.to_csv(args.out / "published_pairs.csv", index=False)
    false_alerts.to_csv(args.out / "published_false_alerts.csv", index=False)
    summaries, category_counts = [], []
    commit = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if (root / ".git").exists() else "archive"
    runtime = dict(commit=commit, seeds=args.seeds, budget=args.budget, python=platform.python_version(),
                   numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__, scipy=scipy.__version__)
    (args.out / "run_settings.json").write_text(json.dumps(runtime, indent=2))
    for seed in args.seeds:
        raw = data if seed == 42 else generate_transactions(5600, seed=seed)
        rows = rolling_components(raw, seed)
        validation = rows[rows.fold.eq("validation")]
        test = rows[rows.fold.eq("test")].copy()
        grid = threshold_grid(validation)
        grid.to_csv(args.out / f"validation_grid_{seed}.csv", index=False)
        ungated = grid[~grid.exact_review]
        gated = grid[grid.exact_review]
        best = choose_settings(ungated, args.budget)
        gated_best = choose_settings(gated, args.budget)
        rules = choose_settings(ungated[ungated.weight.eq(1)], args.budget)
        gated_rules = choose_settings(gated[gated.weight.eq(1)], args.budget)
        forest = choose_settings(ungated[ungated.weight.eq(0)], args.budget)
        settings = [
            ("rules", 1., rules.threshold, False), ("forest", 0., forest.threshold, False),
            ("fixed_hybrid", .72, 45., False), ("fixed_hybrid_exact_review", .72, 45., True),
            ("rules_exact_review", 1., gated_rules.threshold, True),
            ("validation_selected", best.weight, best.threshold, False),
            ("validation_selected_exact_review", gated_best.weight, gated_best.threshold, True),
        ]
        for name, weight, threshold, exact_review in settings:
            summary, counts, trigger, ranking = evaluate(test, name, weight, threshold, exact_review, args.budget)
            summary.update(seed=seed, n_train=int(rows.fold.eq("train").sum()), n_validation=len(validation),
                           test_starts=test.payment_date.min().date().isoformat())
            summaries.append(summary)
            category_counts.append(counts.assign(seed=seed))
            test[name + "_alert"] = trigger
            test[name + "_ranking"] = ranking
        test.to_csv(args.out / f"test_predictions_{seed}.csv", index=False)
    pd.concat(category_counts, ignore_index=True).to_csv(args.out / "category_counts.csv", index=False)
    results = pd.DataFrame(summaries)
    results.to_csv(args.out / "metrics.csv", index=False)
    # Seed 42 has previously been inspected. Summarise only independent regenerations here.
    new = results[results.seed.ne(42)]
    if new.seed.nunique() >= 2:
        estimates = []
        differences = []
        for metric in ("average_precision", "roc_auc", "precision_at_k", "tp_at_k", "recall", "false_positive_rate"):
            wide = new.pivot(index="seed", columns="policy", values=metric)
            for policy in wide:
                values = wide[policy]
                margin = t.ppf(.975, len(values)-1) * values.sem()
                estimates.append(dict(metric=metric, policy=policy, n_seeds=len(values), mean=values.mean(),
                                      sd=values.std(), mean_ci_low=values.mean()-margin, mean_ci_high=values.mean()+margin))
            for left, right in [("fixed_hybrid", "rules"), ("validation_selected", "rules"),
                                ("validation_selected_exact_review", "rules_exact_review")]:
                delta = wide[left]-wide[right]
                margin = t.ppf(.975, len(delta)-1) * delta.sem()
                retained = delta[delta.ne(0)]
                p_sign = binomtest(int(retained.gt(0).sum()), len(retained)).pvalue if len(retained) else np.nan
                differences.append(dict(metric=metric, left=left, right=right, n_seeds=len(delta),
                                        mean_difference=delta.mean(), mean_ci_low=delta.mean()-margin,
                                        mean_ci_high=delta.mean()+margin, n_nonzero=len(retained),
                                        two_sided_sign_test_p=p_sign))
        pd.DataFrame(estimates).to_csv(args.out / "seed_summary.csv", index=False)
        pd.DataFrame(differences).to_csv(args.out / "paired_seed_differences.csv", index=False)
    print(results[["seed", "policy", "weight", "threshold", "tp", "fp", "budget_k", "tp_at_k"]].to_string(index=False))
    print(f"Saved CSV outputs in {args.out.resolve()}")


if __name__ == "__main__":
    main()
