"""Compare exposure-first and largest-payment-first investigation queues in PayGuard.

Run in the original PayGuard project folder:
    python payguard_exposure_ranking_check.py --repo . --out my_exposure_ranking

Inputs are the project's original generator and the saved chronological Benchmark A
predictions in my_multiseed_check (seeds 101 through 110). No detector is refitted.
Each held-out period forms one retrospective backlog of fixed-hybrid alerts. Both
policies may investigate the same number of payments in that backlog. The primary
budget is ten alerts per ledger. Five, twenty and the entire queue are also checked.
This investigation budget is separate from the screening study's 4% of all payments.

Exposure follows manuscript section 3.7.1. The full paid amount is attributed to a
duplicate candidate with a saved earlier-day match. Direct exposure is the larger
of this and any excess of paid over invoiced SMU. If both are zero, exposure is
paid SMU times the hybrid score divided by 100 times the scenario factor (0.25).
Two further top-ten comparisons omit or double this illustrative fallback.
The baseline sorts by the full payment in SMU. Ties use ascending transaction ID.

The outcome is calculated separately from both rankings using the generator's
planted labels: full paid SMU on a planted exact or near copy, positive excess
paid on a planted overpayment, zero credit for all other categories. Each planted
copy is credited once, even if its genuine source is dated later. A normal source
or a currency-mismatch alert earns no credit for this narrowly defined outcome.
This measures synthetic value represented in the selected payments. Actual losses,
recoveries, investigation effort and real-time intervention were not observed.

The primary and sensitivity summaries include a paired percentile bootstrap of
the mean SMU difference per ledger across the ten seeds (20,000 draws, seed 42).
"""

import argparse
from filecmp import cmp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd


SEEDS = tuple(range(101, 111))
CASES = (
    ("primary", 10, 0.25),
    ("budget_5", 5, 0.25),
    ("budget_20", 20, 0.25),
    ("all_alerts_check", None, 0.25),
    ("no_fallback", 10, 0.0),
    ("double_fallback", 10, 0.50),
)
PREDICTION_COLUMNS = [
    "transaction_id", "supplier_id", "payment_date", "fold", "match_kind", "prior_id",
    "fixed_hybrid_alert", "fixed_hybrid_ranking", "anomaly_type",
]
COPY_TYPES = ("exact_duplicate", "near_duplicate")
MONETARY_TYPES = (*COPY_TYPES, "overpayment")


def cents(smu):
    """Round an amount in common monetary units as in the paper, then store cents."""
    if not np.isfinite(smu.to_numpy(dtype=float)).all():
        raise ValueError("Missing or invalid amount. Check the ledger's currency mapping.")
    return smu.round(2).mul(100).round().astype("int64")


def load_period(path, ledger):
    """Require the saved test population and matching evidence from this exact seed."""
    scores = pd.read_csv(
        path, usecols=PREDICTION_COLUMNS, parse_dates=["payment_date"],
        dtype={"fixed_hybrid_alert": "boolean", "prior_id": "string"},
    ).set_index("transaction_id", verify_integrity=True).sort_index()
    start_day = ledger.payment_date.sort_values().iloc[int(0.8 * len(ledger))]
    test = ledger.loc[ledger.payment_date.ge(start_day)].sort_index()
    if not scores.index.equals(test.index) or not scores.fold.eq("test").all():
        raise ValueError(f"{path.name} does not contain this ledger's chronological test set.")
    for col in ["supplier_id", "payment_date", "anomaly_type"]:
        if not np.array_equal(scores[col].to_numpy(), test[col].to_numpy()):
            raise ValueError(f"{path.name} and the regenerated ledger disagree on {col}.")
    risk = scores.fixed_hybrid_ranking
    if (not risk.between(0, 100).all() or scores.fixed_hybrid_alert.isna().any()
            or not np.array_equal(scores.fixed_hybrid_alert.to_numpy(dtype=bool), risk.ge(45))):
        raise ValueError(f"{path.name} does not match the fixed hybrid alert rule.")
    matched = scores.match_kind.isin(["exact", "near"])
    if (not scores.match_kind.isin(["exact", "near", "none"]).all()
            or not np.array_equal(matched, scores.prior_id.notna())):
        raise ValueError(f"{path.name} contains inconsistent historical match indicators.")
    prior_ids = scores.loc[matched, "prior_id"]
    if not prior_ids.isin(ledger.index).all():
        raise ValueError(f"A historical partner in {path.name} is missing from the ledger.")
    previous = ledger.loc[prior_ids.tolist()]
    current = test.loc[matched]
    if (not (previous.payment_date.to_numpy() < current.payment_date.to_numpy()).all()
            or not np.array_equal(previous.supplier_id.to_numpy(), current.supplier_id.to_numpy())
            or not np.array_equal(previous.invoice_currency.to_numpy(), current.invoice_currency.to_numpy())):
        raise ValueError(f"{path.name} includes a match outside the eligible earlier-day history.")
    return scores, test


def descending_rank(values):
    # Callers use a unique index named transaction_id, also the secondary sort key.
    order = values.rename("value").to_frame().sort_values(
        ["value", "transaction_id"], ascending=[False, True]
    ).index
    return pd.Series(np.arange(1, len(order) + 1), index=order)


def planted_values(types, paid, invoiced):
    """Evaluation target in cents; never used for alert selection or ranking."""
    target = pd.Series(0, index=types.index, dtype="int64")
    copies = types.isin(COPY_TYPES)
    overpaid = types.eq("overpayment")
    target.loc[copies] = paid.loc[copies]
    target.loc[overpaid] = (paid.loc[overpaid] - invoiced.loc[overpaid]).clip(lower=0)
    return target


def evaluate_period(seed, scores, test, fx):
    paid = cents(test.paid_amount * test.payment_currency.map(fx))
    invoiced = cents(test.invoice_amount * test.invoice_currency.map(fx))
    if not paid.equals(cents(test.amount_usd)) or (paid < 0).any() or (invoiced < 0).any():
        raise ValueError(f"Payment amounts disagree with the common-currency ledger in seed {seed}.")
    alerts = scores.loc[scores.fixed_hybrid_alert, [
        "supplier_id", "payment_date", "match_kind", "prior_id", "fixed_hybrid_ranking"
    ]].copy()
    alerts["paid_smu"] = paid.loc[alerts.index] / 100
    alerts["invoice_smu"] = invoiced.loc[alerts.index] / 100
    excess = (paid.loc[alerts.index] - invoiced.loc[alerts.index]).clip(lower=0)
    candidate = paid.loc[alerts.index].where(alerts.match_kind.isin(["exact", "near"]), 0)
    direct = np.maximum(excess, candidate)
    alerts["largest_payment_rank"] = descending_rank(paid.loc[alerts.index])
    exposure_ranks = {}
    for factor in sorted({case[2] for case in CASES}):
        fallback = cents(alerts.paid_smu * (alerts.fixed_hybrid_ranking / 100) * factor)
        exposure = direct.where(direct.gt(0), fallback)
        exposure_ranks[factor] = descending_rank(exposure).reindex(alerts.index)
        if factor == 0.25:
            alerts["review_exposure_smu"] = exposure / 100
            alerts["exposure_rank"] = exposure_ranks[factor]

    # Rankings are now fixed. Join evaluation labels and count each selected row once.
    outcome = planted_values(test.anomaly_type, paid, invoiced)
    values = outcome.loc[alerts.index]
    alerts["anomaly_type"] = test.loc[alerts.index, "anomaly_type"]
    alerts["planted_value_smu"] = values / 100
    alerts.insert(0, "seed", seed)
    rows = []
    for case, budget, factor in CASES:
        k = len(alerts) if budget is None else min(budget, len(alerts))
        row = dict(
            comparison=case, seed=seed, scenario_factor=factor,
            requested_slots="all" if budget is None else str(budget),
            held_out_payments=len(test), eligible_alerts=len(alerts), reviewed_per_policy=k,
            available_in_test_cents=int(outcome.sum()), available_in_alerts_cents=int(values.sum()),
        )
        for policy, rank in [("exposure", exposure_ranks[factor]), ("largest", alerts.largest_payment_rank)]:
            selected = rank.le(k)
            if int(selected.sum()) != k:
                raise ValueError("The two review policies must use the specified number of slots.")
            labels = alerts.loc[selected, "anomaly_type"]
            row[f"{policy}_captured_cents"] = int(values.loc[selected].sum())
            row[f"{policy}_monetary_cases"] = int(labels.isin(MONETARY_TYPES).sum())
            row[f"{policy}_normal_reviews"] = int(labels.eq("normal").sum())
        row["difference_cents"] = row["exposure_captured_cents"] - row["largest_captured_cents"]
        if budget is None and not (
            row["exposure_captured_cents"] == row["largest_captured_cents"] == row["available_in_alerts_cents"]
        ):
            raise ValueError("Reviewing all alerts must capture the same value under both policies.")
        rows.append(row)
    return rows, alerts.sort_values("exposure_rank").reset_index()


def report_as_smu(table):
    table = table.copy()
    for name in table.filter(regex=r"_cents$").columns:
        table[name] = table[name] / 100
    return table.rename(columns=lambda s: s.replace("_cents", "_smu"))


def summarise(by_seed):
    samples = np.random.default_rng(42).integers(len(SEEDS), size=(20_000, len(SEEDS)))
    totals = []
    for case, group in by_seed.groupby("comparison", sort=False):
        group = group.sort_values("seed")
        if tuple(group.seed) != SEEDS:
            raise ValueError("Each comparison must contain one paired result for each Benchmark A ledger.")
        row = dict(comparison=case, requested_slots_per_ledger=group.requested_slots.iloc[0],
                   scenario_factor=group.scenario_factor.iloc[0], ledgers=len(group))
        for name in ["held_out_payments", "eligible_alerts", "reviewed_per_policy",
                     "available_in_test_cents", "available_in_alerts_cents",
                     "exposure_captured_cents", "largest_captured_cents", "difference_cents",
                     "exposure_monetary_cases", "largest_monetary_cases",
                     "exposure_normal_reviews", "largest_normal_reviews"]:
            row[name] = int(group[name].sum())
        available = row["available_in_alerts_cents"]
        for policy in ("exposure", "largest"):
            row[f"{policy}_pct_of_available_alert_value"] = (
                100 * row[f"{policy}_captured_cents"] / available if available else np.nan
            )
        differences = group.difference_cents.to_numpy()
        means = differences[samples].mean(axis=1) / 100
        low, high = np.quantile(means, [0.025, 0.975])
        row.update(
            mean_difference_per_ledger_smu=differences.mean() / 100,
            paired_bootstrap_95_low_smu=low, paired_bootstrap_95_high_smu=high,
            ledgers_exposure_ahead=int((differences > 0).sum()),
            ledgers_tied=int((differences == 0).sum()),
        )
        totals.append(row)
    return report_as_smu(pd.DataFrame(totals))


def save_tables(out, tables):
    """Publish a complete run together. An identical repeat can reuse its output."""
    out = out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "results"
        stage.mkdir()
        for name, table in tables.items():
            table.to_csv(stage / name, index=False, float_format="%.2f", lineterminator="\n")
        try:
            stage.rename(out)
        except OSError:
            if not out.is_dir():
                raise
            if not all((out / name).is_file() and cmp(stage / name, out / name, shallow=False)
                       for name in tables):
                raise ValueError(f"{out} contains different files. Choose a new --out folder.") from None


def main():
    parser = argparse.ArgumentParser(description="Compare two rankings within saved Benchmark A alerts.")
    parser.add_argument("--repo", type=Path, default=Path("."), help="Original PayGuard project folder")
    parser.add_argument("--predictions", type=Path, help="Default: my_multiseed_check inside --repo")
    parser.add_argument("--out", type=Path, required=True, help="Results folder")
    args = parser.parse_args()
    root = args.repo.resolve()
    folder = args.predictions or root / "my_multiseed_check"
    if not (root / "payguard" / "data_generator.py").is_file():
        parser.error(f"Set --repo to the project folder containing payguard/data_generator.py: {root}")
    files = {seed: folder / f"test_predictions_{seed}.csv" for seed in SEEDS}
    missing = [path.name for path in files.values() if not path.is_file()]
    if missing:
        parser.error(f"Missing {', '.join(missing)} in {folder}. Set --predictions to your Benchmark A output folder.")
    sys.path.insert(0, str(root))
    from payguard.data_generator import FX_TO_USD, generate_transactions

    details, audit = [], []
    for seed, path in files.items():
        ledger = generate_transactions(5600, seed=seed).set_index("transaction_id", verify_integrity=True)
        ledger["payment_date"] = pd.to_datetime(ledger.payment_date)
        if len(ledger) != 5600:
            raise ValueError(f"Expected 5,600 ledger rows for seed {seed}.")
        scores, test = load_period(path, ledger)
        rows, alerts = evaluate_period(seed, scores, test, FX_TO_USD)
        details.extend(rows)
        audit.append(alerts)
    by_seed = pd.DataFrame(details)
    summary = summarise(by_seed)
    save_tables(args.out, {
        "ranking_summary.csv": summary,
        "ranking_by_seed.csv": report_as_smu(by_seed),
        "alert_rankings.csv": pd.concat(audit, ignore_index=True),
    })
    primary = summary.loc[summary.comparison.eq("primary")].iloc[0]
    print(f"Top 10 per ledger: {primary.reviewed_per_policy} reviews per policy across {primary.ledgers} ledgers.")
    print(f"Planted value in reviewed alerts (SMU): exposure {primary.exposure_captured_smu:,.2f}, "
          f"largest payment {primary.largest_captured_smu:,.2f}.")
    print(f"Results: {args.out.resolve() / 'ranking_summary.csv'}")


if __name__ == "__main__":
    main()
