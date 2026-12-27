"""Compare payment schedules under the existing terms in a synthetic PayGuard ledger.

Run from the project folder with Python, pandas and NumPy installed:
    python payguard_payment_timing_check.py --repo . --out my_payment_timing_check

Reads only transaction ID, dates, payment terms and the recorded amount in common
monetary units. All recorded outflows are included. The recorded date is the
reference for retiming each outflow. The due date is invoice date plus the
recorded number of calendar days. The timing comparison assumes those stated
terms apply and assumes each alternative schedule is feasible.

The annual financing rate of 9% is the centre of the manuscript's scenario.
Annualised, simple charges on overdue balances of 0%, 9% and 18% are sensitivity
settings (zero, once and twice the financing rate). They are not fee estimates.
The margin at each setting is relative to recorded timing, before discounts and
other costs. A positive margin is the most additional cost the policy could
absorb before losing its advantage. Actual discounts and fees are unobserved.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd


FINANCING_RATE = 0.09
LATE_RATES = (0.00, 0.09, 0.18)
LEDGER_PATH = "data/synthetic_payments.csv"
COLUMNS = ["transaction_id", "invoice_date", "payment_date", "payment_terms_days", "amount_usd"]


def read_ledger(project):
    if project.is_dir():
        return pd.read_csv(project / LEDGER_PATH, usecols=COLUMNS)

    with ZipFile(project) as archive:
        # Both a local ZIP and a GitHub archive with a project prefix are supported.
        matches = [
            name for name in archive.namelist()
            if name == LEDGER_PATH or name.endswith("/" + LEDGER_PATH)
        ]
        if len(matches) != 1:
            raise ValueError(f"Expected one {LEDGER_PATH} in the ZIP, found {len(matches)}.")
        with archive.open(matches[0]) as stream:
            return pd.read_csv(stream, usecols=COLUMNS)


def compare_schedules(ledger):
    if ledger.empty or ledger.isna().any().any():
        raise ValueError("The five required ledger columns must contain complete records.")
    if ledger["transaction_id"].duplicated().any():
        raise ValueError("Repeated transaction IDs would double-count outflows.")
    amount = pd.to_numeric(ledger["amount_usd"], errors="raise").to_numpy(dtype=float)
    terms = pd.to_numeric(ledger["payment_terms_days"], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(amount).all() or (amount < 0).any() or amount.sum() <= 0:
        raise ValueError("Payment amounts must be finite, nonnegative and positive in total.")
    if not np.isfinite(terms).all() or (terms < 0).any() or (terms != np.floor(terms)).any():
        raise ValueError("Payment terms must be nonnegative whole days.")
    terms = terms.astype(int)
    invoice_date = pd.to_datetime(ledger["invoice_date"], errors="raise").dt.normalize()
    payment_date = pd.to_datetime(ledger["payment_date"], errors="raise").dt.normalize()
    if invoice_date.isna().any() or payment_date.isna().any():
        raise ValueError("Each outflow must have an invoice date and a payment date.")
    recorded = (payment_date - invoice_date).dt.days.to_numpy()
    original_late_days = np.maximum(recorded - terms, 0)
    # One observation period for all policies, including those that move payments.
    years = ((payment_date.max() - payment_date.min()).days + 1) / 365.25
    amount_sum = amount.sum()
    spare_days = np.maximum(terms - recorded, 0)
    schedules = {
        "recorded_payment_dates": recorded,
        "pay_on_contractual_due_date": terms,
        "delay_up_to_30_days_within_terms": recorded + np.minimum(spare_days, 30),
    }
    for extension in (10, 20, 30):
        schedules[f"delay_every_payment_{extension}_days"] = recorded + extension

    rows = []
    for name, proposed in schedules.items():
        late_days = np.maximum(proposed - terms, 0)
        change_in_smu_days = np.dot(amount, proposed - recorded)
        added_overdue_smu_days = np.dot(amount, late_days - original_late_days)
        financing = FINANCING_RATE * change_in_smu_days / (365 * years)
        overdue_balance = added_overdue_smu_days / (365 * years)
        row = {
            "schedule": name,
            "payments": len(ledger),
            "annualised_recorded_outflow_smu": amount_sum / years,
            "spend_weighted_change_in_payment_days": change_in_smu_days / amount_sum,
            "payments_after_due_date": np.count_nonzero(late_days),
            "newly_late_payments_vs_recorded": np.count_nonzero((original_late_days == 0) & (late_days > 0)),
            "formerly_late_payments_now_on_time": np.count_nonzero((original_late_days > 0) & (late_days == 0)),
            "annualised_change_in_overdue_smu_days": added_overdue_smu_days / years,
        }
        for late_rate in LATE_RATES:
            rate_pct = round(100 * late_rate)
            row[f"annual_margin_before_discounts_at_{rate_pct}pct_late_rate_smu"] = financing - late_rate * overdue_balance
        # For a policy adding overdue exposure, this is the rate at which its
        # financing benefit is entirely offset, assuming no incremental discounts.
        row["break_even_annual_late_rate_pct_before_discounts"] = (
            100 * financing / overdue_balance if overdue_balance > 0 else np.nan
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."), help="Project folder or project ZIP")
    parser.add_argument("--out", type=Path, required=True, help="Output folder")
    args = parser.parse_args()
    table = compare_schedules(read_ledger(args.repo))
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out / "timing_baselines.csv"
    with TemporaryDirectory(dir=args.out) as temp_dir:
        staged = Path(temp_dir) / target.name
        table.to_csv(staged, index=False, float_format="%.8f")
        staged.replace(target)
    print(f"Wrote {len(table)} schedules for {table.at[0, 'payments']} payments to {target}")


if __name__ == "__main__":
    main()
