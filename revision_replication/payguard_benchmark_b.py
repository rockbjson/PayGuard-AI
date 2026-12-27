"""Run the version 1 PayGuard synthetic stress test from benchmark_b_protocol.txt.

Keep payguard_revision_check.py beside this script. The --repo argument points
to the published PayGuard source. Results go into a new --out directory.
"""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest, t
import sklearn
from sklearn.linear_model import LogisticRegression

import payguard_revision_check as replay

REVISION = "7f06cb0160839e9ac0801da2bfb67e5a04dcfcca"
NEW_TYPES = ("unauthorised_large", "unauthorised_early")
CONTINUOUS = ["log_amount", "paid_to_invoice", "invoice_to_po", "days_to_pay", "terms_deviation"]


def vary_near_numbers(raw, truth, rng):
    """Record known source–copy IDs for evaluation and introduce three invoice edits."""
    normal = raw[raw.anomaly_type.eq("normal")].set_index("po_number", verify_integrity=True)
    for i, row in raw[raw.anomaly_type.isin(("near_duplicate", "exact_duplicate"))].iterrows():
        source = normal.loc[row.po_number]
        truth.at[i, "source_id"] = source.transaction_id
        if row.anomaly_type == "exact_duplicate":
            continue
        number = re.sub("[^A-Z0-9]", "", source.invoice_number.upper())
        kind = str(rng.choice(["deletion", "substitution", "transposition"]))
        j = int(rng.integers(1, len(number) - 1))
        if kind == "deletion":
            edited = number[:j] + number[j+1:]
        elif kind == "substitution":
            substitute = "X" if number[j] != "X" else "Z"
            edited = number[:j] + substitute + number[j+1:]
        else:
            valid = [k for k in range(1, len(number)-1) if number[k] != number[k+1]]
            j = int(rng.choice(valid))
            edited = number[:j] + number[j+1] + number[j] + number[j+2:]
        raw.at[i, "invoice_number"] = edited
        truth.at[i, "scenario"] = "near_" + kind


def add_instalments(raw, truth, eligible, rng, n_pairs=28):
    """Transform two genuine rows into two authorised payments on the same invoice."""
    fields = ["supplier_id", "supplier_category", "invoice_number", "po_number", "po_amount",
              "invoice_amount", "invoice_currency", "payment_currency", "invoice_date",
              "payment_terms_days", "bank_account", "bank_changed_recently"]
    dates = raw.payment_date
    made = 0
    for first in rng.permutation(np.flatnonzero(eligible)):
        if not eligible.at[first]:
            continue
        later = eligible & dates.gt(dates[first]) & dates.le(dates[first] + pd.Timedelta(days=28))
        options = np.flatnonzero(later)
        if not len(options):
            continue
        second = int(rng.choice(options))
        raw.loc[second, fields] = raw.loc[first, fields].tolist()
        invoice = float(raw.at[first, "invoice_amount"])
        part = round(invoice * .4, 2)
        raw.at[first, "paid_amount"] = part
        raw.at[second, "paid_amount"] = round(invoice - part, 2)
        truth.at[first, "scenario"] = "instalment_first"
        truth.at[second, "scenario"] = "instalment_second"
        truth.at[second, "source_id"] = raw.at[first, "transaction_id"]
        eligible.loc[[first, second]] = False
        made += 1
        if made == n_pairs:
            return
    raise ValueError("Not enough disjoint rows to create the scheduled instalments.")


def adjust_borderline(raw, indices, kind, rng):
    if kind == "payment":
        factor = 1 + rng.choice([.008, .010, .012], len(indices))
        raw.loc[indices, "paid_amount"] = (raw.loc[indices, "invoice_amount"] * factor).round(2)
    else:
        factor = 1 + rng.choice([.048, .050, .052], len(indices))
        invoice = (raw.loc[indices, "po_amount"] * factor).round(2)
        raw.loc[indices, "invoice_amount"] = invoice
        raw.loc[indices, "paid_amount"] = invoice


def balanced_payment(raw, ids, shape, rates, rng):
    """Produce the same amount/timing pattern for legitimate and planted examples."""
    raw.loc[ids, "payment_currency"] = raw.loc[ids, "invoice_currency"]
    raw.loc[ids, "bank_changed_recently"] = False
    if shape == "large":
        smu = np.exp(rng.uniform(np.log(80000), np.log(180000), len(ids)))
        invoice = (smu / raw.loc[ids, "invoice_currency"].map(rates)).round(2)
        raw.loc[ids, "po_amount"] = (invoice / .9).round(2)
    else:
        invoice = (raw.loc[ids, "po_amount"] * .9).round(2)
        raw.loc[ids, "payment_terms_days"] = 90
        raw.loc[ids, "invoice_date"] = raw.loc[ids, "payment_date"] - pd.Timedelta(days=7)
    raw.loc[ids, "invoice_amount"] = invoice
    raw.loc[ids, "paid_amount"] = invoice


def make_benchmark(seed):
    from payguard.data_generator import FX_TO_USD, generate_transactions

    rng = np.random.default_rng(np.random.SeedSequence([seed, 5271]))
    raw = generate_transactions(5600, seed).copy()
    raw["payment_date"] = pd.to_datetime(raw.payment_date)
    raw["invoice_date"] = pd.to_datetime(raw.invoice_date)
    raw = raw.sort_values(["payment_date", "transaction_id"]).reset_index(drop=True)
    truth = pd.DataFrame({"transaction_id": raw.transaction_id, "scenario": raw.anomaly_type.copy(),
                          "source_id": ""})
    base_positives = raw.is_anomaly.copy()
    protected = raw.po_number.duplicated(keep=False)
    normal_count = int(raw.is_anomaly.eq(0).sum())
    eligible = raw.is_anomaly.eq(0) & ~protected
    original_bank = raw[raw.is_anomaly.eq(0)].groupby("supplier_id").bank_account.first()
    vary_near_numbers(raw, truth, rng)
    add_instalments(raw, truth, eligible, rng)

    workday = raw.payment_date.dt.dayofweek.lt(5)
    ordinary_delay = (raw.payment_date - raw.invoice_date).dt.days.gt(1)
    test_day = raw.payment_date.iloc[int(.8 * len(raw))]
    candidates = raw.index[raw.payment_date.ge(test_day) & workday & ordinary_delay &
                           raw.anomaly_type.isin(["overpayment", "invoice_above_po", "bank_change", "currency_mismatch"])]
    n_each = min(4, len(candidates)//2)
    selected = rng.choice(candidates, size=2*n_each, replace=False)
    for shape, ids in [("large", selected[:n_each]), ("early", selected[n_each:])]:
        balanced_payment(raw, ids, shape, FX_TO_USD, rng)
        raw.loc[ids, "bank_account"] = raw.loc[ids, "supplier_id"].map(original_bank)
        raw.loc[ids, "anomaly_type"] = "unauthorised_" + shape
        truth.loc[ids, "scenario"] = "unauthorised_" + shape

    for name, kind in (("overpayment","payment"), ("invoice_above_po","po")):
        candidates = raw.index[raw.anomaly_type.eq(name)]
        ids = rng.choice(candidates, len(candidates)//2, replace=False)
        adjust_borderline(raw, ids, kind, rng)
        truth.loc[ids, "scenario"] = "unauthorised_borderline_" + kind

    rates = {"bank":.02, "fx":.01, "borderline_payment":.01, "borderline_po":.01,
             "large":.005, "early":.005}
    currencies = np.array(list(FX_TO_USD))
    for kind, share in rates.items():
        mask = eligible & workday & ordinary_delay if kind in ("large", "early") else eligible
        ids = rng.choice(raw.index[mask], round(share*normal_count), replace=False)
        eligible.loc[ids] = False
        truth.loc[ids, "scenario"] = "approved_" + kind
        if kind == "bank":
            raw.loc[ids, "bank_changed_recently"] = True
            raw.loc[ids, "bank_account"] = [f"BANK-{n}" for n in rng.integers(10000000,99999999,len(ids))]
        elif kind == "fx":
            for i in ids:
                raw.at[i, "payment_currency"] = rng.choice(currencies[currencies != raw.at[i, "invoice_currency"]])
        elif kind.startswith("borderline_"):
            adjust_borderline(raw, ids, kind.split("_",1)[1], rng)
        else:
            balanced_payment(raw, ids, kind, FX_TO_USD, rng)

    different = raw.payment_currency.ne(raw.invoice_currency)
    invoice_fx = raw.invoice_currency.map(FX_TO_USD)
    paid_fx = raw.payment_currency.map(FX_TO_USD)
    converted = (raw.invoice_amount * invoice_fx / paid_fx).round(2)
    raw.loc[different, "paid_amount"] = converted[different]
    raw["amount_usd"] = (raw.paid_amount * paid_fx).round(2)
    assert raw.is_anomaly.equals(base_positives) and int(raw.is_anomaly.sum()) == 280
    assert (raw.is_anomaly.eq(1) == raw.anomaly_type.ne("normal")).all()
    assert not raw.duplicated("transaction_id").any() and raw.payment_date.is_monotonic_increasing
    assert ((raw.invoice_date <= raw.payment_date) & (raw.invoice_amount > 0)).all()
    truth["anomaly_type"] = raw.anomaly_type
    truth["is_anomaly"] = raw.is_anomaly
    return raw, truth


def scoring_view(raw):
    from payguard.data_generator import FX_TO_USD
    view = raw.copy()
    # Keep original invoice units, invoice numbers and currency codes for history matching.
    # Only the paid amount used in the ratio is expressed in invoice currency.
    view["paid_amount"] = (raw.paid_amount * raw.payment_currency.map(FX_TO_USD) /
                           raw.invoice_currency.map(FX_TO_USD)).round(2)
    return view


def logistic_scores(view, rows):
    from payguard.detector import _engineer_features
    assert rows.transaction_id.equals(view.transaction_id)
    features = _engineer_features(view)
    train = rows.fold.eq("train")
    continuous = features.loc[train,CONTINUOUS]
    features[CONTINUOUS] = (features[CONTINUOUS] - continuous.mean()) / continuous.std().replace(0,1)
    model = LogisticRegression(C=1., max_iter=2000, solver="lbfgs")
    model.fit(features[train], view.loc[train,"is_anomaly"])
    return pd.Series((model.predict_proba(features)[:,1]*100).round(1), index=view.index)


def choose_logistic_threshold(validation, budget):
    best = None
    for threshold in range(102):
        alert = validation.logistic.ge(threshold)
        n = int(alert.sum())
        if n > budget*len(validation):
            continue
        tp = int(validation.loc[alert,"is_anomaly"].sum())
        key = (tp, tp/n if n else 0, -threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    return best[1]


def policies(validation, budget):
    grid = replay.threshold_grid(validation)
    ordinary, exact = grid[~grid.exact_review], grid[grid.exact_review]
    rules = replay.choose_settings(ordinary[ordinary.weight.eq(1.)], budget)
    forest = replay.choose_settings(ordinary[ordinary.weight.eq(0.)], budget)
    best = replay.choose_settings(ordinary, budget)
    yield "rules", 1., rules.threshold, False
    yield "forest", 0., forest.threshold, False
    yield "fixed_hybrid", .72, 45., False
    yield "fixed_hybrid_exact_review", .72, 45., True
    yield "validation_selected", best.weight, best.threshold, False
    if exact.rate.min() <= budget:
        exact_best = replay.choose_settings(exact, budget)
        exact_rules = replay.choose_settings(exact[exact.weight.eq(1.)], budget)
        yield "rules_exact_review", 1., exact_rules.threshold, True
        yield "validation_selected_exact_review", exact_best.weight, exact_best.threshold, True
    yield "logistic", None, choose_logistic_threshold(validation, budget), False


def run_seed(seed, budget, destination):
    raw, truth = make_benchmark(seed)
    view = scoring_view(raw)
    rows = replay.rolling_components(view, seed)
    rows["logistic"] = logistic_scores(view, rows)
    rows = rows.merge(truth[["transaction_id","scenario","source_id"]], on="transaction_id",
                      how="left", validate="one_to_one")
    val = rows[rows.fold.eq("validation")]
    test = rows[rows.fold.eq("test")].copy()
    # Audit the temporal reference and absence of planted new scenarios from development rows.
    assert not rows.loc[rows.fold.ne("test"),"scenario"].isin(NEW_TYPES).any()
    historical = rows[rows.prior_id.notna()]
    prior_days = historical.prior_id.map(rows.set_index("transaction_id").payment_date)
    assert (prior_days < historical.payment_date).all()
    metrics, counts = [], []
    for name, weight, cutoff, gate in policies(val, budget):
        # The replay evaluator accepts one score through its weight=0 channel.
        # Feed it the fitted logistic probability score when evaluating this comparator.
        model_test = test.assign(forest=test.logistic) if name == "logistic" else test
        evaluation_weight = 0. if name == "logistic" else weight
        stats, _, alert, ranking = replay.evaluate(model_test, name, evaluation_weight, cutoff, gate, budget)
        k = stats["budget_k"]
        ordering = pd.DataFrame({"score":ranking,"id":test.transaction_id}).sort_values(
            ["score","id"], ascending=[False,True])
        slots = pd.Series(False, index=test.index)
        slots.loc[ordering.index[:k]] = True
        group = test[["anomaly_type","scenario"]].assign(at_threshold=alert,at_budget=slots,
                                                         rule_free=test.rule.eq(0),n=1)
        grouped = group.groupby(["anomaly_type","scenario"], as_index=False)[
            ["n","at_threshold","at_budget","rule_free"]].sum()
        counts.append(grouped.assign(policy=name,seed=seed))
        stats.update(seed=seed,weight=weight,n_training=int(rows.fold.eq("train").sum()),
                     n_validation=len(val),exact_review=gate)
        metrics.append(stats)
        test[name+"_alert"] = alert
        test[name+"_ranking"] = ranking
    folder = destination / f"seed_{seed}"
    folder.mkdir()
    raw.drop(columns=["is_anomaly","anomaly_type"]).to_csv(folder/"ledger.csv",index=False)
    truth.to_csv(folder/"ground_truth.csv",index=False)
    test.to_csv(folder/"test_predictions.csv",index=False)
    return pd.DataFrame(metrics), pd.concat(counts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(201,211)))
    parser.add_argument("--budget", type=float, default=.04)
    args = parser.parse_args()
    repo, target = args.repo.resolve(), args.out.resolve()
    if not (repo/"payguard"/"detector.py").is_file():
        parser.error("Use --repo with the extracted public PayGuard-AI folder.")
    if not 0 < args.budget < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds)<0:
        parser.error("Use a review fraction between 0 and 1 and distinct nonnegative seeds.")
    if target.exists():
        parser.error("Choose a new output folder.")
    sys.path.insert(0,str(repo))
    target.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temporary:
        dest = Path(temporary)/"results"
        dest.mkdir()
        metric_frames, count_frames = [], []
        for seed in args.seeds:
            print(f"Evaluating benchmark B, seed {seed} ...",flush=True)
            seed_metrics, seed_counts = run_seed(seed, args.budget, dest)
            metric_frames.append(seed_metrics)
            count_frames.append(seed_counts)
        all_metrics = pd.concat(metric_frames,ignore_index=True)
        all_counts = pd.concat(count_frames,ignore_index=True)
        all_metrics.to_csv(dest/"metrics.csv",index=False)
        all_counts.to_csv(dest/"scenario_counts.csv",index=False)
        # Each independently generated ledger receives equal weight in across-seed summaries.
        cols=["average_precision","roc_auc","precision_at_k","tp_at_k","recall","false_positive_rate"]
        all_metrics.groupby("policy")[cols].agg(["mean","std"]).to_csv(dest/"seed_summary.csv")
        diffs = []
        for metric in cols:
            values = all_metrics.pivot(index="seed",columns="policy",values=metric)
            delta = values.fixed_hybrid-values.rules
            margin = t.ppf(.975,len(delta)-1)*delta.sem() if len(delta)>1 else np.nan
            nz = delta[delta.ne(0)]
            p = binomtest(int(nz.gt(0).sum()),len(nz)).pvalue if len(nz) else np.nan
            diffs.append(dict(metric=metric,left="fixed_hybrid",right="rules",n_seeds=len(delta),
                              mean_difference=delta.mean(),mean_ci_low=delta.mean()-margin,
                              mean_ci_high=delta.mean()+margin,n_nonzero=len(nz),two_sided_sign_test_p=p))
        pd.DataFrame(diffs).to_csv(dest/"paired_differences.csv",index=False)
        by_scenario = all_counts.groupby(["policy","anomaly_type","scenario"],as_index=False)[
            ["n","at_threshold","at_budget","rule_free"]].sum()
        by_scenario.to_csv(dest/"pooled_scenarios.csv",index=False)
        modules = [repo / "payguard" / name for name in ("detector.py", "data_generator.py")]
        modules.append(Path(replay.__file__))
        digests = {module.name: hashlib.sha256(module.read_bytes()).hexdigest() for module in modules}
        settings=dict(design_version=1,design_reference_revision=REVISION,source_sha256=digests,
                      seeds=args.seeds,budget=args.budget,
                      python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,
                      sklearn=sklearn.__version__,scipy=scipy.__version__)
        (dest/"run_settings.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
        dest.rename(target)
    print(f"Saved results in {target}")


if __name__ == "__main__":
    main()
