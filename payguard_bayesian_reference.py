"""Reproduce the reference posterior comparison for the original PayGuard Bayesian model.

From the project directory in the payguard environment:
    python payguard_bayesian_reference.py --repo . --out my_bayesian_reference

The input may also be a ZIP with data/ and analysis/ at its root. This script reads
the saved study and writes coefficient_comparison.csv and diagnostics.json in a new
directory. It never retrains the operational payment detector.
"""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata
import sklearn
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


SEEDS = [5101, 5102, 5103, 5104]
WARMUP = 2000
RETAINED = 12000
PROPOSAL_DF = 5
PROPOSAL_SCALE = 1.25


@contextmanager
def project_file(project, relative_path):
    if project.is_dir():
        with (project / relative_path).open("rb") as stream:
            yield stream
    else:
        with ZipFile(project) as archive, archive.open(relative_path) as stream:
            yield stream


def load_original_model(project):
    with project_file(project, "data/synthetic_payments.csv") as stream:
        ledger = pd.read_csv(stream, parse_dates=["payment_date", "invoice_date"])
    with project_file(project, "analysis/results.json") as stream:
        original = json.load(stream)
    saved = original["bayesian"]

    train, test = train_test_split(
        ledger.index, test_size=0.30, random_state=42, stratify=ledger.is_anomaly
    )
    days = (ledger.payment_date - ledger.invoice_date).dt.days
    features = pd.DataFrame({
        "log_amount": np.log1p(ledger.amount_usd.clip(lower=0)),
        "paid_to_invoice": ledger.paid_amount / ledger.invoice_amount.clip(lower=1),
        "invoice_to_po": ledger.invoice_amount / ledger.po_amount.clip(lower=1),
        "days_to_pay": days,
        "terms_deviation": days - ledger.payment_terms_days,
        "weekend": ledger.payment_date.dt.dayofweek.ge(5).astype(int),
    }).replace([np.inf, -np.inf], np.nan).fillna(0)
    continuous = [c for c in features if c != "weekend"]
    training_means = features.loc[train, continuous].mean()
    training_sds = features.loc[train, continuous].std().replace(0, 1)
    reported = original["regression"]
    for values, recorded_key in [
        (training_means, "training_means"),
        (training_sds, "training_standard_deviations"),
    ]:
        expected = [reported[recorded_key][c] for c in continuous]
        if not np.allclose(values, expected, atol=1e-10, rtol=1e-10):
            raise ValueError("The training data do not reproduce the saved standardisation.")
    if list(features) != saved["features"]:
        raise ValueError("The archived Bayesian model uses different predictors.")
    if saved["priors"] != {"intercept": "Normal(0, 2.5)", "coefficients": "Normal(0, 1.5)"}:
        raise ValueError("The archived Bayesian model uses different priors.")

    features[continuous] = (features[continuous] - training_means) / training_sds
    design = np.column_stack([np.ones(len(train)), features.loc[train].to_numpy()])
    outcome = ledger.loc[train, "is_anomaly"].to_numpy()
    if (len(train), len(test), int(outcome.sum())) != (3920, 1680, 196):
        raise ValueError("The original training/test allocation could not be reproduced.")
    return design, outcome, ["intercept", *features.columns], saved


def locate_posterior_mode(design, outcome, prior_precision):
    signs = 2 * outcome - 1

    def loss(beta):
        logits = design @ beta
        return np.logaddexp(0, -signs * logits).sum() + 0.5 * np.dot(prior_precision * beta, beta)

    def gradient(beta):
        return design.T @ (expit(design @ beta) - outcome) + prior_precision * beta

    def curvature(beta):
        logits = design @ beta
        weights = expit(logits) * expit(-logits)
        return design.T @ (design * weights[:, None]) + np.diag(prior_precision)

    start = np.zeros(design.shape[1])
    prevalence = outcome.mean()
    start[0] = np.log(prevalence / (1 - prevalence))
    fit = minimize(
        loss, start, jac=gradient, hess=curvature, method="trust-exact",
        options={"gtol": 1e-7, "maxiter": 500},
    )
    if np.linalg.norm(gradient(fit.x), np.inf) >= 1e-5:
        raise RuntimeError("Posterior mode optimisation did not reach the required accuracy.")
    return fit.x, np.linalg.inv(curvature(fit.x))


def independent_proposals(rng, count, mode, shape, prior_precision, design, outcome):
    gaussian = rng.standard_normal((count, len(mode))) @ np.linalg.cholesky(shape).T
    candidates = mode + gaussian / np.sqrt(rng.chisquare(PROPOSAL_DF, count) / PROPOSAL_DF)[:, None]
    centred = candidates - mode
    distance_sq = np.einsum("nd,df,nf->n", centred, np.linalg.inv(shape), centred)
    log_proposal = -0.5 * (PROPOSAL_DF + len(mode)) * np.log1p(distance_sq / PROPOSAL_DF)

    # The normalising constants cancel from the Metropolis acceptance ratio.
    log_target = -0.5 * np.sum(np.square(candidates) * prior_precision, axis=1)
    signs = 1 - 2 * outcome
    for first in range(0, count, 192):
        last = min(first + 192, count)
        logits = design @ candidates[first:last].T
        log_target[first:last] -= np.logaddexp(0, logits * signs[:, None]).sum(axis=0)
    return candidates, log_target - log_proposal


def run_chain(seed, mode, shape, prior_precision, design, outcome):
    rng = np.random.default_rng(seed)
    count = WARMUP + RETAINED
    proposals, log_weights = independent_proposals(
        rng, count + 1, mode, shape, prior_precision, design, outcome
    )
    log_uniforms = np.log(rng.uniform(size=count))
    path = np.empty((count, len(mode)))
    current = 0
    accepted = 0
    for step, log_uniform in enumerate(log_uniforms, start=1):
        if log_uniform < min(0, log_weights[step] - log_weights[current]):
            current = step
            if step > WARMUP:
                accepted += 1
        path[step - 1] = proposals[current]
    return path[WARMUP:], accepted / RETAINED, proposals, log_weights


def rank_normalised_split_rhat(chains):
    half = chains.shape[1] // 2
    split = np.concatenate([chains[:, :half, :], chains[:, -half:, :]], axis=0)

    def rank_rhat(values):
        result = np.empty(values.shape[2])
        for j in range(values.shape[2]):
            ranks = rankdata(values[:, :, j]).reshape(values.shape[:2])
            scores = ndtri((ranks - 3 / 8) / (ranks.size + 1 / 4))
            within = scores.var(axis=1, ddof=1).mean()
            between = scores.mean(axis=1).var(ddof=1)
            result[j] = np.sqrt((half - 1) / half + between / within)
        return result

    folded = abs(split - np.median(split, axis=(0, 1)))
    return np.maximum(rank_rhat(split), rank_rhat(folded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    target = args.out.resolve()
    if target.exists():
        parser.error("Use a new output directory. An earlier run already exists at this path.")
    design, outcome, names, advi = load_original_model(args.repo)
    prior_precision = 1 / np.square([2.5] + [1.5] * (design.shape[1] - 1))
    mode, covariance = locate_posterior_mode(design, outcome, prior_precision)
    proposal_shape = covariance * PROPOSAL_SCALE ** 2
    fits = [
        run_chain(seed, mode, proposal_shape, prior_precision, design, outcome)
        for seed in SEEDS
    ]
    chains = np.stack([fit[0] for fit in fits])
    flat = chains.reshape(-1, len(names))
    low, high = np.quantile(flat, [0.025, 0.975], axis=0)
    rhat = rank_normalised_split_rhat(chains)
    # Batch means estimate Monte Carlo uncertainty of the posterior means.
    batches = chains.reshape(len(SEEDS), RETAINED // 100, 100, len(names)).mean(axis=2)
    batches = batches.reshape(-1, len(names))
    mcse = batches.std(axis=0, ddof=1) / np.sqrt(len(batches))

    # Cross-check using self-normalised importance weights on the same proposals.
    proposals = np.concatenate([fit[2] for fit in fits])
    log_weights = np.concatenate([fit[3] for fit in fits])
    weights = np.exp(log_weights - log_weights.max())
    weights /= weights.sum()
    comparison = pd.DataFrame({
        "parameter": names,
        "mcmc_mean": flat.mean(axis=0),
        "mcmc_sd": flat.std(axis=0, ddof=1),
        "mcmc_ci_low": low,
        "mcmc_ci_high": high,
        "rank_normalised_split_rhat": rhat,
        "mcse_mean_batch_size_100": mcse,
        "importance_mean_check": weights @ proposals,
    }).set_index("parameter")
    for slope in advi["coefficient_summary"]:
        for source, column in [
            ("mean", "advi_mean"), ("standard_deviation", "advi_sd"),
            ("credible_interval_low", "advi_ci_low"), ("credible_interval_high", "advi_ci_high"),
        ]:
            comparison.loc[slope["feature"], column] = slope[source]
    # The archive's JSON reports slope intervals only. Keep the intercept for chain diagnostics.
    diagnostics = {
        "method": "independence Metropolis-Hastings",
        "likelihood": "Bernoulli with logit link",
        "prior_normal_sd": {"intercept": 2.5, "slopes": 1.5},
        "proposal": "multivariate t at posterior mode with shape equal to inverse Hessian times squared scale",
        "proposal_df": PROPOSAL_DF,
        "proposal_scale": PROPOSAL_SCALE,
        "seeds": SEEDS,
        "initial_draw_from_proposal": True,
        "warmup_per_chain": WARMUP,
        "retained_per_chain": RETAINED,
        "acceptance_by_chain": [fit[1] for fit in fits],
        "max_rank_normalised_split_rhat": float(rhat.max()),
        "importance_ess_for_proposal_check": float(1 / np.square(weights).sum()),
        "training_payments": len(outcome),
        "training_anomalies": int(outcome.sum()),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "results"
        staged.mkdir()
        comparison.to_csv(staged / "coefficient_comparison.csv")
        (staged / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
        staged.rename(target)
    print(comparison.round(4).to_string())
    print(f"Saved reference comparison to {target}")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
