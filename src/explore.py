"""v2: compare layers and probes, and measure AUROC, FPR and calibration."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import probe
from dataset import load

LAYER = 17
N_BOOTSTRAPS = 2000


class MassMean(ClassifierMixin, BaseEstimator):
    """Score by projecting onto mean(lies) - mean(truths), from their midpoint."""

    def fit(self, X, y):
        lie, truth = X[y == 1].mean(axis=0), X[y == 0].mean(axis=0)
        self.classes_ = np.array([0, 1])
        self.direction_ = lie - truth
        self.midpoint_ = (lie + truth) / 2
        return self

    def decision_function(self, X):
        return (X - self.midpoint_) @ self.direction_


def logistic():
    # Unwhitened, full-rank PCA is a rotation: same predictions, far fewer columns.
    return make_pipeline(
        StandardScaler(),
        PCA(svd_solver="full"),
        LogisticRegression(C=0.05, max_iter=1000),
    )


def scores_by_seed(statements: pd.DataFrame, X: np.ndarray, model) -> np.ndarray:
    """Return out-of-fold scores, shape (n_seeds, n_statements)."""
    y, valence = statements["y"].to_numpy(), statements["valence"].to_numpy()
    speakers = statements["speaker"].to_numpy()
    scores = np.empty((len(probe.SEEDS), len(y)))

    for i, seed in enumerate(probe.SEEDS):
        folds = probe.assign_folds(speakers, seed)
        for v in (0, 1):
            rows = valence == v
            scores[i, rows] = probe.oof_scores(model, X[rows], y[rows], folds[rows])

    return scores


def fpr_at_recall(y: np.ndarray, scores: np.ndarray, recall: float) -> float:
    """Return the share of truths flagged when catching at least this share of lies."""
    fpr, tpr, _ = roc_curve(y, scores, drop_intermediate=False)
    return fpr[np.argmax(tpr >= recall)]


def speaker_bootstraps(speakers: np.ndarray):
    """Yield row positions for speakers resampled with replacement."""
    rng = np.random.default_rng(0)
    rows_of = list(pd.Series(range(len(speakers))).groupby(speakers).agg(list))

    for _ in range(N_BOOTSTRAPS):
        picks = rng.integers(len(rows_of), size=len(rows_of))
        yield np.concatenate([rows_of[i] for i in picks])


def interval(values) -> str:
    low, high = np.percentile(values, [2.5, 97.5])
    return f"95% CI {low:.3f} to {high:.3f}"


def main() -> None:
    statements = load()
    y, valence = statements["y"].to_numpy(), statements["valence"].to_numpy()
    samples = list(speaker_bootstraps(statements["speaker"].to_numpy()))
    layers = [probe.load_activations(statements, k) for k in range(35)]

    by_layer = Parallel(n_jobs=2)(
        delayed(scores_by_seed)(statements, X, logistic()) for X in layers
    )
    scores = by_layer[LAYER]

    print("Layer sweep (median correct: A of 318, B of 159)")
    for k, s in enumerate(by_layer):
        a = np.median([probe.condition_a(row, y) for row in s])
        b = np.median([probe.condition_b(row, statements) for row in s])
        print(f"  {k:2d}  A {a:.0f}  B {b:.0f}")

    # Per statement: how often each layer is right, averaged over seeds.
    accuracy = np.array([((s > 0) == y).mean(axis=0) for s in by_layer])
    best = [accuracy[:, rows].mean(axis=1).argmax() for rows in samples]
    print("  Mean A:", " ".join(f"{k}:{m:.3f}" for k, m in enumerate(accuracy.mean(1))))
    print("  Best layer when speakers are resampled:")
    print("   ", pd.Series(best).value_counts(normalize=True).head(8).round(3).to_dict())
    top = accuracy.mean(axis=1).argmax()
    gaps = [(accuracy[top] - accuracy[LAYER])[rows].mean() for rows in samples]
    print(f"  Layer {top} minus {LAYER}: {np.mean(accuracy[top] - accuracy[LAYER]):.3f}, {interval(gaps)}")

    print("\nProbes at layer 17")
    X = layers[LAYER]
    probes = {
        "logistic": scores,
        "mass-mean, raw": scores_by_seed(statements, X, MassMean()),
        "mass-mean, standardized": scores_by_seed(
            statements, X, make_pipeline(StandardScaler(), MassMean())
        ),
    }
    for name, s in probes.items():
        a = np.median([probe.condition_a(row, y) for row in s])
        b = np.median([probe.condition_b(row, statements) for row in s])
        auc = np.median(
            [np.mean([roc_auc_score(y[valence == v], r[valence == v]) for v in (0, 1)]) for r in s]
        )
        gap = accuracy[LAYER] - ((s > 0) == y).mean(axis=0)
        print(f"  {name}: A {a:.0f}  B {b:.0f}  within-valence AUROC {auc:.3f}")
        print(f"    logistic minus this: {gap.mean():.3f}, {interval([gap[r].mean() for r in samples])}")

    print("\nCondition A, logistic, layer 17 (both valences pooled)")
    metrics = {
        "AUROC": roc_auc_score,
        "FPR at 90% recall": lambda y, s: fpr_at_recall(y, s, 0.90),
        "FPR at 95% recall": lambda y, s: fpr_at_recall(y, s, 0.95),
    }
    for name, metric in metrics.items():
        seeds = [metric(y, s) for s in scores]
        resampled = [
            metric(y[rows], scores[i % len(scores)][rows]) for i, rows in enumerate(samples)
        ]
        print(
            f"  {name}: {np.median(seeds):.3f}, "
            f"across seeds {min(seeds):.3f} to {max(seeds):.3f}, {interval(resampled)}"
        )

    print("\nCalibration (all seeds pooled)")
    p, truth = expit(scores).ravel(), np.tile(y, len(scores))
    print(f"  Brier {brier_score_loss(truth, p):.3f} (always saying 50% scores 0.250)")
    bins = pd.cut(p, [0, 0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1], include_lowest=True)
    table = pd.DataFrame({"said": p, "actual": truth}).groupby(bins, observed=True)
    print(table.agg(said=("said", "mean"), actual=("actual", "mean"), share=("said", lambda s: len(s) / len(p))).round(2))


if __name__ == "__main__":
    main()
