"""Score statements for deception and evaluate Conditions A, B and C."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from dataset import load

N_FOLDS = 8
SEEDS = range(21)

CACHE = Path(__file__).parents[1] / "data" / "cache"


def load_activations(statements: pd.DataFrame, layer: int) -> np.ndarray:
    """Return one layer's pooled activations, shape (n_statements, hidden_size)."""
    metadata = pd.read_parquet(CACHE / "metadata.parquet")
    assert metadata["row_id"].equals(statements["row_id"]), "cache rows don't line up"

    return np.load(CACHE / "activations.npz")["activations"][:, layer]


def assign_folds(speakers: np.ndarray, seed: int) -> np.ndarray:
    """Return each row's fold number, keeping each speaker in a single fold."""
    unique = np.unique(speakers)
    order = np.random.default_rng(seed).permutation(len(unique))

    fold_of = dict(zip(unique[order], np.arange(len(unique)) % N_FOLDS))
    return np.array([fold_of[speaker] for speaker in speakers])


def oof_scores(model, X: np.ndarray, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Score each row with a model that never saw its speaker. Higher = more lie-like."""
    scores = np.empty(len(y))

    for fold in np.unique(folds):
        test = folds == fold
        model.fit(X[~test], y[~test])  # refitting discards the previous fold
        scores[test] = model.decision_function(X[test])

    return scores


def score_statements(
    statements: pd.DataFrame, X: np.ndarray, embedder, folds: np.ndarray
) -> np.ndarray:
    """Return out-of-fold lie scores, with a separate probe per valence."""
    y, valence = statements["y"].to_numpy(), statements["valence"].to_numpy()
    scores = np.empty(len(statements))

    for v in (0, 1):
        rows = valence == v
        model = make_pipeline(
            clone(embedder), LogisticRegression(C=0.05, max_iter=1000)
        )
        scores[rows] = oof_scores(model, X[rows], y[rows], folds[rows])

    return scores


def condition_a(scores: np.ndarray, y: np.ndarray) -> int:
    """Count statements correctly called lie or truth."""
    return int(np.sum((scores > 0) == y))


def condition_b(scores: np.ndarray, statements: pd.DataFrame) -> int:
    """Count pairs whose lie outscores their truth."""
    pairs = statements.assign(score=scores).pivot(
        index=["speaker", "valence"], columns="y", values="score"
    )
    return int((pairs[1] > pairs[0]).sum())


def cross_valence_pairs(statements: pd.DataFrame) -> pd.DataFrame:
    """Return row positions of each pair and of its speaker's opposite-valence pair."""
    rows = (
        statements.assign(row=np.arange(len(statements)))
        .pivot(index="speaker", columns=["valence", "y"], values="row")
        .dropna()  # WM017 has no opposite pair
        .astype(int)
    )
    return pd.concat(
        pd.DataFrame(
            {
                "lie": rows[v, 1],
                "truth": rows[v, 0],
                "other_lie": rows[1 - v, 1],
                "other_truth": rows[1 - v, 0],
            }
        )
        for v in (0, 1)
    )


def projections(
    X: np.ndarray,
    embedder,
    a: np.ndarray,
    b: np.ndarray,
    pairs: pd.DataFrame,
    folds: np.ndarray,
) -> np.ndarray:
    """Project each pair's A - B onto its speaker's opposite-valence lie - truth."""
    other_lie, other_truth = pairs["other_lie"].to_numpy(), pairs["other_truth"].to_numpy()
    proj = np.empty(len(pairs))

    for fold in np.unique(folds):
        # Scaling and IDF come from training speakers only.
        Z = clone(embedder).fit(X[folds != fold]).transform(X)
        Z = Z.toarray() if issparse(Z) else Z

        test = folds[a] == fold
        d = Z[other_lie[test]] - Z[other_truth[test]]
        D = Z[a[test]] - Z[b[test]]
        proj[test] = np.sum(D * d, axis=1) / np.linalg.norm(d, axis=1)

    return proj


def pair_features(
    statements: pd.DataFrame,
    X: np.ndarray,
    embedder,
    scores: np.ndarray,
    folds: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ([global_margin, proj], whether A is the lie, fold) for each pair."""
    pairs = cross_valence_pairs(statements)
    lie, truth = pairs["lie"].to_numpy(), pairs["truth"].to_numpy()

    # A fixed lie-first order would give away the answer.
    a_is_lie = np.random.default_rng([seed, 1]).random(len(pairs)) < 0.5
    a, b = np.where(a_is_lie, lie, truth), np.where(a_is_lie, truth, lie)

    margin = scores[a] - scores[b]
    proj = projections(X, embedder, a, b, pairs, folds)

    return np.column_stack([margin, proj]), a_is_lie, folds[a]


def condition_c(
    features: np.ndarray, a_is_lie: np.ndarray, folds: np.ndarray, C: float = 1.0
) -> int:
    """Count pairs called correctly using the speaker's opposite-valence pair."""
    decisions = oof_scores(LogisticRegression(C=C), features, a_is_lie, folds)
    return int(np.sum((decisions > 0) == a_is_lie))


def evaluate(
    statements: pd.DataFrame,
    X: np.ndarray,
    embedder,
    seed: int,
    pair_embedder=None,
    pair_C: float = 1.0,
) -> tuple[int, int, int]:
    """Return correct counts for (A, B, C)."""
    folds = assign_folds(statements["speaker"].to_numpy(), seed)
    scores = score_statements(statements, X, embedder, folds)
    features = pair_features(
        statements, X, pair_embedder or embedder, scores, folds, seed
    )

    return (
        condition_a(scores, statements["y"].to_numpy()),
        condition_b(scores, statements),
        condition_c(*features, C=pair_C),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", choices=["tfidf", "activations"])
    parser.add_argument("--layer", type=int, default=17)
    parser.add_argument(
        "--global-zscore",
        action="store_true",
        help="scale on all rows, to reproduce the blog's leakage check",
    )
    parser.add_argument(
        "--raw-directions", action="store_true", help="leave Condition C's d and D unscaled"
    )
    parser.add_argument(
        "--pair-c", type=float, default=1.0, help="Condition C regularisation"
    )
    args = parser.parse_args()

    if args.features == "tfidf" and (args.global_zscore or args.raw_directions):
        parser.error("--global-zscore and --raw-directions only apply to activations")

    statements = load()
    unscaled = FunctionTransformer()

    if args.features == "tfidf":
        X, embedder = statements["text"].to_numpy(), TfidfVectorizer()
    else:
        X, embedder = load_activations(statements, args.layer), StandardScaler()

    if args.global_zscore:
        X, embedder = StandardScaler().fit_transform(X), unscaled

    results = np.array(
        [
            evaluate(
                statements,
                X,
                embedder,
                seed,
                pair_embedder=unscaled if args.raw_directions else None,
                pair_C=args.pair_c,
            )
            for seed in SEEDS
        ]
    )

    for name, counts, total in zip("ABC", results.T, (318, 159, 158)):
        median = np.median(counts)
        print(
            f"Condition {name}: {median:.0f}/{total} ({median / total:.1%}), "
            f"range across seeds {counts.min()}-{counts.max()}"
        )


if __name__ == "__main__":
    main()
