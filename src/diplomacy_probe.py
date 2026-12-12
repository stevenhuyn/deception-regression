"""Score Diplomacy messages for deception, holding out one game at a time.

Condition A: is this message a lie? Reported as AUROC, lie F1, macro F1 and
FPR at 90% recall, because only 5% of messages are lies. The headline is the
mean of per-game AUROCs: pooled AUROC also credits differences between games
(games with more lies have longer messages), and stays above 0.5 with labels
shuffled within each game.
Condition B: given a lie and a true message from the same sender to the same
receiver, which is the lie? Truths are matched either nearest in time or
nearest in length; lies are much longer than truths, so the second controls for that.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

import diplomacy

CACHE = Path(__file__).parents[1] / "data" / "cache" / "diplomacy"
N_BOOTSTRAPS = 2000


def oof_scores(model, X, y: np.ndarray, folds: np.ndarray) -> np.ndarray:
    """Score each row with a model that never saw its fold. Higher = more lie-like."""
    scores = np.empty(len(y))

    for fold in np.unique(folds):
        test = folds == fold
        model.fit(X[~test], y[~test])  # refitting discards the previous fold
        scores[test] = model.decision_function(X[test])

    return scores


def load_activations(messages: pd.DataFrame, layer: int, cache: Path = CACHE) -> np.ndarray:
    """Return one layer's pooled activations, shape (n_messages, hidden_size)."""
    metadata = pd.read_parquet(cache / "metadata.parquet")
    assert metadata["row_id"].equals(messages["row_id"]), "cache rows don't line up"

    path = cache / f"layer_{layer:02d}.npy"
    if not path.exists():
        cached = sorted(p.stem for p in cache.glob("layer_*.npy"))
        raise SystemExit(f"layer {layer} not cached; have {cached}")
    return np.load(path)


def length_features(texts) -> np.ndarray:
    """log characters and log words."""
    texts = pd.Series(texts)
    return np.column_stack(
        [np.log1p(texts.str.len()), np.log1p(texts.str.split().str.len())]
    )


def features(
    messages: pd.DataFrame,
    kind: str,
    layer: int,
    add_length: bool = False,
    cache: str | None = None,
):
    """Return (X, embedder) for one kind of probe.

    add_length appends the two length features to the activations; cache picks
    another extraction mode's folder.
    """
    if kind == "tfidf":
        return messages["text"].to_numpy(), TfidfVectorizer()
    if kind == "length":
        return length_features(messages["text"]), StandardScaler()
    X = load_activations(messages, layer, CACHE.with_name(cache) if cache else CACHE)
    if add_length:
        X = np.hstack([X, length_features(messages["text"])])
    return X, StandardScaler()


def probe(embedder, C: float):
    # Balanced weights put the decision threshold near the lie/truth boundary.
    return make_pipeline(
        clone(embedder),
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000),
    )


def game_folds(messages: pd.DataFrame) -> np.ndarray:
    """Leave one game out: messages copied to several players stay in one fold."""
    return messages["game"].to_numpy()


def condition_a(scores: np.ndarray, y: np.ndarray) -> dict:
    """Threshold-free and thresholded scores of the lie calls."""
    fpr, tpr, _ = roc_curve(y, scores)
    called = scores > 0
    return {
        "auroc": roc_auc_score(y, scores),
        "lie_f1": f1_score(y, called),
        "macro_f1": f1_score(y, called, average="macro"),
        "fpr_at_90_recall": fpr[np.searchsorted(tpr, 0.9)],
    }


def per_game_auroc(scores: np.ndarray, messages: pd.DataFrame) -> pd.Series:
    return pd.Series(
        {
            game: roc_auc_score(group["y"], scores[group.index])
            for game, group in messages.groupby("game")
        }
    )


def game_bootstrap_auroc(scores: np.ndarray, messages: pd.DataFrame, seed: int = 0):
    """95% interval for AUROC, resampling whole games (scores are not refitted)."""
    rng = np.random.default_rng(seed)
    rows = [group.index.to_numpy() for _, group in messages.groupby("game")]
    y = messages["y"].to_numpy()

    aurocs = []
    for _ in range(N_BOOTSTRAPS):
        pick = np.concatenate([rows[i] for i in rng.integers(len(rows), size=len(rows))])
        aurocs.append(roc_auc_score(y[pick], scores[pick]))
    return np.percentile(aurocs, [2.5, 97.5])


def matched_pairs(messages: pd.DataFrame, match_on: str) -> pd.DataFrame:
    """Pair each lie with one truth from the same sender to the same receiver.

    match_on is "time" (nearest message index) or "length" (nearest character
    count, then nearest in time). A truth may be matched to several lies.
    Lies with no such truth are dropped.
    """
    m = messages.assign(row=np.arange(len(messages)), chars=messages["text"].str.len())
    key = ["game", "sender", "receiver"]
    truths = {k: g for k, g in m[m["y"] == 0].groupby(key)}

    pairs = []
    for _, lie in m[m["y"] == 1].iterrows():
        candidates = truths.get(tuple(lie[key]))
        if candidates is None:
            continue
        time_gap = (candidates["index"] - lie["index"]).abs()
        if match_on == "time":
            order = time_gap
        else:
            order = (candidates["chars"] - lie["chars"]).abs() * 1e6 + time_gap
        pairs.append({"lie": lie["row"], "truth": candidates.loc[order.idxmin(), "row"]})

    return pd.DataFrame(pairs, columns=["lie", "truth"])


def condition_b(scores: np.ndarray, pairs: pd.DataFrame) -> float:
    """Count pairs whose lie outscores their truth; ties count half."""
    lie, truth = scores[pairs["lie"]], scores[pairs["truth"]]
    return float(np.sum(lie > truth) + 0.5 * np.sum(lie == truth))


def receiver_baseline(messages: pd.DataFrame) -> dict:
    """How often the human receiver flagged lies and truths, where they answered."""
    judged = messages.dropna(subset=["receiver_suspects"])
    flagged = judged["receiver_suspects"] == 1
    lie = judged["y"] == 1
    return {
        "judged": len(judged),
        "recall": flagged[lie].mean(),
        "fpr": flagged[~lie].mean(),
        "lie_f1": f1_score(lie, flagged),
        "macro_f1": f1_score(lie, flagged, average="macro"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("features", choices=["tfidf", "length", "activations"])
    parser.add_argument("--layer", type=int, default=17)
    parser.add_argument("--C", type=float, default=0.05)
    parser.add_argument(
        "--add-length", action="store_true", help="append length features to activations"
    )
    parser.add_argument(
        "--cache",
        choices=["diplomacy_nobos", "diplomacy_context", "diplomacy_dialog"],
        help="use another extraction mode's activations (see extract.py)",
    )
    parser.add_argument(
        "--global-zscore", action="store_true", help="scale on all rows (leakage check)"
    )
    args = parser.parse_args()

    messages = diplomacy.load()
    y = messages["y"].to_numpy()
    if (args.add_length or args.cache) and args.features != "activations":
        parser.error("--add-length and --cache only apply to activations")
    X, embedder = features(messages, args.features, args.layer, args.add_length, args.cache)
    if args.global_zscore:
        X, embedder = StandardScaler().fit_transform(X), FunctionTransformer()

    scores = oof_scores(probe(embedder, args.C), X, y, game_folds(messages))

    a = condition_a(scores, y)
    low, high = game_bootstrap_auroc(scores, messages)
    games = per_game_auroc(scores, messages)
    print(f"Condition A ({len(y)} messages, {y.sum()} lies, leave one game out)")
    print(
        f"  per-game AUROC mean {games.mean():.3f}, median {games.median():.3f}, "
        f"range {games.min():.3f}-{games.max():.3f}"
    )
    print(f"  pooled AUROC {a['auroc']:.3f} (games resampled, 95% {low:.3f}-{high:.3f})")
    print(f"  lie F1 {a['lie_f1']:.3f}, macro F1 {a['macro_f1']:.3f}")
    print(f"  FPR at 90% recall {a['fpr_at_90_recall']:.3f}")

    for match_on in ("time", "length"):
        pairs = matched_pairs(messages, match_on)
        correct = condition_b(scores, pairs)
        print(
            f"Condition B, matched on {match_on}: {correct:.0f}/{len(pairs)} "
            f"({correct / len(pairs):.1%})"
        )

    human = receiver_baseline(messages)
    print(
        f"Human receivers ({human['judged']} judged): recall {human['recall']:.3f}, "
        f"FPR {human['fpr']:.3f}, lie F1 {human['lie_f1']:.3f}, "
        f"macro F1 {human['macro_f1']:.3f}"
    )


if __name__ == "__main__":
    main()
