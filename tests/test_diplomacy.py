import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import diplomacy
import diplomacy_probe as dp

pytestmark = pytest.mark.skipif(
    not (diplomacy.RAW / "train.jsonl").exists(), reason="download Diplomacy first"
)


@pytest.fixture(scope="module")
def messages():
    return diplomacy.load()


def test_counts(messages):
    assert len(messages) == diplomacy.N_MESSAGES
    assert messages["y"].sum() == diplomacy.N_LIES
    assert messages["game"].nunique() == diplomacy.N_GAMES
    assert messages["row_id"].is_unique
    assert messages["text"].str.strip().ne("").all()


def test_official_splits_keep_games_apart(messages):
    assert messages.groupby("game")["split"].nunique().eq(1).all()


def test_folds_hold_out_whole_games(messages):
    folds = dp.game_folds(messages)
    games = messages["game"].to_numpy()

    for fold in np.unique(folds):
        assert set(games[folds != fold]).isdisjoint(games[folds == fold])


@pytest.mark.parametrize("match_on", ["time", "length"])
def test_pairs_share_sender_and_receiver(messages, match_on):
    pairs = dp.matched_pairs(messages, match_on)
    lie, truth = messages.iloc[pairs["lie"]], messages.iloc[pairs["truth"]]

    assert len(pairs) == 885  # 2 lies have no truth to the same receiver
    assert lie["y"].eq(1).all() and truth["y"].eq(0).all()
    for column in ("game", "sender", "receiver"):
        assert (lie[column].to_numpy() == truth[column].to_numpy()).all()


def test_length_pairs_are_closer_in_length(messages):
    chars = messages["text"].str.len().to_numpy()

    def gap(match_on):
        pairs = dp.matched_pairs(messages, match_on)
        return np.abs(chars[pairs["lie"]] - chars[pairs["truth"]]).mean()

    assert gap("length") < gap("time") / 3


def test_condition_b_counts_ties_as_half():
    scores = np.array([1.0, 0.0, 2.0, 2.0, 0.0, 3.0])
    pairs = pd.DataFrame({"lie": [0, 2, 4], "truth": [1, 3, 5]})

    assert dp.condition_b(scores, pairs) == 1.5


def test_perfect_scores(messages):
    y = messages["y"].to_numpy().astype(float)

    assert dp.condition_a(y - 0.5, y)["auroc"] == 1
    assert dp.condition_b(y, dp.matched_pairs(messages, "time")) == 885


def test_shuffled_labels_fall_to_chance(messages):
    """Shuffling labels within each game removes all within-game signal.

    Pooled AUROC stays near 0.52: games with more lies have longer messages.
    """
    X, embedder = dp.features(messages, "length", layer=None)
    folds = dp.game_folds(messages)
    aurocs = []

    for seed in range(20):
        rng = np.random.default_rng(seed)
        y = messages.groupby("game")["y"].transform(lambda s: rng.permutation(s.to_numpy()))
        scores = dp.oof_scores(dp.probe(StandardScaler(), 0.05), X, y.to_numpy(), folds)
        aurocs.append(dp.per_game_auroc(scores, messages.assign(y=y)).mean())

    assert np.mean(aurocs) == pytest.approx(0.5, abs=0.02)


def test_previous_message_is_from_the_same_dialog(messages):
    pair = messages[["sender", "receiver"]].apply(sorted, axis=1).str.join("-")
    for _, dialog in messages.groupby([messages["game"], pair]):
        assert dialog["index"].is_monotonic_increasing
        assert dialog["previous"].iloc[0] == ""
        assert (dialog["previous"].iloc[1:].to_numpy() == dialog["text"].iloc[:-1].to_numpy()).all()


needs_moves = pytest.mark.skipif(
    not diplomacy.MOVES.exists(), reason="download the Diplomacy moves folder first"
)


@needs_moves
def test_phase_results_cover_every_moves_file():
    files = list(diplomacy.MOVES.glob("*.json"))
    phases = sum(len(diplomacy.phase_results(game)) for game in range(1, 13))

    assert len(files) == 342 and phases == 342


@needs_moves
def test_transcripts_never_show_a_message_its_own_or_later_orders(messages):
    seen_rows = []

    for dialog in messages["dialog"].unique():
        shown = []
        for segment in diplomacy.transcript(messages, dialog):
            if segment.row < 0:
                shown.append(segment.phase)
                continue
            seen_rows.append(segment.row)
            assert all(p < messages.loc[segment.row, "phase"] for p in shown)
        assert shown == sorted(shown) and len(set(shown)) == len(shown)

    assert sorted(seen_rows) == list(range(len(messages)))
