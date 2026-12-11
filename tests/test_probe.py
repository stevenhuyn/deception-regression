import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

import probe
from dataset import load


@pytest.fixture(scope="module")
def statements():
    return load()


@pytest.fixture(scope="module", params=["tfidf", "activations"])
def inputs(request, statements):
    """Return (X, embedder) for each kind of probe."""
    if request.param == "tfidf":
        return statements["text"].to_numpy(), TfidfVectorizer()

    if not (probe.CACHE / "activations.npz").exists():
        pytest.skip("run extract.py first")
    return probe.load_activations(statements, layer=17), StandardScaler()


def test_counts(statements):
    lies_per_pair = statements.groupby(["speaker", "valence"])["y"].sum()

    assert len(statements) == 318
    assert len(lies_per_pair) == 159
    assert lies_per_pair.eq(1).all()
    assert len(probe.cross_valence_pairs(statements)) == 158


@pytest.mark.parametrize("seed", probe.SEEDS)
def test_folds_separate_speakers(statements, seed):
    speakers = statements["speaker"].to_numpy()
    folds = probe.assign_folds(speakers, seed)

    for fold in range(probe.N_FOLDS):
        train, test = speakers[folds != fold], speakers[folds == fold]
        assert set(train).isdisjoint(test)
        assert len(set(test)) == 10


def test_folds_depend_only_on_seed():
    speakers = np.arange(80)

    assert (probe.assign_folds(speakers, 0) == probe.assign_folds(speakers, 0)).all()
    assert (probe.assign_folds(speakers, 0) != probe.assign_folds(speakers, 1)).any()


class SpyModel:
    """Score each row as its own value, refusing rows it was trained on."""

    def fit(self, X, y):
        self.seen = set(X)
        return self

    def decision_function(self, X):
        assert self.seen.isdisjoint(X)
        return X


def test_oof_scores_land_on_their_own_rows():
    X = np.arange(32.0)
    y = np.tile([0, 1], 16)
    folds = np.repeat(np.arange(8), 4)

    np.testing.assert_array_equal(probe.oof_scores(SpyModel(), X, y, folds), X)


def test_condition_a():
    scores = np.array([2.0, -1.0, 0.5, -3.0])
    y = np.array([1, 0, 0, 1])

    assert probe.condition_a(scores, y) == 2


def test_condition_b_is_perfect_for_perfect_scores(statements):
    y = statements["y"].to_numpy()

    assert probe.condition_b(y, statements) == 159
    assert probe.condition_b(-y, statements) == 0


def test_cross_valence_pairs_point_at_the_right_statements(statements):
    for speaker, pair in probe.cross_valence_pairs(statements).iterrows():
        rows = statements.loc[pair]

        assert rows["speaker"].eq(speaker).all()
        assert rows["y"].tolist() == [1, 0, 1, 0]
        assert rows["valence"].iloc[0] == rows["valence"].iloc[1]
        assert rows["valence"].iloc[0] != rows["valence"].iloc[2]


def test_shuffled_labels_fall_to_chance(statements, inputs):
    results = []

    for seed in range(50):
        flip = np.random.default_rng(seed).integers(2, size=(80, 2))  # speaker x valence
        speaker = statements["speaker"].factorize()[0]

        shuffled = statements.assign(
            y=statements["y"] ^ flip[speaker, statements["valence"]]
        )
        results.append(probe.evaluate(shuffled, *inputs, seed))

    assert np.mean(results, axis=0) / [318, 159, 158] == pytest.approx(0.5, abs=0.03)
