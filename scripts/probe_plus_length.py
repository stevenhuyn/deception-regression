"""Exploratory: smaller C, and whether activations add anything on top of length.

Run from the repo root: PYTHONPATH=src uv run python scripts/probe_plus_length.py
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import diplomacy, diplomacy_probe as dp

m = diplomacy.load(); y = m["y"].to_numpy(); folds = dp.game_folds(m)
length = dp.length_features(m["text"])
pairs = {k: dp.matched_pairs(m, k) for k in ("time", "length")}

def report(name, s):
    g = dp.per_game_auroc(s, m)
    b = {k: dp.condition_b(s, p) / len(p) for k, p in pairs.items()}
    print(f"{name:32s} per-game {g.mean():.3f}  pooled {dp.condition_a(s, y)['auroc']:.3f}  B time {b['time']:.1%}  B length {b['length']:.1%}", flush=True)

len_scores = dp.oof_scores(dp.probe(StandardScaler(), 0.05), length, y, folds)
report("length only", len_scores)
for layer in (4, 17):
    X = dp.load_activations(m, layer)
    for C in (0.0001, 0.001):
        s = dp.oof_scores(dp.probe(StandardScaler(), C), X, y, folds)
        report(f"L{layer} C={C}", s)
        # Second stage: probe score (out-of-fold) + length, refit per held-out game.
        Z = np.column_stack([s, length])
        stacked = dp.oof_scores(dp.probe(StandardScaler(), 1.0), Z, y, folds)
        report(f"L{layer} C={C} score + length", stacked)
