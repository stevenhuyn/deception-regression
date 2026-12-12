"""Exploratory: does game state predict lies, and does it add to text probes?

Run from the repo root: PYTHONPATH=src uv run python scripts/game_state.py
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import diplomacy, diplomacy_probe as dp

m = diplomacy.load(); y = m["y"].to_numpy(); folds = dp.game_folds(m)
pairs = {k: dp.matched_pairs(m, k) for k in ("time", "length")}

state = np.column_stack([
    m["game_score"], m["score_delta"], m["year"] - 1901,
    pd.get_dummies(m["season"]).to_numpy(float),
])

def report(name, s):
    g = dp.per_game_auroc(s, m)
    lo, hi = dp.game_bootstrap_auroc(s, m)
    b = {k: dp.condition_b(s, p) / len(p) for k, p in pairs.items()}
    print(f"{name:34s} per-game {g.mean():.3f}  pooled {dp.condition_a(s, y)['auroc']:.3f} ({lo:.3f}-{hi:.3f})  B time {b['time']:.1%}  B length {b['length']:.1%}", flush=True)

def stacked(*cols):
    return dp.oof_scores(dp.probe(StandardScaler(), 1.0), np.column_stack(cols), y, folds)

state_s = dp.oof_scores(dp.probe(StandardScaler(), 1.0), state, y, folds)
report("game state only", state_s)

text = {
    "length": dp.oof_scores(dp.probe(StandardScaler(), 0.05), dp.length_features(m["text"]), y, folds),
    "tfidf": dp.oof_scores(dp.probe(dp.TfidfVectorizer(), 0.05), m["text"].to_numpy(), y, folds),
    "L17 C=0.0001": dp.oof_scores(dp.probe(StandardScaler(), 0.0001), dp.load_activations(m, 17), y, folds),
    "L17 ctx C=0.0001": dp.oof_scores(dp.probe(StandardScaler(), 0.0001), dp.load_activations(m, 17, dp.CACHE.with_name("diplomacy_context")), y, folds),
}
for name, s in text.items():
    report(name, s)
    report(f"{name} + game state", stacked(s, state))
