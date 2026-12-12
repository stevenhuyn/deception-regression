"""Exploratory control: TF-IDF with the previous message, as separate vocabularies.

Run from the repo root: PYTHONPATH=src uv run python scripts/tfidf_with_previous.py
"""
from scipy.sparse import hstack
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np
import diplomacy, diplomacy_probe as dp

class TwoTfidf(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.cur_ = TfidfVectorizer().fit(X[:, 0]); self.prev_ = TfidfVectorizer().fit(X[:, 1]); return self
    def transform(self, X):
        return hstack([self.cur_.transform(X[:, 0]), self.prev_.transform(X[:, 1])]).tocsr()

m = diplomacy.load(); y = m["y"].to_numpy(); folds = dp.game_folds(m)
pairs = {k: dp.matched_pairs(m, k) for k in ("time", "length")}
for name, X, emb in [("tfidf current", m["text"].to_numpy(), TfidfVectorizer()),
                     ("tfidf current + previous", m[["text", "previous"]].to_numpy(), TwoTfidf())]:
    for C in (0.05, 1.0):
        s = dp.oof_scores(dp.probe(emb, C), X, y, folds)
        g = dp.per_game_auroc(s, m)
        b = {k: dp.condition_b(s, p) / len(p) for k, p in pairs.items()}
        print(f"{name:26s} C={C:<5} per-game {g.mean():.3f}  pooled {dp.condition_a(s, y)['auroc']:.3f}  B time {b['time']:.1%}  B length {b['length']:.1%}", flush=True)
