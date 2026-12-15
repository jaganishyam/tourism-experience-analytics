"""
Attraction recommender: collaborative filtering, content-based filtering and a hybrid.

* Item-based CF   : attractions rated similarly by the same travellers are similar
                    (adjusted-cosine similarity on the user x attraction rating matrix).
* Matrix factorisation (SVD) : latent "taste" factors learnt from the same matrix,
                    used for rating prediction (RMSE).
* Content-based   : attraction profiles (type, city, country, popularity, quality); a
                    traveller's profile is the rating-weighted mix of what they visited.
* Demographic CF  : for new travellers - what travellers from the same place who travel
                    the same way rated highly.
* Hybrid          : weighted blend of normalised scores.

Evaluation: hold out one visit per traveller (leave-one-out), rank all attractions the
traveller has not visited, and measure HitRate@K, Precision@K, Recall@K, MAP@K and
NDCG@K; rating predictions are scored with RMSE / MAE.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from . import config as C


def _minmax(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    lo, hi = np.nanmin(a), np.nanmax(a)
    return np.zeros_like(a) if hi - lo < 1e-12 else (a - lo) / (hi - lo)


class TourismRecommender:
    def __init__(self, n_factors: int = 12, content_weights=None):
        self.n_factors = n_factors
        self.w = content_weights or {"type": 1.0, "city": 0.6, "country": 0.3, "numeric": 0.4}

    # ------------------------------------------------------------------ fit
    def fit(self, visits: pd.DataFrame, attractions: pd.DataFrame) -> "TourismRecommender":
        self.attractions = attractions.set_index("AttractionId").copy()
        self.items = self.attractions.index.to_numpy()
        self.item_pos = {a: i for i, a in enumerate(self.items)}
        self.users = np.sort(visits.UserId.unique())
        self.user_pos = {u: i for i, u in enumerate(self.users)}

        r = visits.groupby(["UserId", "AttractionId"]).Rating.mean().reset_index()
        rows = r.UserId.map(self.user_pos).to_numpy()
        cols = r.AttractionId.map(self.item_pos).to_numpy()
        self.R = sparse.csr_matrix((r.Rating.to_numpy(float), (rows, cols)), shape=(len(self.users), len(self.items)))
        self.mask = self.R.copy(); self.mask.data[:] = 1

        self.global_mean = float(r.Rating.mean())
        cnt = np.asarray(self.mask.sum(axis=1)).ravel()
        self.user_mean = np.where(cnt > 0, np.asarray(self.R.sum(axis=1)).ravel() / np.maximum(cnt, 1), self.global_mean)
        icnt = np.asarray(self.mask.sum(axis=0)).ravel()
        isum = np.asarray(self.R.sum(axis=0)).ravel()
        self.item_count = icnt
        self.item_mean = (isum + 5 * self.global_mean) / (icnt + 5)        # smoothed
        self.popularity = _minmax(np.log1p(icnt))

        # rating similarity: centre each rating on the attraction's mean (Pearson-style).
        # (Centring on the user's mean is avoided: with mostly 1-2 visits per traveller it
        #  makes every co-visited pair look negatively correlated.)
        Ri = self.R.copy().tocsc().astype(float)
        Ri.data -= np.repeat(self.item_mean, np.diff(Ri.indptr))
        Xn = normalize(Ri.T.tocsr(), axis=1)
        self.item_sim = (Xn @ Xn.T).toarray()
        # user-centred matrix for the SVD factor model
        Rc = self.R.copy().tocsr().astype(float)
        Rc.data -= np.repeat(self.user_mean, np.diff(Rc.indptr))
        self.Rc = Rc
        # co-visitation similarity (works even for one-visit travellers)
        Mn = normalize(self.mask.T.tocsr().astype(float), axis=1)
        self.covisit_sim = (Mn @ Mn.T).toarray()
        np.fill_diagonal(self.item_sim, 0); np.fill_diagonal(self.covisit_sim, 0)

        k = min(self.n_factors, len(self.items) - 1)
        self.svd = TruncatedSVD(n_components=k, random_state=C.RANDOM_STATE)
        self.U = self.svd.fit_transform(Rc)
        self.V = self.svd.components_

        self.item_features = self._content_matrix()
        self.content_sim = self.item_features @ self.item_features.T
        np.fill_diagonal(self.content_sim, 0)

        self.visits = visits
        return self

    def _content_matrix(self) -> np.ndarray:
        a = self.attractions
        parts = []
        for col, key in [("AttractionType", "type"), ("AttractionCity", "city"), ("AttractionCountry", "country")]:
            parts.append(pd.get_dummies(a[col].astype(str)).to_numpy(float) * self.w[key])
        num = np.c_[_minmax(np.log1p(a.get("Visits", pd.Series(0, index=a.index)).fillna(0))),
                    _minmax(a.get("AvgRating", pd.Series(self.global_mean, index=a.index)).fillna(self.global_mean))]
        parts.append(num * self.w["numeric"])
        return normalize(np.hstack(parts))

    # ------------------------------------------------------------------ scoring helpers
    def _user_row(self, u_idx):
        row = self.R.getrow(u_idx)
        return row.indices, row.data

    def score_item_cf(self, items_idx, ratings, user_mean) -> np.ndarray:
        """Predicted-preference score from item-item CF (adjusted cosine + co-visitation)."""
        if len(items_idx) == 0:
            return np.zeros(len(self.items))
        # top-N item-based CF: sum of similarities to what the traveller visited,
        # weighted so that highly rated visits pull their neighbours up the most
        w = ratings / 5.0
        return self.covisit_sim[:, items_idx] @ w

    def predict_rating_item_cf(self, items_idx, ratings, user_mean) -> np.ndarray:
        sim = self.item_sim[:, items_idx]
        num = sim @ (ratings - self.item_mean[items_idx])
        den = np.abs(sim).sum(axis=1) + 1e-9
        shrink = den / (den + 1.0)               # trust neighbours more when they are strong
        return np.clip(self.item_mean + shrink * num / den, 1, 5)

    def predict_rating_svd(self, items_idx, ratings, user_mean) -> np.ndarray:
        n = len(items_idx)
        bias = (n / (n + 3.0)) * (user_mean - self.global_mean)   # shrunk traveller bias
        dev = np.zeros(len(self.items)); dev[items_idx] = ratings - user_mean
        u_vec = dev @ self.V.T                   # fold-in: project the traveller into factor space
        return np.clip(self.item_mean + bias + u_vec @ self.V, 1, 5)

    def score_content(self, items_idx, ratings) -> np.ndarray:
        if len(items_idx) == 0:
            return np.zeros(len(self.items))
        w = (ratings - 2.5) / 2.5                # 5 -> +1, 1 -> -0.6
        profile = (self.item_features[items_idx] * w[:, None]).sum(axis=0)
        n = np.linalg.norm(profile)
        return self.item_features @ (profile / n) if n > 0 else np.zeros(len(self.items))

    def score_types(self, preferred_types) -> np.ndarray:
        if not preferred_types:
            return np.zeros(len(self.items))
        return self.attractions.AttractionType.isin(preferred_types).to_numpy(float)

    def score_demographic(self, continent=None, region=None, country=None, mode=None, min_support=30):
        """Smoothed rating x reach of each attraction among similar travellers.
        Falls back from country to region to continent until enough travellers match."""
        v = self.visits
        base = v if mode is None else v[v.VisitMode == mode]
        for col, val in [("UserCountry", country), ("UserRegion", region), ("UserContinent", continent)]:
            if val is None:
                continue
            sub = base[base[col] == val]
            if len(sub) >= min_support:
                base, level = sub, col.replace("User", "").lower()
                break
        else:
            level = "all travellers" if mode is None else f"all {mode.lower()} travellers"
        g = base.groupby("AttractionId").Rating.agg(["sum", "count"])
        g = g.reindex(self.items).fillna(0)
        smooth = (g["sum"] + 10 * self.global_mean) / (g["count"] + 10)
        score = 0.6 * _minmax(smooth.to_numpy()) + 0.4 * _minmax(np.log1p(g["count"].to_numpy()))
        return score, level, int(len(base))

    # ------------------------------------------------------------------ public API
    def recommend_for_user(self, user_id, k=5, method="hybrid", exclude_visited=True,
                           alpha=(0.5, 0.3, 0.2)):
        u = self.user_pos.get(user_id)
        if u is None:
            raise KeyError(f"User {user_id} has no visit history")
        items_idx, ratings = self._user_row(u)
        return self._rank(items_idx, ratings, self.user_mean[u], k, method, exclude_visited, alpha)

    def _scores(self, items_idx, ratings, user_mean, method, alpha=(0.5, 0.3, 0.2)):
        cf = self.score_item_cf(items_idx, ratings, user_mean)
        cb = self.score_content(items_idx, ratings)
        if method == "collaborative":
            return cf
        if method == "content":
            return cb
        if method == "popularity":
            return self.popularity.copy()
        if method == "svd":
            return self.predict_rating_svd(items_idx, ratings, user_mean)
        a, b, c = alpha
        return a * _minmax(cf) + b * _minmax(cb) + c * self.popularity

    def _rank(self, items_idx, ratings, user_mean, k, method, exclude_visited, alpha):
        s = self._scores(items_idx, ratings, user_mean, method, alpha)
        if exclude_visited:
            s = s.copy(); s[items_idx] = -np.inf
        order = np.array([i for i in np.argsort(-s) if np.isfinite(s[i])][:k], dtype=int)
        pred = self.predict_rating_item_cf(items_idx, ratings, user_mean) if len(items_idx) else self.item_mean
        out = self.attractions.iloc[order][["Attraction", "AttractionType", "AttractionCity", "AttractionAddress"]].copy()
        out["Score"] = np.round(s[order], 4)
        out["ExpectedRating"] = np.round(pred[order], 2)
        out["Visits"] = self.item_count[order].astype(int)
        return out.reset_index()

    def recommend_for_profile(self, continent=None, region=None, country=None, mode=None,
                              preferred_types=None, k=5, weights=(0.55, 0.30, 0.15)):
        """Cold start: a traveller with no history, described by location + travel style."""
        demo, level, support = self.score_demographic(continent, region, country, mode)
        types = self.score_types(preferred_types)
        a, b, c = weights if preferred_types else (weights[0] + weights[1] * 0.5, 0.0, weights[2] + weights[1] * 0.5)
        s = a * demo + b * types + c * self.popularity
        order = np.argsort(-s)[:k]
        out = self.attractions.iloc[order][["Attraction", "AttractionType", "AttractionCity", "AttractionAddress"]].copy()
        out["Score"] = np.round(s[order], 4)
        out["Visits"] = self.item_count[order].astype(int)
        out["TypeMatch"] = types[order].astype(bool)
        return out.reset_index(), level, support

    def similar_attractions(self, attraction_id, k=5, how="content"):
        i = self.item_pos[attraction_id]
        sim = self.content_sim[i] if how == "content" else self.covisit_sim[i]
        order = [j for j in np.argsort(-sim) if j != i][:k]
        out = self.attractions.iloc[order][["Attraction", "AttractionType", "AttractionCity"]].copy()
        out["Similarity"] = np.round(sim[order], 3)
        return out.reset_index()


# ------------------------------------------------------------------------------------------
# Offline evaluation
# ------------------------------------------------------------------------------------------
def _rank_metrics(rank: int | None, k: int):
    hit = rank is not None and rank < k
    return {"HitRate": float(hit), "Precision": float(hit) / k, "Recall": float(hit),
            "AP": (1.0 / (rank + 1)) if hit else 0.0,
            "NDCG": (1.0 / np.log2(rank + 2)) if hit else 0.0}


def evaluate(master: pd.DataFrame, attractions: pd.DataFrame, k: int = 5, max_users: int = 4000,
             seed: int = C.RANDOM_STATE) -> dict:
    """Leave-one-out: for travellers with >= 2 distinct attractions, hide one visit."""
    rng = np.random.default_rng(seed)
    per_user = master.groupby("UserId").AttractionId.nunique()
    eligible = per_user[per_user >= 2].index.to_numpy()
    users = rng.choice(eligible, min(max_users, len(eligible)), replace=False) if len(eligible) else np.array([])
    # one random held-out visit per sampled traveller
    pool = master[master.UserId.isin(users)].sample(frac=1, random_state=seed)
    test_rows = pool.drop_duplicates("UserId")
    train = master.drop(index=test_rows.index)
    rec = TourismRecommender().fit(train, attractions)

    # tune the hybrid weights on half of the held-out travellers, report on the other half
    tune_rows, test_rows = test_rows.iloc[: len(test_rows) // 2], test_rows.iloc[len(test_rows) // 2:]
    grid = [(a, b, round(1 - a - b, 2)) for a in (0.2, 0.4, 0.6, 0.8) for b in (0.0, 0.1, 0.2, 0.4) if a + b <= 1]
    best_alpha, best_hit = (0.5, 0.3, 0.2), -1.0
    for alpha in grid:
        hits = 0
        for _, row in tune_rows.iterrows():
            u = rec.user_pos.get(row.UserId)
            if u is None:
                continue
            items_idx, ratings = rec._user_row(u)
            sc = rec._scores(items_idx, ratings, rec.user_mean[u], "hybrid", alpha).astype(float)
            sc[items_idx] = -np.inf
            hits += rec.item_pos[row.AttractionId] in np.argsort(-sc)[:k]
        if hits > best_hit:
            best_hit, best_alpha = hits, alpha
    methods = {"Popularity baseline": "popularity", "Item-based collaborative": "collaborative",
               "SVD collaborative": "svd", "Content-based": "content", "Hybrid": "hybrid"}
    agg = {m: [] for m in methods}
    sq = {"Global mean": [], "Item-based CF": [], "SVD (matrix factorisation)": []}
    ab = {"Global mean": [], "Item-based CF": [], "SVD (matrix factorisation)": []}
    for _, row in test_rows.iterrows():
        u = rec.user_pos.get(row.UserId)
        if u is None:
            continue
        items_idx, ratings = rec._user_row(u)
        target = rec.item_pos[row.AttractionId]
        umean = rec.user_mean[u]
        for label, method in methods.items():
            s = rec._scores(items_idx, ratings, umean, method, best_alpha).astype(float)
            s[items_idx] = -np.inf
            order = np.argsort(-s)
            rank = int(np.where(order == target)[0][0])
            agg[label].append(_rank_metrics(rank, k))
        preds = {"Global mean": rec.global_mean,
                 "Item-based CF": rec.predict_rating_item_cf(items_idx, ratings, umean)[target],
                 "SVD (matrix factorisation)": rec.predict_rating_svd(items_idx, ratings, umean)[target]}
        for name, p in preds.items():
            sq[name].append((p - row.Rating) ** 2); ab[name].append(abs(p - row.Rating))

    ranking = []
    for label, rows in agg.items():
        if not rows:
            continue
        df = pd.DataFrame(rows).mean()
        ranking.append({"Approach": label, f"HitRate@{k}": round(df.HitRate, 4), f"Precision@{k}": round(df.Precision, 4),
                        f"Recall@{k}": round(df.Recall, 4), f"MAP@{k}": round(df.AP, 4), f"NDCG@{k}": round(df.NDCG, 4)})
    rating = [{"Approach": n, "RMSE": round(float(np.sqrt(np.mean(v))), 4), "MAE": round(float(np.mean(ab[n])), 4)}
              for n, v in sq.items() if v]
    return {"k": k, "users_evaluated": int(len(test_rows)), "hybrid_weights": list(best_alpha), "eligible_users": int(len(eligible)),
            "n_items": int(len(rec.items)), "ranking": ranking, "rating": rating}
