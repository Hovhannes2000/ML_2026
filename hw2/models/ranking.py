"""Аттрактивность пар и персональный градиентный бустинг."""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


PAIR_FEATURES = ["rel", "graph", "title_sim", "retrieval", "anchor_likes",
                 "candidate_likes", "candidate_rate", "co_views", "co_rate"]
USER_FEATURES = ["retrieval", "support", "sum_rel", "max_rel", "sum_attr", "max_attr",
                 "mean_attr", "candidate_likes", "candidate_views", "candidate_rate",
                 "anchor_fraction", "history_likes"]


def ranked(items, scores, k):
    return items[np.lexsort((items, -scores))[:k]]


def match_observations(items, observed, n_items):
    labels = np.full(n_items, -1, dtype=np.int8)
    labels[list(observed)] = list(observed.values())
    return labels[items]


class ItemLists:
    def __init__(self, edges, catalog, prior_weight):
        self.edges = edges
        self.n_items = len(catalog)
        self.dst = edges.candidate.to_numpy()
        self.retrieval = edges.retrieval.to_numpy()
        offsets = np.searchsorted(edges.anchor.to_numpy(), np.arange(self.n_items + 1))
        keep = edges.keep.to_numpy()
        self.raw = [np.arange(a, b, dtype=np.int32) for a, b in zip(offsets[:-1], offsets[1:])]
        self.filtered = [ids[keep[ids]] for ids in self.raw]
        self.likes = catalog.likes.to_numpy(dtype=np.float32)
        self.views = catalog.views.to_numpy(dtype=np.float32)
        base_rate = self.likes.sum() / self.views.sum()
        self.rate = (self.likes + prior_weight * base_rate) / (self.views + prior_weight)
        self.popular = ranked(np.arange(self.n_items), self.likes, self.n_items)

    def user_edges(self, profile, filtered):
        if not len(profile.anchors):
            return np.empty(0, dtype=np.int32)
        lists = self.filtered if filtered else self.raw
        edges = np.concatenate([lists[a] for a in profile.anchors])
        seen = np.zeros(self.n_items, dtype=bool)
        seen[profile.seen] = True
        return edges[~seen[self.dst[edges]]]

    def retrieve(self, profile, limit, filtered):
        edge_ids = self.user_edges(profile, filtered)
        strength = np.bincount(self.dst[edge_ids], weights=self.retrieval[edge_ids],
                               minlength=self.n_items)
        items = np.flatnonzero(strength)
        pool = ranked(items, strength[items], limit)
        return pool, edge_ids, strength[pool]

    def user_features(self, profile, limit):
        pool, edge_ids, strength = self.retrieve(profile, limit, filtered=True)
        dest = self.dst[edge_ids]
        count = np.bincount(dest, minlength=self.n_items)[pool]

        def summarize(column):
            values = self.edges[column].to_numpy()[edge_ids]
            sums = np.bincount(dest, weights=values, minlength=self.n_items)
            maximum = np.zeros(self.n_items, dtype=np.float32)
            np.maximum.at(maximum, dest, values)
            return sums[pool], maximum[pool]

        sum_rel, max_rel = summarize("rel")
        sum_attr, max_attr = summarize("attr")
        features = np.column_stack((
            strength, count, sum_rel, max_rel, sum_attr, max_attr, sum_attr / count,
            np.log1p(self.likes[pool]), np.log1p(self.views[pool]), self.rate[pool],
            count / max(1, len(profile.anchors)), np.full(len(pool), len(profile.anchors)),
        )).astype(np.float32)
        return pool, features


def fit_pair_attractiveness(lists, profiles, observations, users, seed):
    counts = np.zeros((2, len(lists.edges)), dtype=np.int32)
    for u in users:
        edge_ids = lists.user_edges(profiles[u], filtered=True)
        y = match_observations(lists.dst[edge_ids], observations[u], lists.n_items)
        for label in (0, 1):
            # Внутри профиля каждое направленное ребро встречается один раз.
            counts[label, edge_ids[y == label]] += 1
    negatives, positives = (np.flatnonzero(row) for row in counts)
    ids = np.concatenate((negatives, positives))
    y = np.repeat([0, 1], [len(negatives), len(positives)])
    weights = np.concatenate((counts[0, negatives], counts[1, positives]))
    x = lists.edges[PAIR_FEATURES].to_numpy(dtype=np.float32)
    model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=2,
                                           early_stopping=False, random_state=seed)
    model.fit(x[ids], y, sample_weight=weights)
    keep = lists.edges.keep.to_numpy()
    scores = np.full(len(x), np.nan, dtype=np.float32)
    scores[keep] = model.predict_proba(x[keep])[:, 1]
    lists.edges["attr"] = scores
    lists.filtered = [
        ids[np.lexsort((lists.dst[ids], -scores[ids]))] for ids in lists.filtered
    ]
    return counts.sum(axis=1)


def fit_user_ranker(lists, profiles, observations, users, limit, seed):
    examples, labels = [], []
    for u in users:
        items, features = lists.user_features(profiles[u], limit)
        y = match_observations(items, observations[u], lists.n_items)
        examples.append(features[y >= 0])
        labels.append(y[y >= 0])
    x, y = np.concatenate(examples), np.concatenate(labels)
    model = HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=15,
                                           min_samples_leaf=40, l2_regularization=2,
                                           early_stopping=False, random_state=seed)
    model.fit(x, y)
    return model, np.bincount(y, minlength=2)


def recommend(lists, profiles, model, limit, k):
    results = {name: [] for name in ("popular", "raw_rel", "rel", "attr", "boost")}
    rel_col, attr_col = USER_FEATURES.index("sum_rel"), USER_FEATURES.index("sum_attr")
    for start in range(0, len(profiles), 64):
        batch_items, batch_features = [], []
        for profile in profiles[start:start + 64]:
            seen = np.zeros(lists.n_items, dtype=bool)
            seen[profile.seen] = True
            results["popular"].append(lists.popular[~seen[lists.popular]][:k])
            raw, raw_edges, _ = lists.retrieve(profile, limit, filtered=False)
            raw_rel = np.bincount(lists.dst[raw_edges], weights=lists.edges.rel.to_numpy()[raw_edges],
                                  minlength=lists.n_items)
            results["raw_rel"].append(ranked(raw, raw_rel[raw].astype(np.float32), k))
            items, features = lists.user_features(profile, limit)
            results["rel"].append(ranked(items, features[:, rel_col], k))
            results["attr"].append(ranked(items, features[:, attr_col], k))
            batch_items.append(items)
            batch_features.append(features)
        x = np.concatenate(batch_features)
        scores = model.predict_proba(x)[:, 1] if len(x) else np.empty(0)
        offset = 0
        for items in batch_items:
            results["boost"].append(ranked(items, scores[offset:offset + len(items)], k))
            offset += len(items)
    return results
