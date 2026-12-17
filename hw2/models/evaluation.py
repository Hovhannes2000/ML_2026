"""Единая выборка целей, полнота кандидатов и метрики ранжирования."""

import numpy as np
import pandas as pd

from .ranking import match_observations


def evaluation_cohort(events, profiles):
    positives = events.loc[events.rating == 1, ["user", "item", "ci"]].copy()
    steps = []

    def record(name, frame, users=None):
        steps.append((name, frame.user.nunique() if users is None else users,
                      len(frame), frame["item"].nunique()))

    record("Вся подвыборка", positives, len(profiles))
    record("Есть оценка 1", positives)
    positives = positives.loc[positives.ci >= 0]
    record("Цель в каталоге", positives)
    unseen = np.ones(len(positives), dtype=bool)
    for u, positions in positives.groupby("user", sort=False).indices.items():
        unseen[positions] = ~np.isin(positives.ci.to_numpy()[positions], profiles[u].seen)
    positives = positives.loc[unseen]
    record("Цель ещё не просмотрена", positives)
    has_anchor = np.array([bool(len(p.anchors)) for p in profiles])
    positives = positives.loc[has_anchor[positives.user.to_numpy()]]
    record("Есть доступная опора", positives)
    audit = pd.DataFrame(steps, columns=["Шаг", "Пользователи", "Цели", "Уникальные статьи"])
    audit = audit.set_index("Шаг")
    audit["Исключено пользователей"] = -audit["Пользователи"].diff().fillna(0).astype(int)
    audit["Исключено целей"] = -audit["Цели"].diff().fillna(0).astype(int)
    targets = {u: set(group.ci) for u, group in positives.groupby("user", sort=False)}
    return targets, audit


def filter_report(lists, heldout, profiles, targets, limit):
    edges = lists.edges
    heldout_edges = heldout[edges.anchor.to_numpy()]
    rows = []
    for filtered, name in [(False, "До фильтра"), (True, "После фильтра")]:
        mask = heldout_edges & edges.keep.to_numpy() if filtered else heldout_edges
        marked = edges.loc[mask & (edges.weak_label >= 0), "weak_label"]
        recalls, lengths = [], []
        for u, truth in targets.items():
            pool, _, _ = lists.retrieve(profiles[u], limit, filtered)
            recalls.append(len(truth.intersection(pool)) / len(truth))
            lengths.append(len(pool))
        rows.append((name, len(marked), marked.mean(), mask.sum() / heldout.sum(),
                     np.mean(lengths), np.mean(recalls)))
    return pd.DataFrame(rows, columns=["Списки", "Размечено пар", "Доля связанных",
                                       "Ср. длина i2i", "Ср. кандидатов у пользователя",
                                       f"Recall@{limit}"]).set_index("Списки")


def filter_example(edges, heldout, catalog):
    sample = edges.loc[heldout[edges.anchor.to_numpy()] & (edges.weak_label >= 0)]
    kept = sample.loc[(sample.weak_label == 1) & sample.keep]
    removed = sample.loc[(sample.weak_label == 0) & ~sample.keep]
    anchors = np.intersect1d(kept.anchor, removed.anchor)
    if not len(anchors):
        return pd.DataFrame()
    a = anchors[np.argmax(catalog.likes.to_numpy()[anchors])]
    rows = []
    for frame, decision in [(kept, "Оставлена"), (removed, "Отсеяна")]:
        edge = frame.loc[frame.anchor == a].nlargest(1, "retrieval").iloc[0]
        rows.append((catalog.title.iloc[a], catalog.title.iloc[int(edge.candidate)],
                     int(edge.weak_label), edge.rel, decision))
    return pd.DataFrame(rows, columns=["Опора", "Кандидат", "Автометка", "P(связь)", "Решение"])


def group_report(lists, profiles, observations, k):
    """Макросреднее NDCG по одинаковым группам с явными оценками."""
    discount = 1 / np.log2(np.arange(k) + 2)
    ideal = np.cumsum(discount)
    rel = lists.edges.rel.to_numpy()
    attr = lists.edges.attr.to_numpy()
    sources = lists.edges.anchor.to_numpy()
    positive_groups = mixed_groups = observed_groups = 0
    mixed_sum = np.zeros(2)
    example = None
    for u, profile in enumerate(profiles):
        edges = lists.user_edges(profile, filtered=True)
        labels = match_observations(lists.dst[edges], observations[u], lists.n_items)
        edges, labels = edges[labels >= 0], labels[labels >= 0]
        if not len(edges):
            continue
        breaks = np.flatnonzero(np.diff(sources[edges])) + 1
        for ids, y in zip(np.split(edges, breaks), np.split(labels, breaks)):
            observed_groups += 1
            n_pos = int(y.sum())
            if not n_pos:
                continue
            positive_groups += 1
            if n_pos == len(y):
                continue
            mixed_groups += 1
            items = lists.dst[ids]
            orders = [np.lexsort((items, -score[ids])) for score in (rel, attr)]
            for i, order in enumerate(orders):
                head = y[order[:k]]
                mixed_sum[i] += (head @ discount[:len(head)]) / ideal[min(n_pos, k) - 1]
            if example is None and 3 <= len(y) <= 6 and orders[0][0] != orders[1][0]:
                example = pd.DataFrame({
                    "user": u, "anchor": sources[ids], "candidate": items, "rating": y,
                    "rank_rel": np.argsort(orders[0]) + 1, "rank_attr": np.argsort(orders[1]) + 1,
                    "rel": rel[ids], "attr": attr[ids],
                }).sort_values("rank_attr")
    sums = mixed_sum + (positive_groups - mixed_groups)
    report = pd.DataFrame({
        f"NDCG@{k}, есть 1": sums / positive_groups if positive_groups else np.nan,
        f"NDCG@{k}, есть 0 и 1": mixed_sum / mixed_groups if mixed_groups else np.nan,
    }, index=["Релевантность", "Аттрактивность"])
    counts = {"С оценками": observed_groups, "Есть 1": positive_groups,
              "Есть 0 и 1": mixed_groups, "Только 0": observed_groups - positive_groups}
    return report, counts, example


def personal_report(recommendations, targets, k):
    discount = 1 / np.log2(np.arange(k) + 2)
    ideal = np.cumsum(discount)
    names = {"popular": "Популярность", "raw_rel": "Релевантность без фильтра",
             "rel": "Релевантность после фильтра", "attr": "Аттрактивность после фильтра",
             "boost": "Персональный бустинг после фильтра"}
    rows = []
    for method, rankings in recommendations.items():
        ndcg, recall = [], []
        for u, truth in targets.items():
            hits = np.array([item in truth for item in rankings[u][:k]], dtype=bool)
            ndcg.append((hits @ discount[:len(hits)]) / ideal[min(len(truth), k) - 1])
            recall.append(hits.sum() / len(truth))
        rows.append((names[method], np.mean(ndcg), np.mean(recall)))
    return pd.DataFrame(rows, columns=["Порядок", f"NDCG@{k}", f"Recall@{k}"]).set_index("Порядок")
