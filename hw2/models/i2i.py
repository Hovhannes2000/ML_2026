"""Графовые и текстовые кандидаты, независимая разметка и модель релевантности."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def top_positive(scores, limit):
    ids = np.flatnonzero(scores > 0)
    return ids[np.lexsort((ids, -scores[ids]))[:limit]]


def build_edges(history, catalog, n_users, *, graph_k, text_k, beta, prior_weight):
    n_items = len(catalog)
    valid = history.loc[history.ci >= 0]
    shape = (n_users, n_items)

    def incidence(frame):
        return csr_matrix((np.ones(len(frame), dtype=np.float32), (frame.user, frame.ci)),
                          shape=shape)

    exposure = incidence(valid)
    liked = incidence(valid.loc[valid.rating == 1])
    item_users = liked.T.tocsr()
    p_iu = normalize(item_users, norm="l1")
    p_ui = normalize(liked, norm="l1")
    likes = catalog.likes.to_numpy(dtype=np.float32)
    views = catalog.views.to_numpy(dtype=np.float32)
    penalty = likes ** (-beta)
    prior = (likes + prior_weight * valid.rating.mean()) / (views + prior_weight)
    titles = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2,
                             max_features=40000, sublinear_tf=True, dtype=np.float32)
    title_vectors = titles.fit_transform(catalog.title)

    blocks = []
    for start in range(0, n_items, 128):
        end = min(start + 128, n_items)
        sl = slice(start, end)
        graph = (p_iu[sl] @ p_ui).toarray() * penalty
        text = (title_vectors[sl] @ title_vectors.T).toarray()
        common_likes = (item_users[sl] @ liked).toarray()
        common_views = (item_users[sl] @ exposure).toarray()
        sources, candidates, retrieval = [], [], []
        for row, anchor in enumerate(range(start, end)):
            graph[row, anchor] = text[row, anchor] = 0
            by_graph = top_positive(graph[row], graph_k)
            by_text = top_positive(text[row], text_k)
            ids = np.union1d(by_graph, by_text)
            rrf = np.zeros(len(ids), dtype=np.float32)
            for ranked in (by_graph, by_text):
                rrf[np.searchsorted(ids, ranked)] += 1 / (11 + np.arange(len(ranked)))
            sources.append(np.full(len(ids), row, dtype=np.int32))
            candidates.append(ids.astype(np.int32))
            retrieval.append(rrf)

        row, dst = np.concatenate(sources), np.concatenate(candidates)
        src = row + start
        co_views = common_views[row, dst]
        co_rate = (common_likes[row, dst] + prior_weight * prior[dst]) / (co_views + prior_weight)
        blocks.append(pd.DataFrame({
            "anchor": src, "candidate": dst, "retrieval": np.concatenate(retrieval),
            "graph": np.log1p(10000 * graph[row, dst]), "title_sim": text[row, dst],
            "anchor_likes": np.log1p(likes[src]), "candidate_likes": np.log1p(likes[dst]),
            "candidate_rate": prior[dst].astype(np.float32), "co_views": np.log1p(co_views),
            "co_rate": co_rate.astype(np.float32),
        }))
    return pd.concat(blocks, ignore_index=True)


def body_labels(edges, catalog, *, seed, dimensions, lexical, weak_lexical, semantic):
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[^\W\d_]{3,}\b", min_df=2,
                                 max_df=0.5, max_features=32000,
                                 sublinear_tf=True, dtype=np.float32)
    body = vectorizer.fit_transform(catalog.body)
    usable = body.getnnz(axis=1) >= 5
    encoder = TruncatedSVD(n_components=dimensions, random_state=seed)
    embedding = normalize(encoder.fit_transform(body))
    src, dst = edges.anchor.to_numpy(), edges.candidate.to_numpy()
    labels = np.full(len(src), -1, dtype=np.int8)
    for start in range(0, len(src), 2048):
        sl = slice(start, start + 2048)
        a, b = src[sl], dst[sl]
        lex = np.asarray(body[a].multiply(body[b]).sum(axis=1)).ravel()
        sem = np.einsum("ij,ij->i", embedding[a], embedding[b])
        related = (lex >= lexical) | ((lex >= weak_lexical) & (sem >= semantic))
        labels[sl] = np.where(usable[a] & usable[b], related, -1)
    return labels


def fit_relevance(edges, n_items, seed, holdout_share, reject_quantile):
    rng = np.random.default_rng(seed)
    heldout = np.zeros(n_items, dtype=bool)
    heldout[rng.permutation(n_items)[:round(n_items * holdout_share)]] = True
    # Обе ориентации пары с контрольной опорой исключены из обучения.
    train = ((edges.weak_label >= 0) & ~heldout[edges.anchor] & ~heldout[edges.candidate])
    features = ["title_sim", "graph", "anchor_likes", "candidate_likes"]
    model = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=15,
                                           min_samples_leaf=60, early_stopping=False,
                                           random_state=seed)
    model.fit(edges.loc[train, features], edges.loc[train, "weak_label"])
    edges["rel"] = model.predict_proba(edges[features])[:, 1].astype(np.float32)
    threshold = float(edges.loc[train, "rel"].quantile(reject_quantile))
    edges["keep"] = edges.rel >= threshold
    return heldout, threshold, int(train.sum())
