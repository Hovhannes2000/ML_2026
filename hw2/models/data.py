"""Подвыборка, разбиения и доступный каталог Дзена."""

import csv
import gzip
import hashlib
import heapq
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd


def stable_key(user_id, seed, purpose):
    value = f"{purpose}/{seed}/{user_id}".encode()
    return int.from_bytes(hashlib.blake2b(value, digest_size=8).digest(), "big")


def read_rows(path):
    csv.field_size_limit(2**30)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        yield from csv.DictReader(stream)


def ratings(field):
    # В архиве ключи — целые идентификаторы в одинарных кавычках.
    return json.loads(field.replace("'", '"'))


@dataclass
class Sample:
    events: pd.DataFrame
    users: list
    archive_items: set
    archive_users: int
    archive_train_count: int
    eligible_users: int


def load_training(path, *, seed, size, min_history, min_likes, history_share, fit_share):
    heap, all_items = [], set()
    n_users = n_events = n_eligible = 0
    for row in read_rows(path):
        train = ratings(row["trainRatings"])
        if not set(train.values()) <= {0, 1}:
            raise ValueError("В trainRatings встретилась небинарная оценка")
        n_users += 1
        n_events += len(train)
        all_items.update(train)
        if len(train) < min_history or sum(train.values()) < min_likes:
            continue
        n_eligible += 1
        uid = int(row["userId"])
        priority = -stable_key(uid, seed, "sample")
        if len(heap) < size:
            heapq.heappush(heap, (priority, uid, train))
        elif priority > heap[0][0]:
            heapq.heapreplace(heap, (priority, uid, train))

    users, frames = [], []
    for u, (_, uid, train) in enumerate(sorted(heap, key=lambda entry: entry[1])):
        users.append(uid)
        ids = np.fromiter(map(int, train), dtype=np.int64)
        values = np.fromiter(train.values(), dtype=np.uint8)
        rng = np.random.default_rng(stable_key(uid, seed, "split"))
        order = rng.permutation(np.argsort(ids))
        n_history = int(len(ids) * history_share)
        n_fit = int(len(ids) * fit_share)
        part = np.repeat(["history", "fit", "validation"],
                         [n_history, n_fit, len(ids) - n_history - n_fit])
        frames.append(pd.DataFrame({"user": np.int32(u), "item": ids[order],
                                    "rating": values[order], "part": pd.Categorical(
                                        part, categories=["history", "fit", "validation"])}))
    return Sample(pd.concat(frames, ignore_index=True), users, all_items,
                  n_users, n_events, n_eligible)


def build_catalog(history, meta_path, min_views, body_chars):
    stats = history.groupby("item", sort=True)["rating"].agg(views="size", likes="sum")
    catalog = stats.loc[(stats.views >= min_views) & (stats.likes > 0)].copy()
    selected = set(catalog.index)
    texts = {}
    for row in read_rows(meta_path):
        item = int(row["itemId"])
        if item in selected:
            texts[item] = (row["title"].strip(), row["content"].strip()[:body_chars])
    meta = pd.DataFrame.from_dict(texts, orient="index", columns=["title", "body"])
    catalog[["title", "body"]] = meta.reindex(catalog.index).fillna("")
    return catalog


def encode_items(events, catalog):
    events["ci"] = catalog.index.get_indexer(events["item"]).astype(np.int32)


def load_test(path, sample):
    """Раскрываем testRatings только после фиксации всех выдач."""
    user_index = {uid: u for u, uid in enumerate(sample.users)}
    full_items = sample.archive_items.copy()
    n_test = 0
    frames = []
    for row in read_rows(path):
        test = ratings(row["testRatings"])
        n_test += len(test)
        full_items.update(test)
        uid = int(row["userId"])
        if uid in user_index:
            frames.append(pd.DataFrame({
                "user": np.int32(user_index[uid]),
                "item": np.fromiter(map(int, test), dtype=np.int64),
                "rating": np.fromiter(test.values(), dtype=np.uint8),
            }))
    selected_test = pd.concat(frames, ignore_index=True)
    train = sample.events
    audit = pd.DataFrame([
        [sample.archive_users, len(full_items), sample.archive_train_count, n_test],
        [len(sample.users), len(np.union1d(train["item"].unique(), selected_test["item"].unique())),
         len(train), len(selected_test)],
    ], index=["Весь архив", "Подвыборка"],
       columns=["Пользователи", "Объекты train ∪ test", "Оценки train", "Оценки test"])
    audit["Всего оценок"] = audit["Оценки train"] + audit["Оценки test"]
    return selected_test, audit


@dataclass
class Profile:
    seen: np.ndarray
    anchors: np.ndarray


def profiles(events, n_users):
    empty = np.empty(0, dtype=np.int32)
    result = [Profile(empty, empty) for _ in range(n_users)]
    for u, group in events.loc[events.ci >= 0].groupby("user", sort=False):
        items = group.ci.to_numpy()
        result[u] = Profile(np.sort(items), np.sort(items[group.rating.to_numpy() == 1]))
    return result


def observed_ratings(events, n_users):
    """Только явные оценки каталожных объектов, отдельно для каждого пользователя."""
    result = [{} for _ in range(n_users)]
    for u, group in events.loc[events.ci >= 0].groupby("user", sort=False):
        result[u] = dict(zip(group.ci, group.rating))
    return result
