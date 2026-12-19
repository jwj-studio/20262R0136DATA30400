"""Paired five-fold development check of the pre-full-data ranker."""
import numpy as np
from sklearn.model_selection import KFold

from .data import load, select
from .features import build
from .ranking import score, fit, training_data


def evaluate(data):
    features, labels, weights = training_data(data)
    pools = [load(tag) for tag in ("proxy0", "proxy1", "val")]
    candidates = np.stack([p["candidates"] for p in pools])
    ref_ids = np.stack([p["ref_ids"] for p in pools])
    if np.isin(ref_ids[2], data["val"]).any():
        raise ValueError("Cold gallery contains development products")
    cold = build(data, pools[2], "val")
    predictions = np.zeros((3, len(cold), 10), dtype=int)
    for train, valid in KFold(5, shuffle=True, random_state=71).split(cold):
        models = fit(features[:, train], labels[:, train], weights[:, train])
        for i, matrix in enumerate([*features, cold]):
            result = score(matrix[valid], ref_ids[i, valid] >= 0, models)
            predictions[i, valid] = select(candidates[i, valid], result)
    query = np.arange(len(cold))
    truth = data["gold"][data["val"]]
    for name, index in [("Warm3", data["arm"]), ("Cold3", 1 - data["arm"]), ("Cold5", 2)]:
        hits = (predictions[index, query] == truth[:, None]).any(1).sum()
        print(f"83A {name}   {hits}/{len(query)}   Recall@10={hits / len(query):.4f}")
