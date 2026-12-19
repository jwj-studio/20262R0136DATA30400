"""Generate the 37 retrieval, 8 time and 16 behavioral features."""
from itertools import combinations

import numpy as np


def normalize(values, mask=None):
    """Standardize within a query, ignoring items without a reference."""
    if mask is None:
        mask = np.ones_like(values, dtype=bool)
    count = mask.sum(1, keepdims=True).clip(min=1)
    mean = np.where(mask, values, 0).sum(1, keepdims=True) / count
    centered = np.where(mask, values - mean, 0.0)
    scale = np.sqrt((centered**2).sum(1, keepdims=True) / count)
    return np.clip(centered / scale.clip(min=1e-6), -3, 3)


def retrieval_features(pool):
    raw = pool["retrieval"].astype(np.float32)
    known = pool["ref_ids"] >= 0
    pos = np.broadcast_to(np.arange(40), known.shape)
    columns = [np.where(pos < 20, np.log(21 / (1 + pos)), 0), pos < 20,
               pos >= 28, known]
    # Original search ranks, reverse similarity, votes, graphs and review statistics.
    for j in (0, 1, 3, 6, 7, 8, 14, 15, 16, 17, 18, 19):
        columns.append(normalize(raw[:, :, j]))
    signals = [pool["document"], raw[:, :, 9], raw[:, :, 10], raw[:, :, 12], pool["review"]]
    for j, values in enumerate(signals):
        score = normalize(values, known if j else None)
        columns.extend([score, np.maximum(score - 1, 0)])
    # Earlier review and document matching evidence only covers positions 6 to 28.
    for feature in pool["prior"].transpose(2, 0, 1):
        columns.append(np.pad(feature, ((0, 0), (5, 12))))
    return np.stack(columns, axis=2).astype(np.float32)


def temporal(q, r):
    """Summarize separation and overlap between two sets of review dates in days."""
    gap = np.maximum(q.min(1) - r.max(1), r.min(1) - q.max(1))
    span = np.maximum(q.max(1), r.max(1)) - np.minimum(q.min(1), r.min(1))
    nearest = np.abs(q[:, :, None] - r[:, None, :]).min(axis=(1, 2))
    distance = np.abs(q.mean(1) - r.mean(1))
    spread = 90 + q.std(1) + r.std(1)
    median_gap = np.abs(np.median(q, axis=1) - np.median(r, axis=1))
    return np.stack([np.log1p(nearest), np.log1p(distance), np.log1p(np.maximum(gap, 0)),
                     np.log1p(distance / spread), np.log(spread), np.log1p(median_gap),
                     np.log(30 + span), gap < 0], axis=1)


def behavior(q, r):
    left, right = q.mean(1), r.mean(1)
    sd_left, sd_right = q.std(1), r.std(1)
    difference = np.abs(left - right)
    return np.concatenate([difference, np.abs(sd_left - sd_right),
                           difference / (1 + sd_left + sd_right),
                           np.minimum(left, right)], axis=1)


def unpack(rows):
    values = rows[:, :, 1:].astype(np.float32)
    values[:, :, 1] *= 3
    values[:, :, 2:] = np.log1p(rows[:, :, 3:])
    return rows[:, :, 0] / 86400000, values


def metadata_features(query, reference, ref_ids):
    """Match 3 query reviews against 2 reference reviews, averaging at inference."""
    q_time, q_attr = unpack(query)
    r_time, r_attr = unpack(reference)
    rows, cols = np.where(ref_ids >= 0)
    dates = np.zeros((*ref_ids.shape, 8), dtype=np.float32)
    attrs = np.zeros((*ref_ids.shape, 16), dtype=np.float32)
    pairs = list(combinations(range(5), 2))
    for start in range(0, len(rows), 30000):
        sl = slice(start, start + 30000)
        i, j = rows[sl], cols[sl]
        k = ref_ids[i, j]
        a, b = q_time[i], r_time[k]
        x, y = q_attr[i], r_attr[k]
        if query.shape[1] == 3:
            dates[i, j] = temporal(a, b)
            attrs[i, j] = behavior(x, y)
            continue
        time_sum, attr_sum = 0, 0
        for m, triple in enumerate(combinations(range(5), 3)):
            for shift in (0, 3, 7):
                time_sum += temporal(a[:, triple], b[:, pairs[(m + shift) % 10]])
            attr_sum += behavior(x[:, triple], y[:, pairs[(m + 3) % 10]])
        dates[i, j] = time_sum / 30
        attrs[i, j] = attr_sum / 10
    center = np.array([5.66, 6.46, 4.43, 1.07, 6.09, 6.48, 7.16, .30])
    scale = np.array([2, 1.5, 3, 1, .8, 1.5, 1, .5])
    return np.where(ref_ids[:, :, None] >= 0, (dates - center) / scale, 0), attrs


def build(data, pool, tag):
    train = data["train"]
    if tag.startswith("proxy"):
        split = np.take_along_axis(train, data["order"][:, :, None], axis=1)
        query, reference = split[data["val"], :3], split[:, 3:]
    else:
        query = data["test"] if tag == "test" else train[data["val"]]
        reference = train
    idx = pool["ref_ids"].astype(int)
    i, j = np.where(idx >= 0)
    if not np.array_equal(data["gold"][idx[i, j]], pool["candidates"][i, j]):
        raise ValueError("Reference and product indices do not agree")
    result = np.dstack([retrieval_features(pool), *metadata_features(query, reference, idx)])
    if result.shape[2] != 61 or not np.isfinite(result).all():
        raise ValueError("Invalid feature matrix")
    return result.astype(np.float32)
