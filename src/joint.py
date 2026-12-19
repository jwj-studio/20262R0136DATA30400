"""Full-data encoder adjustment, metadata pairing and cross-query competition."""
import numpy as np
from scipy.special import softmax
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def full_update(scores, pool, update):
    candidates = pool["candidates"]
    bonus = np.zeros_like(scores)
    for j in range(0, len(scores), 400):
        batch = slice(j, j + 400)
        ranks = np.zeros((len(candidates[batch]), 50000), dtype=np.float32)
        np.put_along_axis(ranks, update["dense"][batch], 10 / (10 + np.arange(100))[None, :], 1)
        bonus[batch] = np.take_along_axis(ranks, candidates[batch], axis=1)
    refined = scores + .24 * bonus
    boundary = np.argsort(-refined, axis=1, kind="stable")[:, 9:11]
    gap = -np.diff(np.take_along_axis(refined, boundary, axis=1), axis=1).ravel()
    active = np.flatnonzero(gap < .15)
    rows, cols = active.repeat(2), boundary[active].ravel()
    if not (np.array_equal(rows, update["rows"]) and np.array_equal(cols, update["columns"])):
        raise ValueError("The 10/11 boundary differs from the stored ELECTRA pairs")
    change = (update["logits"] - pool["document"][rows, cols]).reshape(-1, 2)
    refined[rows, cols] += ((change - change.mean(1, keepdims=True)).clip(-1, 1) * .07).ravel()
    return refined


def compare(query, reference):
    """Compute 6 time and 12 behavior features for the same-product classifier."""
    x = np.sort(query[:, :, 0] / 86400000, axis=1)
    y = np.sort(reference[:, :, 0] / 86400000, axis=1)
    size = np.lcm(x.shape[1], y.shape[1])
    distance = np.abs(x.repeat(size // x.shape[1], 1) - y.repeat(size // y.shape[1], 1)).mean(1)
    ks = np.zeros(len(x))
    for point in np.hstack([x, y]).T:
        diff = (x <= point[:, None]).mean(1) - (y <= point[:, None]).mean(1)
        ks = np.maximum(ks, np.abs(diff))
    scale = x.std(1) + y.std(1) + 60
    columns = [np.log1p(distance), ks, np.log1p(distance / scale), np.log(scale),
               np.log1p(abs(x[:, 0] - y[:, 0])), np.log1p(abs(x[:, -1] - y[:, -1]))]
    for j in range(1, 5):
        left, right = query[:, :, j], reference[:, :, j]
        if j >= 3:
            left, right = np.log1p(left), np.log1p(right)
        columns.extend([abs(left.mean(1) - right.mean(1)), abs(left.std(1) - right.std(1)),
                        np.minimum(left.mean(1), right.mean(1))])
    return np.stack(columns, axis=1)


def train_matcher(data):
    split = np.take_along_axis(data["train"], data["order"][:, :, None], axis=1)
    query, ref = split[:, :3], split[:, 3:]
    x = np.vstack([compare(query, np.roll(ref, shift, axis=0)) for shift in (0, 1, 7, 31)])
    network = MLPClassifier(hidden_layer_sizes=(32, 16), batch_size=256,
                            max_iter=35, early_stopping=True, random_state=42)
    return make_pipeline(StandardScaler(), network).fit(x, np.arange(len(x)) < len(query))


def competition(candidates, scores):
    """Penalize competing probability mass while excluding each query's own vote."""
    prob = softmax(scores / .65, axis=1)
    total = np.bincount(candidates.ravel(), weights=prob.ravel(), minlength=50000)
    return np.log1p(10 * np.maximum(0, total[candidates] - prob))


def joint_scores(data, pool, scores, model=None):
    if model is None:
        model = train_matcher(data)
    ref_ids = pool["ref_ids"]
    rows, cols = np.where(ref_ids >= 0)
    time, match = np.zeros_like(scores), np.zeros_like(scores)
    for start in range(0, len(rows), 20000):
        batch = slice(start, start + 20000)
        i, j = rows[batch], cols[batch]
        x = compare(data["test"][i], data["train"][ref_ids[i, j]])
        time[i, j] = np.clip(5.8 - x[:, 0] + 1.2 * (.8 - x[:, 1]), -2, 2)
        prob = model.predict_proba(x)[:, 1].clip(.002, .998)
        match[i, j] = np.clip(np.log(3 * prob / (1 - prob)), -3, 3)
    combined = scores + .15 * match + .08 * time
    return combined - .65 * competition(pool["candidates"], combined)
