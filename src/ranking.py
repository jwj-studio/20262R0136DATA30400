"""Fit and combine a listwise linear ranker and LightGBM LambdaRank."""
import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from .data import ARTIFACTS, load
from .features import build


def training_data(data):
    features, labels, weights = [], [], []
    truth = data["gold"][data["val"]]
    for i in range(2):
        tag = f"proxy{i}"
        pool = load(tag)
        features.append(build(data, pool, tag))
        labels.append(pool["candidates"] == truth[:, None])
        weights.append(np.where(data["arm"] == i, .8, 1.2))
    return tuple(np.stack(items) for items in (features, labels, weights))


def fit_linear(x, y, weight):
    keep = y.any(1)
    x, y, weight = x[keep].astype(float), y[keep], weight[keep]

    def objective(coef):
        scores = x @ coef
        loss = -((log_softmax(scores, axis=1) * y).sum(1) * weight).sum() + 4 * coef @ coef
        residual = (softmax(scores, axis=1) - y) * weight[:, None]
        gradient = np.einsum("ijk,ij->k", x, residual) + 8 * coef
        return loss, gradient

    result = minimize(objective, np.zeros(x.shape[2]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def fit(features, labels, weights):
    x = features.reshape(-1, 40, 61)
    y = labels.reshape(-1, 40)
    weight = weights.ravel()
    coef = fit_linear(x[:, 5:], y[:, 5:], weight)
    keep = y.any(1)
    ranker = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=95, learning_rate=.045, num_leaves=9,
        min_child_samples=65, reg_lambda=3, subsample=.9, subsample_freq=1,
        colsample_bytree=.8, n_jobs=5, verbosity=-1, random_state=83,
        lambdarank_truncation_level=12,
    )
    ranker.fit(x[keep].reshape(-1, 61), y[keep].astype(int).ravel(),
               group=[40] * keep.sum(), sample_weight=weight[keep].repeat(40))
    return coef, ranker.booster_


def load_rankers():
    text = (ARTIFACTS / "lambdarank.txt").read_text(encoding="utf-8")
    return np.load(ARTIFACTS / "linear.npy"), lgb.Booster(model_str=text)


def score(x, known, models):
    """Align scores to the fifth largest value among original ranks 6 through 28."""
    def anchor(values):
        return np.sort(values[:, :23], axis=1)[:, [-5]]

    coef, tree = models
    scores = tree.predict(x.reshape(-1, 61), num_threads=4).reshape(x.shape[:2])
    linear = x[:, 5:] @ coef
    baseline = anchor(scores[:, 5:])
    scores[:, 5:] = .6 * (linear - anchor(linear)) + .55 * (scores[:, 5:] - baseline) + baseline
    return scores - .35 * known
