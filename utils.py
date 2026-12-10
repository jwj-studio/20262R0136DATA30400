"""
utils.py — shared helpers for the DATA304 final project
"Which Product Are These Reviews About?"

Conventions
-----------
* A product is referred to by its row index in catalog.json (0 .. 49,999).
  item_ids[i] converts an index back to the "Ixxxxx" string.
* A *run* is the output of a retriever for a list of queries:
      topk   : int32   [n_queries, K]  catalog indices, best first
      scores : float32 [n_queries, K]  retriever scores (higher = better)
"""
import csv
import html
import json
import os
import random
import re
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

# On SageMaker only /home/ec2-user/SageMaker survives a STOP: keep downloaded models there.
# (must run before transformers is imported, so import utils first in every notebook)
if Path("/home/ec2-user/SageMaker").exists():
    os.environ.setdefault("HF_HOME", "/home/ec2-user/SageMaker/hf")

SEED = 42
TOP_K = 10

DATA_DIR = Path(os.environ.get("DATA304_DATA", "data"))
OUT_DIR = Path(os.environ.get("DATA304_OUT", "outputs"))
RUN_DIR = OUT_DIR / "runs"
SUB_DIR = OUT_DIR / "submissions"

# Case-study cells print review text only when SHOW_REVIEWS=1 (project rule: review text
# must not be sent to external LLM services, so it is hidden from automated runs and logs).
SHOW_REVIEWS = os.environ.get("SHOW_REVIEWS", "0") == "1"


# =============================================================================
# Reproducibility
# =============================================================================
def set_seed(seed=SEED):
    """Fix random seeds for Python, NumPy and PyTorch (project guideline)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# =============================================================================
# Data loading
# =============================================================================
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_data(data_dir=DATA_DIR):
    """
    Returns:
        catalog (list[dict]) : item_id, title, store, features, description   (50,000)
        train   (list[dict]) : query_id, item_id, category_path, reviews (5)  (20,000)
        test    (list[dict]) : query_id, reviews (5)                          (19,858)
    """
    data_dir = Path(data_dir)
    catalog = load_json(data_dir / "catalog.json")
    train = load_json(data_dir / "train_gold.json")
    test = load_json(data_dir / "test_queries.json")
    return catalog, train, test


# =============================================================================
# Text preprocessing
# =============================================================================
# reviews contain HTML (<br />) and media placeholders such as [[VIDEOID:...]]
_TAG = re.compile(r"<[^>]+>|\[\[[A-Z]+:[^\]]*\]\]")
_SPACE = re.compile(r"\s+")


def clean_text(text):
    text = _TAG.sub(" ", html.unescape(text or ""))
    return _SPACE.sub(" ", text).strip().lower()


def product_text(item, title_weight=1, store_weight=1):
    """
    One document = title + store + features + description of one product.
    Repeating title/store gives them higher weight in BM25.
    """
    parts = ([item["title"]] * title_weight + [item["store"]] * store_weight
             + [item["features"], item["description"]])
    return clean_text(" ".join(p for p in parts if p))


def query_text(instance, max_words_per_review=None):
    """
    One query = the five reviews of one instance, concatenated.
    max_words_per_review cuts each review first (used for BERT's 512-token limit).
    """
    texts = [clean_text(r["text"]) for r in instance["reviews"]]
    if max_words_per_review is not None:
        texts = [" ".join(t.split()[:max_words_per_review]) for t in texts]
    return " ".join(texts)


# =============================================================================
# BM25
# =============================================================================
class BM25Retriever:
    """
    BM25 over product metadata, implemented with sparse matrices.

        BM25(q, d) = sum_{t in q} w_q(t) * IDF(t) * f(t,d)(k1+1) / (f(t,d) + k1(1 - b + b|d|/avgdl))
        IDF(t)     = log((N - n(t) + 0.5) / (n(t) + 0.5) + 1)

    Every document is turned into one row of BM25 weights in advance, so scoring all
    50,000 products for a query is a single sparse matrix product.

    Args:
        k1          : term-frequency saturation
        b           : document-length normalisation (0 = none, 1 = full)
        title_weight: how many times the title is repeated in the document
        query_tf    : weight of a query term, "raw" (its count) or "log" (1 + log count)
        stopwords   : remove English stopwords ("the", "and", "it", ...)
    """

    def __init__(self, k1=1.5, b=0.75, title_weight=1, store_weight=1, query_tf="raw", stopwords=True):
        self.k1, self.b = k1, b
        self.title_weight, self.store_weight, self.query_tf = title_weight, store_weight, query_tf
        self.stopwords = stopwords
        self.vectorizer = CountVectorizer(
            token_pattern=r"[a-z0-9]+",                     # lowercase letters and digits
            stop_words=list(ENGLISH_STOP_WORDS) if stopwords else None,
            dtype=np.int32,
        )

    def fit(self, catalog):
        """Tokenise the catalog once and build the BM25 document matrix."""
        docs = [product_text(c, self.title_weight, self.store_weight) for c in catalog]
        self.tf = self.vectorizer.fit_transform(docs).tocsr().astype(np.float32)   # raw counts f(t,d)
        return self.reweight(self.k1, self.b)

    def reweight(self, k1, b):
        """Change k1 / b without tokenising again (used for the parameter search)."""
        self.k1, self.b = k1, b
        tf = self.tf
        n_docs = tf.shape[0]
        doc_len = np.asarray(tf.sum(axis=1)).ravel()                      # |d|
        df = np.asarray((tf > 0).sum(axis=0)).ravel()                     # n(t)
        idf = np.log((n_docs - df + 0.5) / (df + 0.5) + 1.0).astype(np.float32)

        # row index of every non-zero entry, to look up the length of its document
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        norm = k1 * (1.0 - b + b * doc_len[rows] / doc_len.mean())
        w = tf.copy()
        w.data = tf.data * (k1 + 1.0) / (tf.data + norm)                  # TF part
        self.doc_matrix_T = (w @ sp.diags(idf)).T.tocsr()                # [vocab, n_docs]
        return self

    def params(self):
        return {"k1": self.k1, "b": self.b, "title_weight": self.title_weight,
                "store_weight": self.store_weight, "query_tf": self.query_tf,
                "stopwords": self.stopwords}

    def search(self, query_texts, top_k=200, chunk=500):
        """Return a run (topk indices, scores) for a list of query texts."""
        q = self.vectorizer.transform(query_texts).tocsr().astype(np.float32)
        if self.query_tf == "log":
            q.data = 1.0 + np.log(q.data)
        return self.search_matrix(q, top_k, chunk)

    # -------------------------------------------------------------------------
    # Review-aware query weighting
    #   w_q(t) = (1 + log n_rev(t)) * idf_rev(t) ** power
    #   n_rev(t)   : in how many of the instance's reviews the term appears (1..5)
    #   idf_rev(t) : log((N + 1) / (df(t) + 1)) over N review instances; low for words that
    #                almost every review set contains ("great", "love", "quality", ...)
    # -------------------------------------------------------------------------
    def fit_review_idf(self, instances):
        """Count, over many review instances (train + test reviews are allowed), how common each term is."""
        X = self.vectorizer.transform([query_text(x) for x in instances]).tocsr()
        df = np.asarray((X > 0).sum(axis=0)).ravel()
        self.review_idf = np.log((X.shape[0] + 1) / (df + 1)).astype(np.float32)
        return self

    def instance_query_matrix(self, instances, idf_power=0.5):
        texts, owner = [], []
        for i, x in enumerate(instances):
            for r in x["reviews"]:
                texts.append(clean_text(r["text"]))
                owner.append(i)
        present = self.vectorizer.transform(texts).tocsr().astype(np.float32)
        present.data[:] = 1.0                                             # term appears in this review
        # sum the review rows of each instance -> number of reviews containing the term
        owner_matrix = sp.csr_matrix((np.ones(len(owner), np.float32), (owner, np.arange(len(owner)))),
                                     shape=(len(instances), len(owner)))
        q = (owner_matrix @ present).tocsr()
        q.data = 1.0 + np.log(q.data)
        return (q @ sp.diags(self.review_idf ** idf_power)).tocsr()

    def search_instances(self, instances, top_k=200, idf_power=0.5, chunk=500):
        """Like search(), but builds the query from the reviews with review-aware weighting."""
        return self.search_matrix(self.instance_query_matrix(instances, idf_power), top_k, chunk)

    def search_matrix(self, q, top_k=200, chunk=500):
        """Score every product for each row of a query-term weight matrix q [n_queries, vocab]."""
        topk = np.zeros((q.shape[0], top_k), dtype=np.int32)
        scores = np.zeros((q.shape[0], top_k), dtype=np.float32)
        for s in range(0, q.shape[0], chunk):                              # chunks keep memory small
            S = (q[s:s + chunk] @ self.doc_matrix_T).toarray()              # [chunk, n_docs]
            topk[s:s + chunk], scores[s:s + chunk] = topk_from_scores(S, top_k)
        return topk, scores

    def score_candidates(self, q, candidates):
        """Exact BM25 score for each (query i, candidates[i, j]) pair without dense [N, 50k] expansion."""
        doc_rows = self.doc_matrix_T.T.tocsr()                              # [n_docs, vocab]
        out = np.zeros(candidates.shape, dtype=np.float32)
        for i in range(len(candidates)):
            out[i] = (q[i] @ doc_rows[candidates[i]].T).toarray().ravel()
        return out


def topk_from_scores(S, top_k):
    """Exact top-k of a dense score matrix, sorted by score (ties broken by index, deterministic)."""
    S = np.asarray(S)
    if S.ndim != 2 or not 1 <= top_k <= S.shape[1]:
        raise ValueError("Expected a score matrix and 1 <= top_k <= number of products.")
    indices = np.empty((len(S), top_k), dtype=np.int32)
    cutoff_pos = S.shape[1] - top_k
    for i, row in enumerate(S):
        cutoff = np.partition(row, cutoff_pos)[cutoff_pos]
        higher = np.flatnonzero(row > cutoff)
        tied = np.flatnonzero(row == cutoff)[:top_k - len(higher)]
        candidates = np.concatenate((higher, tied))
        indices[i] = candidates[np.lexsort((candidates, -row[candidates]))]
    return indices, np.take_along_axis(S, indices, axis=1).astype(np.float32)


# =============================================================================
# Evaluation
# =============================================================================
def recall_at_k(topk, gold, ks=(1, 10, 100)):
    """Each query has exactly one correct product, so Recall@k = share of queries whose gold is in the top k."""
    hit = topk == np.asarray(gold)[:, None]
    return {k: float(hit[:, :k].any(axis=1).mean()) for k in ks if k <= topk.shape[1]}


def gold_ranks(topk, gold):
    """1-based rank of the gold product in each row (0 = not retrieved)."""
    hit = topk == np.asarray(gold)[:, None]
    return np.where(hit.any(1), hit.argmax(1) + 1, 0)


def print_metrics(name, topk, gold, ks=(1, 10, 100)):
    m = recall_at_k(topk, gold, ks)
    print(f"\n=== {name} ===")
    print(f"Queries evaluated: {len(gold)}")
    print(" | ".join(f"Recall@{k}: {v:.4f}" for k, v in m.items()))
    return m


# =============================================================================
# Validation split (used from P2 on)
# =============================================================================
def make_splits(n_train, n_val=2000, seed=SEED):
    """
    Hold out n_val training instances (= n_val products, since every instance is a different product).
    Returns {"fit": indices used for training, "val": held-out indices}.
    """
    perm = np.random.default_rng(seed).permutation(n_train)
    return {"val": np.sort(perm[:n_val]), "fit": np.sort(perm[n_val:])}


# =============================================================================
# Saving runs
# =============================================================================
def save_run(name, topk, scores):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RUN_DIR / f"{name}.npz", topk=topk, scores=scores)
    print(f"saved run -> {RUN_DIR / name}.npz  shape={topk.shape}")


def load_run(name):
    z = np.load(RUN_DIR / f"{name}.npz")
    return z["topk"], z["scores"]


# =============================================================================
# Submission (same format and checks as the provided dummy_baseline.ipynb)
# =============================================================================
def write_submission(path, test, topk, item_ids):
    topk = np.asarray(topk)
    if topk.ndim != 2 or topk.shape[0] != len(test) or topk.shape[1] < TOP_K:
        raise ValueError("Expected one prediction row per query with at least 10 columns.")
    topk = topk[:, :TOP_K]
    if not np.issubdtype(topk.dtype, np.integer):
        raise ValueError("Product indices must be integers.")
    if np.any(topk < 0) or np.any(topk >= len(item_ids)):
        raise ValueError("Product index outside the catalog.")
    if np.any(np.diff(np.sort(topk, axis=1), axis=1) == 0):
        raise ValueError("Each query needs 10 distinct products.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for inst, row in zip(test, topk):
            out = {"query_id": inst["query_id"]}
            out.update({f"item_id_{r}": item_ids[j] for r, j in enumerate(row[:TOP_K], start=1)})
            writer.writerow(out)
    check_submission(path, test, set(item_ids))
    print(f"saved submission -> {path}")


def check_submission(path, test, valid_ids):
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    assert reader.fieldnames == ["query_id"] + [f"item_id_{r}" for r in range(1, TOP_K + 1)]
    assert [r["query_id"] for r in rows] == [t["query_id"] for t in test]
    for r in rows:
        ids = [r[f"item_id_{k}"] for k in range(1, TOP_K + 1)]
        assert len(set(ids)) == TOP_K and all(i in valid_ids for i in ids)


# =============================================================================
# Case study
# =============================================================================
def show_example(instance, topk_row, catalog, gold=None, top_n=3, max_chars=160):
    """Print the reviews and the top retrieved products. Only with SHOW_REVIEWS=1 (see above)."""
    if not SHOW_REVIEWS:
        print("(review text hidden: set SHOW_REVIEWS=1 and run this cell yourself)")
        return
    print("Reviews:")
    for r in instance["reviews"]:
        t = clean_text(r["text"])
        print(f"  - ({r['rating']:.0f}*) {t[:max_chars]}{'...' if len(t) > max_chars else ''}")
    if gold is not None:
        print(f"Gold: {catalog[gold]['item_id']} | {catalog[gold]['title'][:max_chars]}")
    print(f"Top-{top_n} retrieved:")
    for r, j in enumerate(topk_row[:top_n], start=1):
        mark = "  <-- gold" if gold is not None and j == gold else ""
        print(f"  {r}. {catalog[j]['item_id']} | {catalog[j]['title'][:max_chars]}{mark}")


# =============================================================================
# Fusion, Assignment & Statistical Comparison
# =============================================================================
def rrf(ranked_lists, weights, k=100, c=60):
    """Reciprocal Rank Fusion over multiple [n_queries, K] index arrays."""
    n = len(ranked_lists[0])
    fused = np.zeros((n, k), dtype=np.int32)
    fused_scores = np.zeros((n, k), dtype=np.float32)
    for i in range(n):
        score = {}
        for run, w in zip(ranked_lists, weights):
            for rank, row in enumerate(run[i], start=1):
                score[int(row)] = score.get(int(row), 0.0) + w / (c + rank)
        best = sorted(score.items(), key=lambda x: (-x[1], x[0]))[:k]
        fused[i, :len(best)] = [row for row, _ in best]
        fused_scores[i, :len(best)] = [s for _, s in best]
    return fused, fused_scores


def capacity_sinkhorn(cands, logits, n_items, T=1.0, iters=50, miss_logit=None, banned_items=None):
    """
    Capacity-constrained Sinkhorn assignment over candidate matrices [N, K].
    Row sum = 1 (each query selects one product or the dummy miss bucket).
    Column sum <= 1 (each product can absorb at most 1 unit of probability mass across queries).
    """
    z = np.asarray(logits, dtype=np.float64) / float(T)
    K = cands.shape[1]
    if banned_items is not None:
        mask = np.isin(cands, banned_items)
        z = np.where(mask, -1e9, z)
    if miss_logit is not None:
        miss_col = np.full((len(z), 1), float(miss_logit), dtype=np.float64)
        z_ext = np.concatenate([z, miss_col], axis=1)
    else:
        z_ext = z

    z_ext = z_ext - z_ext.max(axis=1, keepdims=True)
    P = np.exp(z_ext)
    P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)
    P_orig = P[:, :K].copy()

    for _ in range(iters):
        col = np.bincount(cands.ravel(), weights=P[:, :K].ravel(), minlength=n_items)
        scale = np.minimum(1.0, 1.0 / np.maximum(col, 1e-12))
        P[:, :K] *= scale[cands]
        P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-12)

    return P[:, :K].astype(np.float32), P_orig.astype(np.float32)


def compare_recall10(topk_new, topk_ref, gold, n_boot=2000, seed=SEED):
    """Paired Recall@10 comparison: gained, lost, net, delta and 95% bootstrap CI."""
    hit_new = (topk_new[:, :10] == np.asarray(gold)[:, None]).any(axis=1).astype(np.int32)
    hit_ref = (topk_ref[:, :10] == np.asarray(gold)[:, None]).any(axis=1).astype(np.int32)
    diff = hit_new - hit_ref
    gained = int((diff == 1).sum())
    lost = int((diff == -1).sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot_deltas = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot_deltas, [2.5, 97.5])
    return {
        "r10_ref": float(hit_ref.mean()),
        "r10_new": float(hit_new.mean()),
        "delta": float(diff.mean()),
        "gained": gained,
        "lost": lost,
        "net": gained - lost,
        "ci95": (float(lo), float(hi)),
    }
