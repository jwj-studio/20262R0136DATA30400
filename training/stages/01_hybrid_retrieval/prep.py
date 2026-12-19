"""Shared preprocessing: text cleaning, product serialization and salient review-sentence selection."""
from pathlib import Path
import json,sys,math,hashlib,time,html,re,unicodedata
from collections import Counter,defaultdict
import torch,numpy as np
from transformers import AutoTokenizer,AutoConfig,AutoModelForSequenceClassification
out=Path(__file__).resolve().parent
o=out.parent
root=o.parent
sys.path.insert(0,str(root))
import utils
utils.set_seed(42)
catalog,train,test=utils.load_data(root/'data/project_release')
val=[train[i] for i in utils.make_splits(len(train),n_val=2000,seed=42)['val']]
SALIENCE_WORD_BUDGET=240
_HTML = re.compile(r"<[^>]+>")
_ASIN = re.compile(r"\[\[ASIN:[A-Z0-9]+\s+([^\]]+)\]\]")
_OTHER_BRACKET = re.compile(r"\[\[[A-Z]+:[^\]]*\]\]")
_SPACE = re.compile(r"\s+")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[a-z0-9]+")


def clean_ce_text(text, keep_asin_name=True):
    t = unicodedata.normalize("NFKC", html.unescape(text or ""))
    if keep_asin_name:
        t = _ASIN.sub(r" \1 ", t)
    t = _OTHER_BRACKET.sub(" ", t)
    t = _HTML.sub(" ", t)
    return _SPACE.sub(" ", t).strip()


def serialize_product_ce(item):
    parts = []
    store = clean_ce_text(item["store"], keep_asin_name=False)
    title = clean_ce_text(item["title"], keep_asin_name=False)
    feat = clean_ce_text(item["features"], keep_asin_name=False)
    desc = clean_ce_text(item["description"], keep_asin_name=False)
    if desc:
        dtoks = set(_WORD.findall(desc.lower()))
        if dtoks:
            ftoks = set(_WORD.findall(feat.lower()))
            ttoks = set(_WORD.findall(title.lower()))
            if (ftoks and len(dtoks & ftoks) / len(dtoks) >= 0.8) or (ttoks and len(dtoks & ttoks) / len(dtoks) >= 0.8):
                desc = ""
    if store:
        parts.append(f"Store: {store}")
    if title:
        parts.append(f"Title: {title}")
    if feat:
        parts.append(f"Features: {feat}")
    if desc:
        parts.append(f"Description: {desc}")
    return " | ".join(parts)


t0 = time.time()
cat_df = Counter()
title_tok_sets = []
prod_texts = []
for c in catalog:
    prod_texts.append(serialize_product_ce(c))
    title_tok_sets.append(set(_WORD.findall(utils.clean_text(c["title"]))))
    for tok in set(_WORD.findall(utils.product_text(c))):
        cat_df[tok] += 1

N_cat = len(catalog)
cat_idf = {tok: math.log((N_cat + 1.0) / (df + 1.0)) + 1.0 for tok, df in cat_df.items()}
default_idf = math.log(N_cat + 1.0)


def build_salience_query_ce(instance, word_budget=SALIENCE_WORD_BUDGET):
    revs_clean = [clean_ce_text(r["text"], keep_asin_name=True) for r in instance["reviews"]]
    rf = Counter()
    for rc in revs_clean:
        for tok in set(_WORD.findall(rc.lower())):
            rf[tok] += 1

    per_rev_sents = []
    for idx, (rc, r_obj) in enumerate(zip(revs_clean, instance["reviews"])):
        sents = [s.strip() for s in _SENT_SPLIT.split(rc) if s.strip()]
        if not sents:
            sents = [rc] if rc else [""]
        uv_mult = 1.25 if not r_obj.get("verified_purchase", True) else 1.0
        scored = []
        for s_pos, sent in enumerate(sents):
            words = sent.split()
            if not words:
                continue
            if len(words) > 70:
                sent = " ".join(words[:70])
                words = words[:70]
            toks = set(_WORD.findall(sent.lower()))
            sal = sum(cat_idf.get(t, default_idf) * (1.0 + (1.5 if rf[t] >= 2 else 0.0)) for t in toks)
            sal = (sal / (len(words) ** 0.5)) * uv_mult
            scored.append((sal, idx, s_pos, len(words), sent))
        per_rev_sents.append(scored)

    selected = defaultdict(list)
    used_words = 0
    leftovers = []
    for scored in per_rev_sents:
        if not scored:
            continue
        scored_desc = sorted(scored, key=lambda x: -x[0])
        top = scored_desc[0]
        if used_words + top[3] <= word_budget or used_words == 0:
            selected[top[1]].append((top[2], top[4]))
            used_words += top[3]
        leftovers.extend(scored_desc[1:])

    leftovers.sort(key=lambda x: -x[0])
    for sal, idx, s_pos, wlen, sent in leftovers:
        if used_words + wlen <= word_budget:
            selected[idx].append((s_pos, sent))
            used_words += wlen
        if used_words >= word_budget - 6:
            break

    blocks = []
    for idx in range(len(instance["reviews"])):
        if selected[idx]:
            selected[idx].sort(key=lambda x: x[0])
            blocks.append(" ".join(s for _, s in selected[idx]))
    return " | ".join(blocks)



