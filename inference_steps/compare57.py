"""Exp57: shared settings and ordering functions for context rescoring."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
d=Path(__file__).resolve().parents[1]
b=d.parent/'36_bert_electra_only'
w=d/'review55'
p=np.load(b/'pool.npz')
fit,va,gold=p['fit'],p['va'],p['gold']
assert not np.intersect1d(gold[fit],gold[va]).size
def order(x):return (-x).argsort(1,kind='stable')
def take(x,i):return np.take_along_axis(x,i,1)
