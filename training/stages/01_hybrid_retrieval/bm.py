"""Exp36 retrieval: tuned BM25 over the catalog (title x3, store x2, review IDF); top-200 candidates to bm.npz."""
from pathlib import Path
import sys,numpy as np,time
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root))
import utils
cat,t,test=utils.load_data(root/'data/project_release')
fit=utils.make_splits(len(t),n_val=2000,seed=42)['fit']
m=utils.BM25Retriever(k1=4.,b=1.,title_weight=3,store_weight=2,stopwords=True).fit(cat)
m.fit_review_idf([t[i] for i in fit])
allq=t+test
print('BM25 ready',flush=True)
for i in range(0,len(allq),2000):
    path=out/f'bm{i}.npz'
    if not path.exists():
        x=m.instance_query_matrix(allq[i:i+2000],idf_power=.75)
        c,s=m.search_matrix(x,top_k=200,chunk=128)
        np.savez(path,c=c,s=s)
    print(i,flush=True)
with np.load(out/'bm0.npz') as z:assert z['c'].shape==(2000,200)
np.savez(out/'bm.npz',**{key:np.concatenate([np.load(out/f'bm{i}.npz')[key] for i in range(0,len(allq),2000)]) for key in ['c','s']})
print('done')
