"""Analysis only (not on the final path): candidate recall for different pool sizes, written to expand.csv."""
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import binomtest
out=Path(__file__).resolve().parent
pool=np.load(out.parent/'36_bert_electra_only/pool.npz')
va=pool['va'];gold=pool['gold'][va]
base=pool['c'][va]
def union(a,b,k):
 return np.stack([list(dict.fromkeys([*x[:100],*y]))[:k] for x,y in zip(a,b)])
rows=[]
for k in [120,150,200]:
 ref=(base[:,:k]==gold[:,None]).any(1)
 for method in ['base_head','base_avg','joint_head','joint_avg','joint_soft_head','joint_soft_avg','latent_head','latent_avg','latent_only_avg']:
  b=np.load(out/(method+'.npz'))['hybrid']
  c=union(base,b,k)
  assert c.shape==(len(va),k) and (c>=0).all()
  hit=(c==gold[:,None]).any(1)
  w,l=sum(hit&~ref),sum(~hit&ref)
  rows.append([k,method,hit.sum(),hit.mean(),w,l,w-l,binomtest(w,w+l).pvalue if w+l else 1])
pd.DataFrame(rows,columns='K appended hits recall gain loss net p'.split()).to_csv(out/'expand.csv',index=False)
print('done')
