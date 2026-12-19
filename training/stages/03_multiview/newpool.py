"""Exp40: build the 140-candidate multi-view pool with RRF."""
from pathlib import Path
import numpy as np,sys,os
d=Path(__file__).resolve().parent
b=d.parent/'36_bert_electra_only'
sys.path.insert(0,str(d.parents[1]))
import utils
part=sys.argv[1]
p=np.load(b/'pool.npz')
rows=p['va'] if part=='val' else np.arange(20000,39858)
orig=p['c'][rows]
target=d/part
target.mkdir(exist_ok=True)
source=d if part=='val' else target
bm=np.load(b/'bm.npz')['c'][rows]
old=np.load(b/'dense.npz')['c'][rows]
models=['base_avg','joint_soft_avg','latent_avg']
dense=[np.load(source/(a+'.npz'))['dense'] for a in models]
def fuse(arr,weights):
 return utils.rrf(arr,weights,k=200,c=60)[0]
avg=fuse([bm,dense[0]],[.5,.5])
comb=fuse([bm,old,*dense],[.40,.10,.20,.15,.15])
def extend(arr):
 return np.stack([list(dict.fromkeys([*x[:100],*y]))[:140] for x,y in zip(orig,arr)])
c=extend(comb)
assert c.shape==(len(rows),140) and (np.diff(np.sort(c),axis=1)>0).all() and c.min()>=0
if part=='val':
 gold=p['gold'][rows,None]
 for name,arr in [('original',orig),('avg',extend(avg)),('combined',c)]:
  print(name,[(arr[:,:k]==gold).any(1).mean() for k in (100,110,120,130,140)])
def ranks(arr):
 r=np.full((len(arr),140),201,np.int16)
 for i,row in enumerate(arr):
  m={v:k+1 for k,v in enumerate(row)}
  r[i]=[m.get(v,201) for v in c[i]]
 return r
rank=np.stack([ranks(arr) for arr in [orig,bm,old,*dense,avg,comb]],-1)
np.savez(target/'new.npz',c=c,rows=rows,rank=rank)
print('pool',part,c.shape)
