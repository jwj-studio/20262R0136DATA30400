"""Exp52: add category-GNN candidates to reach the 160-candidate pool."""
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
target=d/'expand52'/part
target.mkdir(exist_ok=True,parents=True)
source=d if part=='val' else d/part
bm=np.load(b/'bm.npz')['c'][rows]
old=np.load(b/'dense.npz')['c'][rows]
models=['base_avg','joint_soft_avg','latent_avg']
dense=[np.load(source/(a+'.npz'))['dense'] for a in models]
def fuse(arr,weights):
 return utils.rrf(arr,weights,k=200,c=60)[0]
avg=fuse([bm,dense[0]],[.5,.5])
comb=fuse([bm,old,*dense],[.40,.10,.20,.15,.15])
base=np.load(d/part/'new.npz')
assert np.array_equal(base['rows'],rows)
gnn=np.load(d/'full49/gnn_top.npy' if part=='val' else target/'gnn.npy')
hy=fuse([bm,gnn],[.5,.5])
c=np.stack([list(dict.fromkeys([*x,*y]))[:200] for x,y in zip(base['c'],hy)])
assert c.shape==(len(rows),200) and np.array_equal(c[:,:140],base['c']) and c.min()>=0 and (np.diff(np.sort(c),axis=1)>0).all()
if part=='val':
 hits=[int((c[:,:k]==p['gold'][rows,None]).any(1).sum()) for k in (140,160,180,200)]
 print('validation hits',hits)
 if not (hits==[1896,1919,1928,1932]): print('WARNING drift check pool52:31: differs from the original run', flush=True)
def ranks(arr):
 r=np.full((len(arr),200),201,np.int16)
 for i,row in enumerate(arr):
  m={v:k+1 for k,v in enumerate(row)}
  r[i]=[m.get(v,201) for v in c[i]]
 return r
rank=np.stack([ranks(arr) for arr in [orig,bm,old,*dense,avg,comb]],-1)
assert np.array_equal(rank[:,:140],base['rank'])
np.savez(target/'new.npz',c=c,rows=rows,rank=rank,hy=ranks(hy))
print('pool',part,c.shape)
