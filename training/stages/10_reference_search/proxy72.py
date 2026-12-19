"""Exp72: build proxy (held-out reference) pools of 28 candidates for ranker training."""
from settings import *
import pandas as pd
u=d/'warm67'
def order(a):return (-a).argsort(1,kind='stable')
def select(base,reference,aug):
 groups=[]
 for x,r,a in zip(base,reference,aug):
  v=list(dict.fromkeys([*x,*r]))[:26]
  groups.append(list(dict.fromkeys([*v,*a]))[:28])
 c=np.stack(groups)
 assert c.shape==(len(base),28)
 return c
def lookup(tag):
 f=np.load(u/(tag+'.npz'))
 a=np.full((len(va),50000),np.nan,np.float32)
 a[f['rows'],f['items']]=f['scores']
 return a
def build():
 split=np.load(u/'split67.npz')
 f=np.load(u/'pool69.npz');base=f['base']
 oof=np.load(u/'final71_oof.npz')['base'].mean(0)[0]
 ranking=order(oof)
 docs=take(base,ranking[:,:20])
 sv=take(oof,ranking[:,5:20])
 score=[lookup(name) for name in ['document70','roberta71','reference70']]
 inv=np.full(50000,-1,np.int32);inv[gold]=np.arange(len(gold))
 br=np.load(u/'bmref.npy',mmap_mode='r')
 dr=np.load(u/'review_bi69.npy',mmap_mode='r')
 for i in [0,1]:
  aug=np.load(u/f'aug68_{i}.npz')['c']
  c=select(docs,gold[f['rr'][i]],aug)
  # All entrants were scored in Exp71, including those present in the document top 80.
  assert all(set(row)<=set(orig) for row,orig in zip(c,f['joint'][i]))
  r=inv[c];r=np.where((r>=0)&split['mask'][i,r.clip(0)],r,-1)
  ok=r>=0
  assert np.array_equal((split['arm']==i),split['mask'][i,va])
  el=take(score[0],c);ro=take(score[1],c)
  ref=np.where(ok,take(score[2],r.clip(0)),np.nan)
  feat=np.stack([np.where(ok,take(v,r.clip(0)),0) for v in [br,dr]],2)
  assert np.isfinite(ref[ok]).all() and np.isfinite(el).all()
  tag=f'proxy{i}'
  np.savez(tag+'pool.npz',c=c,rid=r,feat=feat,sv=sv)
  np.save(tag+'el.npy',el)
  np.save(tag+'ref.npy',ref)
  np.save(tag+'initial.npy',ro)
  print(tag,'warm',sum(split['arm']==i),'extras',int((c[:,20:]==gold[va,None]).sum()))
def oldscores(part):
 import evaluate65 as e
 from pathlib import Path
 c=np.load(part+'pool.npz')['c']
 a=np.load(d/'expand52'/part/'scored.npz')['c'][:,:160]
 mat=e.raw_roberta(part,a)
 pred=[]
 for j in range(0,len(a),100):
  y=[]
  for root,start,l,r in [(b,j+2000 if part=='test' else j,0,100),(d/part,j,100,140),(d/'expand52'/part,j,140,160)]:
   z=np.load(root/f'scores/electra{start}.npz')
   assert np.array_equal(z['c'][:,:r-l],a[j:j+100,l:r])
   y.append(z['y'][:,:r-l,0])
  pred.append(np.hstack(y))
 idx=np.empty((len(c),20),int)
 for j,(row,source) in enumerate(zip(c,a)):
  loc={v:k for k,v in enumerate(source)}
  idx[j]=[loc[v] for v in row[:20]]
 el=np.load(part+'el.npy')
 el[:,:20]=take(np.vstack(pred),idx)
 ro=np.full(c.shape,np.nan,np.float32);ro[:,:20]=take(mat,idx)
 assert np.isfinite(el).all()
 np.save(part+'initial.npy',ro)
 np.save(part+'alldoc.npy',el)
if __name__=='__main__':build()
