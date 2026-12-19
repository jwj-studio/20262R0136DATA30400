"""Exp71: combine review-retrieval evidence with LambdaRank."""
from settings import *
from pool69 import inv,mask,pair_rank
import pandas as pd,lightgbm as lgb
from sklearn.model_selection import KFold
from scipy.stats import binomtest
import gc
f=np.load('pool69.npz')
z=data();arm=z['arm'];n=len(va)
use_rob='rob' in sys.argv
tag='final71' if use_rob else 'quick71'
def lookup(name):
 a=np.load(name+'.npz')
 mat=np.full((n,50000),np.nan,np.float32)
 mat[a['rows'],a['items']]=a['scores']
 return mat
ce=lookup('document70')
if use_rob:
 ro=lookup('roberta71')
 chosen=np.load('roberta71.npz')['chosen']
bce=lookup('reference70')
br=np.load('bmref.npy',mmap_mode='r')
dr=np.load('review_bi69.npy',mmap_mode='r')
def order(s):return (-s).argsort(axis=1,kind='stable')
def norm(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-4)
def ranks(v):
 j=order(v)
 return j.argsort(1)
def ret(table,c):
 ids=table['c'];s=table['s']
 scores=np.zeros(c.shape,np.float32)
 rank=np.zeros_like(scores)
 for j,(row,a) in enumerate(zip(c,ids)):
  m={int(i):h for h,i in enumerate(a)}
  p=np.array([m.get(int(i),len(a)) for i in row])
  rank[j]=np.where(p<len(a),1/(10+p),0)
  scores[j]=s[j,np.minimum(p,len(a)-1)]
 return [scores,norm(scores),rank]
def feat(c,bank,doc_only=False):
 x=take(ce,c)
 assert np.isfinite(x).all()
 parts=[x,norm(x),1/(10+ranks(x)),x-x.max(1,keepdims=True)]
 for name in ['base68','dense67']:parts.extend(ret(np.load(name+'.npz'),c))
 if use_rob:
  r0=take(ro,c)
  scored=chosen[bank,:,:32 if c.shape[1]==80 else 44]
  ok=np.array([np.isin(v,h) for v,h in zip(c,scored)])
  assert (ok.sum(1)==scored.shape[1]).all() and np.isfinite(r0[ok]).all()
  val=np.where(ok,r0,np.where(ok,r0,np.inf).min(1,keepdims=True)-1)
  parts.extend([ok,val,norm(val),val-val.max(1,keepdims=True),1/(10+ranks(val)),norm(x)+norm(val)])
 cut=len(parts)
 if doc_only or c.shape[1]==80:return np.stack(parts,2).astype(np.float32),[cut]
 ri=inv[c];good=(ri>=0)&mask[bank,ri.clip(0)]
 rr=ri.clip(0)
 assert np.array_equal(((c==gold[va,None])&good).any(1),((c==gold[va,None]).any(1))&(arm==bank))
 parts.extend(ret(np.load(f'aug68_{bank}.npz'),c))
 parts.extend([good])
 def add(mat):
  a=take(mat,rr).astype(np.float32)
  assert np.isfinite(a[good]).all()
  v=np.where(good,a,-1e6)
  high=v.max(1,keepdims=True)
  p=1/(10+ranks(v))
  parts.extend([np.where(good,a,0),np.where(good,a-high,0),np.where(good,p,0)])
 add(br);add(dr)
 mid=len(parts)
 add(bce)
 return np.stack(parts,2).astype(np.float32),[cut,mid,len(parts)]
def run():
 rows=[];pred={}
 folds=list(KFold(5,shuffle=True,random_state=71).split(va))
 for stage in ['base','extended']:
  if stage=='base':
   v=f['base'];X,ends=feat(v,0)
   V=v[None];X=X[None];names=['base']
  else:
   V=f['joint'];u,ends=feat(V[0],0);v,e=feat(V[1],1)
   assert ends==e
   X=np.stack([u,v]);del u,v
   names=['pool','retrieval','full']
  for name,k in zip(names,ends):
   pred[name]=[]
   for seed in [42,7,123]:
    scores=np.full(V.shape,np.nan,np.float32)
    for no,(a,h) in enumerate(folds):
     assert not np.intersect1d(va[a],va[h]).size
     # Both versions of a query stay in the same outer fold. Random permutation removes label position effects.
     trainx=X[:,a,:,:k].reshape(-1,V.shape[2],k)
     y=(V[:,a]==gold[va[a],None]).reshape(-1,V.shape[2]).astype('int32')
     rng=np.random.default_rng(seed+no)
     shuffle=rng.random(y.shape).argsort(1)
     y=take(y,shuffle)
     trainx=np.take_along_axis(trainx,shuffle[:,:,None],1)
     model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+no,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=5)
     model.fit(trainx.reshape(-1,k),y.ravel(),group=[V.shape[2]]*len(y))
     scores[:,h]=model.booster_.predict(X[:,h,:,:k].reshape(-1,k),num_threads=5).reshape(len(V),len(h),-1)
     if use_rob:
      Path('models71').mkdir(exist_ok=True)
      model.booster_.save_model(f'models71/{name}_{seed}_{no}.txt')
    assert np.isfinite(scores).all()
    pred[name].append(scores)
    print(name,seed,'done',flush=True)
   pred[name]=np.stack(pred[name])
  del X;gc.collect()
 np.savez(tag+'_oof.npz',**pred)
 summarize(pred,folds)
def summarize(pred,folds):
 rows=[];hits={};sensitivity=[]
 for name,arr in pred.items():
  v=f['base'][None] if name=='base' else f['joint']
  for seed,score in zip(['42','7','123','mean'],[*arr,arr.mean(0)]):
   chosen=np.take_along_axis(v,(-score).argsort(axis=2,kind='stable')[:,:,:10],2)
   assert np.all(np.diff(np.sort(chosen,axis=2),axis=2)>0)
   ok=(chosen==gold[va][None,:,None]).any(2)
   warm,cold=pair_rank(ok) if name!='base' else [ok[0]]*2
   sensitivity.append([name,seed,warm.sum(),cold.sum(),(warm.mean()+cold.mean())/2])
   if seed!='mean':continue
   hits[name]=np.stack([warm,cold])
   for mode,h in zip(['warm','cold'],[warm,cold]):
    delta=h.astype(int)-hits['base'][0];g,l=sum(delta>0),sum(delta<0)
    rows.append([name,mode,int(h.sum()),h.mean(),int(g),int(l),round(binomtest(g,g+l).pvalue,6) if g+l else 1,[int(delta[j].sum()) for _,j in folds]])
 df=pd.DataFrame(rows,columns='method scenario hit R10 gain loss p folds'.split())
 print(df.to_string(index=False))
 df.to_csv(tag+'.csv',index=False)
 pd.DataFrame(sensitivity,columns='method seed warm cold equal_mix'.split()).to_csv(tag+'_seeds.csv',index=False)
 np.savez(tag+'_hits.npz',**hits)
 risk=[]
 for name in hits:
  for prop in [0,.1,.2,.3,.4,.5,.6,.8,1]:
   mixed=np.array([prop,1-prop])@hits[name]
   diff=mixed-hits['base'][0]
   risk.append([name,prop,mixed.mean(),diff.mean(),diff.std(ddof=1)/np.sqrt(n)])
 pd.DataFrame(risk,columns='method warm_fraction expected_R10 delta paired_se'.split()).to_csv(tag+'_mix.csv',index=False)
 print('finish')
if __name__=='__main__':run()

