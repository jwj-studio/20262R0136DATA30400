"""Exp72: review-to-review retrieval (BM25 + dense) mapped to product IDs."""
from settings import *
import pandas as pd
from sklearn.model_selection import KFold
import evaluate65 as e
def baseline(part):
 w=d/'review55';m=d/'mining61'
 f=np.load(d/'expand52'/part/'scored.npz')
 c=f['c'][:,:160];s=f['scores'][:,:160]+.20*np.load(w/f'{part}_mean55.npy')
 rank=e.order(s);j=rank[:,5:20]
 old=e.raw_roberta(part,c)
 z=np.load(m/f'{part}65_inputs.npz')
 a=np.full(c.shape,np.nan)
 assert np.array_equal(c[z['ri'],z['ci']],z['ids'])
 a[z['ri'],z['ci']]=np.load(m/f'{part}65.npy')
 if part=='test':
  theta=np.load(m/'calibration65.npy')
  v=e.xmat(j,s,old,a)@theta
 else:
  v=np.zeros(j.shape)
  for i,(tr,h) in enumerate(KFold(5,shuffle=True,random_state=42).split(va)):
   p=np.load(m/f'nested{i}.npz')
   assert np.array_equal(tr,p['learn'])
   ix=e.order(p['s'])[:,5:20]
   k=e.fit(e.xmat(ix,p['s'],old[tr],a[tr]),take(c[tr],ix)==gold[va[tr],None],'joint')
   v[h]=e.xmat(j[h],s[h],old[h],a[h])@k
 rank[:,5:20]=take(j,e.order(v))
 return take(c,rank[:,:20]),-np.sort(-v,axis=1)
def model(items,train):
 m=utils.BM25Retriever(k1=4.,b=1.,title_weight=3,store_weight=2,stopwords=True).fit(items)
 m.fit_review_idf(train)
 return m
def build(part,cat,t,test):
 start=time.monotonic()
 ix=np.arange(len(t)) if part=='test' else fit
 qs=test if part=='test' else [t[i] for i in va]
 qvec=np.load('test72vec.npy') if part=='test' else np.load('train72vec.npy')[va]
 docs=np.load('train72vec.npy')[ix]
 ref=[t[i] for i in ix]
 texts=[utils.query_text(x) for x in ref]
 base,sv=baseline(part)
 if part=='test':
  old=pd.read_csv(d/'mining61/submission65.csv',dtype=str,keep_default_na=False)
  assert np.array_equal(np.asarray([a['item_id'] for a in cat])[base[:,:10]],old.values[:,1:])
 else:assert (base[:,:10]==gold[va,None]).any(1).sum()==1529
 print(part,'base OK',flush=True)
 aug=cat.copy()
 for j,a in zip(ix,texts):
  k=gold[j];aug[k]=dict(cat[k],description=cat[k]['description']+' '+a)
 m=model(aug,ref)
 aug_ids,aug_s=m.search_instances(qs,top_k=100,idf_power=.75,chunk=128)
 del m,aug
 print(part,'aug',round(time.monotonic()-start),flush=True)
 m=model([dict(store='',title='',features='',description=x) for x in texts],ref)
 x=m.instance_query_matrix(qs,idf_power=.75)
 inv=np.full(50000,-1,np.int32);inv[gold[ix]]=np.arange(len(ix))
 candidates=[];features=[]
 for j in range(0,len(qs),128):
  a=(x[j:j+128]@m.doc_matrix_T).toarray()
  h=qvec[j:j+128]@docs.T
  aa=top(a,100);hh=top(h,100)
  rrf=utils.rrf([aa,hh],[.35,.65],k=60,c=30)[0]
  groups=[]
  for u,v,r in zip(base[j:j+128],gold[ix[rrf]],aug_ids[j:j+128]):
   g=list(dict.fromkeys([*u,*v]))[:26]
   groups.append(list(dict.fromkeys([*g,*r]))[:28])
  c=np.array(groups);candidates.append(c)
  ri=inv[c];ok=ri>=0
  vals=[]
  for score in [a,h]:
   vals.append(np.where(ok,take(score,ri.clip(0)),0))
  features.append(np.stack(vals,2))
  if j%2560==0:print(part,j,round(time.monotonic()-start),flush=True)
 c=np.vstack(candidates);feats=np.vstack(features)
 ri=inv[c];rid=np.where(ri>=0,ix[ri.clip(0)],-1)
 assert (np.diff(np.sort(c,axis=1))>0).all() and np.array_equal(c[:,:20],base)
 if part=='val':assert not np.isin(rid,va).any()
 tmp=Path(part+'pool.tmp.npz')
 np.savez(tmp,c=c,rid=rid,feat=feats,sv=sv,aug=aug_ids,aug_s=aug_s)
 tmp.replace(part+'pool.npz')
 print(part,'ready',int((rid[:,5:]>=0).sum()),round(time.monotonic()-start),flush=True)
if __name__=='__main__':
 cat,t,test=utils.load_data(root/'data/project_release')
 for part in sys.argv[1:]:build(part,cat,t,test)
