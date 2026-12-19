"""Exp40: LambdaRank over the multi-view pool, several seeds."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,lightgbm as lgb
from scipy.stats import binomtest
from sklearn.model_selection import KFold
d=Path(__file__).resolve().parent
b=d.parent/'36_bert_electra_only';m=d.parent/'37_roberta'
sys.path.insert(0,str(d.parents[1]))
import utils
part=sys.argv[1];dest=d/part;alt='alt' in sys.argv
data=np.load(dest/'features.npz');pool=np.load(dest/'new.npz')
rows=pool['rows'];c=pool['c'];rk=pool['rank']
assert np.array_equal(data['c'],c) and np.array_equal(rows,data['rows'])
rare,attr,ret=data['rare'],data['attr'],data['ret']
def idx(x):return (-x).argsort(1,kind='stable')
def z(x):return (x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1e-6)
def ce(x):
 gap=x-x.max(1,keepdims=True);prob=np.exp(gap)
 return [x,z(x),prob/prob.sum(1,keepdims=True),gap,1/(11+idx(x).argsort(1))]
def load(j):
 off=j+(0 if part=='val' else 2000)
 def read(root,tag,start,sl,keys):
  with np.load(root/f'scores/{tag}{start}.npz') as u:
   assert np.array_equal(u['c'],c[j:j+100,sl])
   return tuple(u[k] for k in keys)
 e=np.hstack([read(root,'electra',i,s,['y'])[0] for root,i,s in [(b,off,slice(100)),(dest,j,slice(100,None))]])
 rob,flag=[np.hstack(x) for x in zip(read(m,'rob',off,slice(100),['s','flag']),read(dest,'rob',j,slice(100,None),['s','flag']))]
 assert (flag.sum(1)==70).all()
 return e,rob,flag
def feats(j,k,rich):
 e,rob,flag=cache[j]
 e=e[:,:k];flag=flag[:,:k].astype(bool)
 rob=np.where(flag,rob[:,:k],np.inf)
 rob=np.where(flag,rob,rob.min(1,keepdims=True)-1)
 e0=e[:,:,0];peak=e[:,:,:3].max(2)
 a=attr[j:j+100,:k];r=rare[j:j+100,:k];x=ret[j:j+100,:k]
 parts=[*ce(rob),flag,*ce(e0),(z(rob)+z(e0))/2,np.minimum(z(rob),z(e0)),x,z(x[:,:,2]),z(x[:,:,5]),a,peak,z(peak),peak-e0,e[:,:,3:].max(2),r]
 if rich:
  ranks=rk[j:j+100,:k,3:].astype(np.float32)
  parts+=[ranks,z(1/(ranks+60)),(ranks[:,:,:3]<=100).sum(2),z(peak)+z(rob),e[:,:,1]-e0,e[:,:,2]-e0,peak-rob]
 if alt:
  with np.load(dest/f'scores/alt{j}.npz') as u:
   assert np.array_equal(u['c'],c[j:j+100])
   mask=u['flag'];a2=u['s']
  a2=np.where(mask,a2,np.where(mask,a2,np.inf).min(1,keepdims=True)-1)
  parts.extend([mask,*ce(a2),np.maximum(rob,a2),np.minimum(rob,a2),(z(rob)+z(a2))*.5])
 f=np.dstack(parts).astype(np.float32)
 assert np.isfinite(f).all()
 return f
batches=range(0,len(c),100)
cache={j:load(j) for j in batches}
seeds=[42,7,123]
models=d/'rank_models';models.mkdir(exist_ok=True)
def path(key,seed,i):return models/f'{key}_{seed}_{i}.txt'
settings=[("alt",140,True)] if alt else [('wide',140,False),('rich',140,True),('medium',120,True),('fixed',100,True)]
if part=='val':
 p=np.load(b/'pool.npz');assert np.array_equal(p['va'],rows)
 gold=p['gold'][rows]
 labels=(c==gold[:,None]).astype(np.int32)
 folds=list(KFold(5,shuffle=True,random_state=42).split(rows))
 ref=pd.read_csv(m/'ranks.csv')
 orig=ref.exp37.to_numpy()<=10
 summary=[];tab=pd.DataFrame({'query_id':ref.query_id})
 def report(name,s):
  y=np.take_along_axis(labels,idx(s),1)
  rank=np.where(y.any(1),y.argmax(1)+1,201)
  tab[name]=rank
  hit=rank<=10;delta=hit.astype(int)-orig
  w,l=sum(delta>0),sum(delta<0)
  summary.append([name,hit.sum(),hit.mean(),w,l,w-l,binomtest(w,w+l).pvalue if w+l else 1,[int(delta[t].sum()) for _,t in folds],int((hit&~labels[:,:100].any(1)).sum())])
  print(summary[-1],flush=True)
  pd.DataFrame(summary,columns='method hits R10 gain loss net p folds recovered_outside100'.split()).to_csv(d/('alt_rank.csv' if alt else 'wide_rank.csv'),index=False)
  tab.to_csv(d/('alt_per_query.csv' if alt else 'wide_per_query.csv'),index=False)
 for key,k,rich in settings:
  x=np.vstack([feats(j,k,rich) for j in batches])
  def X(a):return x[a].reshape(-1,x.shape[-1])
  scores=[]
  for seed in seeds:
   s=np.zeros((len(rows),k),np.float32)
   for i,(tr,ev) in enumerate(folds):
    model=lgb.LGBMRanker(objective='lambdarank',n_estimators=150,learning_rate=.03,num_leaves=7,max_depth=3,min_child_samples=50,colsample_bytree=.8,reg_lambda=5.,random_state=seed+i,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
    model.fit(X(tr),labels[tr,:k].ravel(),group=[k]*len(tr))
    path(key,seed,i).write_text(model.booster_.model_to_string(),encoding='utf8')
    s[ev]=model.booster_.predict(X(ev)).reshape(-1,k)
   scores.append(s)
   report(key+str(seed),s)
  avg=np.mean(scores,0);report(key,avg);np.save(dest/(key+'.npy'),avg)
 wide,rich=[np.load(dest/(t+'.npy')) for t in ('wide','rich')]
 if alt:report('tri',(wide+rich+2*avg)/4)
 else:report('blend',(wide+rich)/2)
 assert np.array_equal(ref.query_id,pd.read_csv(d/'neural_ranks.csv').query_id)
else:
 catalog,train,test=utils.load_data(d.parents[1]/'data/project_release')
 ids=[v['item_id'] for v in catalog]
 assert len(test)==19858 and np.array_equal(rows,np.arange(20000,39858))
 def submit(key,s):
  assert np.isfinite(s).all() and len(s)==len(test)
  top=np.take_along_axis(c,idx(s)[:,:10],1)
  f=d/f'submission_40_{key}.csv';tmp=d/f'partial_40_{key}.csv'
  utils.write_submission(tmp,test,top,ids);utils.check_submission(tmp,test,set(ids))
  tmp.replace(f);print(key,len(s),hashlib.sha256(f.read_bytes()).hexdigest(),flush=True)
 for key,k,rich in settings[:2]:
  ms=[lgb.Booster(model_str=path(key,seed,i).read_text(encoding='utf8')) for seed in seeds for i in range(5)]
  scores=[]
  for j in batches:
   f=feats(j,k,rich);flat=f.reshape(-1,f.shape[-1])
   scores.append(np.mean([model.predict(flat,num_threads=6) for model in ms],0).reshape(-1,k))
  s=np.vstack(scores);np.save(dest/(key+'.npy'),s);submit(key,s)
 if alt:submit('tri',(np.load(dest/'wide.npy')+np.load(dest/'rich.npy')+2*s)/4)
 else:submit('blend',(np.load(dest/'wide.npy')+np.load(dest/'rich.npy'))/2)
print('complete')

