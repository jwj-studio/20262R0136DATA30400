"""Exp51: fit the attribute-feature ranker."""
from pathlib import Path
import sys,numpy as np,pandas as pd,lightgbm as lgb
from scipy.stats import binomtest
from sklearn.model_selection import KFold
d=Path(__file__).resolve().parent;w=d/'attr51';b=d.parent/'36_bert_electra_only'
p=np.load(b/'pool.npz');va,fit,g=p['va'],p['fit'],p['gold']
folds=list(KFold(5,shuffle=True,random_state=42).split(va))
def load(part):
 data=np.load(w/(part+'.npz'));X=data['X'];c=data['c'];rows=data['rows']
 if part!='fit':
  ref=np.load(d/part/'new.npz')
  assert np.array_equal(c,ref['c']) and np.array_equal(rows,ref['rows'])
 return X,c,rows
def baseline(part):
 alt=np.load(d/part/'alt.npy')
 pre=d/'category43'
 prev=np.load(pre/'exp43_oof.npy').mean(0) if part=='val' else np.load(pre/'exp43_final.npy')
 return alt,(alt+prev)*.5
def hit(s,labels):
 return np.take_along_axis(labels,(-s).argsort(1,kind='stable')[:,:10],1).any(1)
def compare(key,s,labels,ref):
 h=hit(s,labels);diff=h.astype(int)-ref
 w0,l=sum(diff>0),sum(diff<0)
 return [key,h.sum(),h.mean(),w0,l,w0-l,binomtest(w0,w0+l).pvalue if w0+l else 1,[int(diff[t].sum()) for _,t in folds]]
def run(part):
 X,c,r=load(part)
 if part=='val':
  assert np.array_equal(r,va)
  a,t,rows=load('fit')
  assert np.array_equal(rows,fit) and not np.intersect1d(g[fit],g[va]).size
  order=np.random.default_rng(51).random(t.shape).argsort(1)
  a=np.take_along_axis(a,order[:,:,None],axis=1)
  y=np.take_along_axis(t==g[fit,None],order,axis=1).astype('int32')
  assert (y.sum(1)==1).all()
  labels=c==g[va,None]
  alt,prev=baseline(part)
  ref=hit(prev,labels);assert ref.sum()==1517
  pos=X[labels];other=X[~labels]
  for title,sel in [('match',26),('conflict',27),('context',21),('phrase',34)]:
   print(title,'positive,negative',np.mean(pos[:,sel]>0),np.mean(other[:,sel]>0))
  res=[];detail=[]
 for key,cols in [('attr',slice(0,28)),('lex',slice(28,None)),('joint',slice(None))]:
  path=w/(key+'.txt')
  if part=='val':
   Z=a[:,:,cols].copy()
   model=lgb.LGBMRanker(objective='lambdarank',n_estimators=120,num_leaves=12,max_depth=5,learning_rate=.04,min_child_samples=120,reg_lambda=8.,random_state=51,deterministic=True,force_row_wise=True,verbose=-1,n_jobs=6)
   model.fit(Z.reshape(-1,Z.shape[-1]),y.ravel(),group=[y.shape[1]]*len(y))
   path.write_text(model.booster_.model_to_string(),encoding='utf8')
  model=lgb.Booster(model_str=path.read_text(encoding='utf8'))
  s=np.vstack([model.predict(Z.reshape(-1,Z.shape[-1]),num_threads=5).reshape(len(Z),-1) for Z in np.array_split(X[:,:,cols],max(1,len(X)//500))]).astype(np.float32)
  assert s.shape==c.shape and np.isfinite(s).all()
  np.save(w/(part+'_'+key+'.npy'),s)
  if part=='val':
   valid=labels.any(1)
   diff=(s[np.arange(len(c)),labels.argmax(1)][:,None]-s)[valid[:,None]&~labels]
   detail.append([key,(diff>0).mean()+.5*(diff==0).mean(),(diff==0).mean(),s.std()])
   for weight in [.05,.10,.20]:
    res.append(compare(f'{key}_{weight}',prev+weight*s,labels,ref))
   print(key,detail[-1],flush=True)
 if part=='val':
  pd.DataFrame(detail,columns=['method','pair','tie','std']).to_csv(w/'direct.csv',index=False)
  tab=pd.DataFrame(res,columns='method hits R10 gain loss net p folds'.split())
  tab.to_csv(w/'add.csv',index=False);print(tab.to_string(index=False))
if __name__=='__main__':run(sys.argv[1])

