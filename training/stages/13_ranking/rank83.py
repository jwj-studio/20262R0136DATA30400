"""Exp83: linear softmax ranker and LightGBM LambdaRank over the 40 candidates."""
from prior import *
import lightgbm as gb
from scipy.special import softmax,log_softmax
from scipy.optimize import minimize
import pandas as pd
def design(t):
 f=np.load(t+'short.npz');p=np.load(t+'prior.npz')
 a=f['x'].astype('f');known=f['rid']>=0;c=f['c']
 el=np.load(t+'el.npy');rv=np.load(t+'ref.npy')
 def norm(x,mask=None):
  if mask is None:mask=np.ones_like(x,bool)
  v=np.where(mask,x,0)
  y=np.where(mask,x-v.sum(1,keepdims=True)/mask.sum(1,keepdims=True),0.)
  return np.clip(y/np.sqrt((y*y).sum(1,keepdims=True)/mask.sum(1,keepdims=True)).clip(1e-6),-3,3)
 pos=np.broadcast_to(np.arange(40),c.shape)
 col=[np.where(pos<20,np.log(21/(1+pos)),0),pos<20,pos>=28,known]
 for j in [0,1,3,6,7,8,14,15,16,17,18,19]:col.append(norm(a[:,:,j]))
 for v in [el,a[:,:,9],a[:,:,10],a[:,:,12],rv]:
  x=norm(v,None if v is el else known)
  col.extend([x,np.maximum(x-1,0)])
 old=p['features']
 for j in [0,3,4,8,9,12,13,14,15,16,17]:
  col.append(np.pad(old[:,:,j],((0,0),(5,12))))
 arr=np.stack(col,2).astype('f')
 assert np.isfinite(arr).all()
 return c,arr,p['s']
def linear(x,y,weight):
 keep=y.any(1);xx=x[keep].astype(float);yy=y[keep];wt=weight[keep]
 def obj(t):
  s=xx@t
  return -((log_softmax(s,axis=1)*yy).sum(1)*wt).sum()+4*t@t,np.einsum('ijk,ij->k',xx,(softmax(s,axis=1)-yy)*wt[:,None])+8*t
 res=minimize(obj,np.zeros(x.shape[2]),method='L-BFGS-B',jac=True)
 assert res.success
 return res.x
def tree(x,y,weight):
 keep=y.any(1);xx=x[keep];yy=y[keep];k=x.shape[1]
 rank=gb.LGBMRanker(objective='lambdarank',n_estimators=95,learning_rate=.045,num_leaves=9,min_child_samples=65,reg_lambda=3,subsample=.9,subsample_freq=1,colsample_bytree=.8,n_jobs=5,verbosity=-1,random_state=83,lambdarank_truncation_level=12)
 rank.fit(xx.reshape(-1,x.shape[2]),yy.astype(int).ravel(),group=[k]*len(xx),sample_weight=weight[keep].repeat(k))
 return rank.booster_
def train(test):
 inputs=[design(t) for t in tags[:4 if test else 3]]
 C,X,S=map(list,zip(*inputs));P=np.stack(X[:2]);Y=np.stack(C[:2])==gold[va][None,:,None]
 weights=np.stack([np.where(arm==i,.8,1.2) for i in (0,1)])
 outs=[{} for _ in inputs]
 for start,model,key in [(5,linear,'lin'),(0,tree,'tree')]:
  for out,c in zip(outs,C):out[key]=np.full(c.shape,-999.)
  for a,h in ([(ii,None)] if test else folds):
   x=P[:,a,start:].reshape(-1,40-start,P.shape[-1]);y=Y[:,a,start:].reshape(-1,40-start)
   m=model(x,y,weights[:,a].ravel())
   if test:
    if start:np.save('linear83.npy',m)
    else:m.save_model('tree83.txt')
   for i in ([3] if test else range(3)):
    ix=slice(None) if test else h
    v=X[i][ix,start:]
    outs[i][key][ix,start:]=v@m if start else m.predict(v.reshape(-1,v.shape[-1])).reshape(v.shape[:2])
  print(key,'done',flush=True)
 for i in ([3] if test else range(3)):
  np.savez(tags[i]+'83.npz',c=C[i],s=S[i],**outs[i])
def predictions(f):
 c,s,lin,tr=[f[k] for k in ['c','s','lin','tree']]
 def fixed(v):return np.column_stack([c[:,:5],take(c[:,5:],e.order(v)[:,:5])])
 def free(v):return take(c,e.order(v)[:,:10])
 old=np.pad(s,((0,0),(0,12)),constant_values=-999)
 yield '77B',fixed(old)
 yield 'treeFree',free(tr)
 yield 'treeLock',fixed(tr[:,5:])
 yield 'linear',fixed(lin[:,5:])
 def center(v):
  v=v[:,5:];return v-np.sort(v[:,:23],axis=1)[:,[-5]]
 joint=.6*center(lin)+.55*center(tr)
 prior=s-np.sort(s,axis=1)[:,[-5]]
 for name,alpha in [('safe',.25),('blend',.55),('full',1.)]:
  v=joint.copy()
  v[:,:23]=alpha*v[:,:23]+(1-alpha)*prior
  v[:,23:]-=(1-alpha)*.45
  yield name,fixed(v)
  yield name+'28',fixed(v[:,:23])
  if name=='blend':
   freev=tr.copy();freev[:,5:]=v+np.sort(tr[:,5:28],axis=1)[:,[-5]]
   yield 'blendFree',free(freev)
def evaluate():
 pred=[dict(predictions(np.load(t+'83.npz'))) for t in tags[:3]]
 rows=[]
 for mode,idx in [('warm',arm),('cold',1-arm),('cold5',None)]:
  for key in pred[0]:
   p=pred[2][key] if idx is None else np.stack([j[key] for j in pred[:2]])[idx,ii]
   if key=='77B':
    old=p;assert np.array_equal(old,np.load(l/'oof77.npz')['77B'+mode])
   delta=hit(p).astype(int)-hit(old)
   rows.append([*e.measure(mode,key,old,p,gold[va]),[int(delta[h].sum()) for _,h in folds]])
 df=pd.DataFrame(rows,columns='mode name prev hits recall gain loss p changed folds'.split())
 df.to_csv('results83.csv',index=False)
 print(df.pivot(index='name',columns='mode',values='hits').to_string())
if __name__=='__main__':
 test='test' in sys.argv
 train(test)
 if not test:evaluate()
