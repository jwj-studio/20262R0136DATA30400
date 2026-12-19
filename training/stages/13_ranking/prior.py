"""Exp83: prior ranking evidence and candidate coverage for the shortlist."""
from settings import *
import os
home=Path(__file__).resolve().parent
import evaluate77 as e
os.chdir(home)
from sklearn.model_selection import KFold
w=d/'expand72';l=w/'review73'
arm=e.arm;ii=np.arange(len(va))
tags=['proxy0','proxy1','val','test']
folds=list(KFold(5,shuffle=True,random_state=71).split(va))
def hit(a):return (a==gold[va,None]).any(1)
def analyze():
 import pandas as pd
 H=np.stack([np.load(tag+'hits.npy') for tag in tags[:2]])
 C=np.stack([np.load(tag+'short.npz')['c'] for tag in tags[:2]])
 rows=[]
 for label,idx in [('warm',arm),('cold',1-arm),('cold5',None)]:
  h=H[idx,ii] if idx is not None else np.load('valhits.npy')
  c=C[idx,ii] if idx is not None else np.load('valshort.npz')['c']
  assert np.array_equal(hit(c[:,:28]),h[:,0])
  h=np.column_stack([h,hit(c)])
  for n,v in zip(['28','78','79','160','81','82','80','union','40'],h.T):
   rows.append([label,n,v.sum(),(v&~h[:,0]).sum(),(v&~h[:,0]&~h[:,6]).sum()])
 f=pd.DataFrame(rows,columns=['mode','pool','hits','outside28','outside28and80'])
 f.to_csv('coverage.csv',index=False);print(f.to_string(index=False))
def baseline():
 inp=[e.feature_set(t,77) for t in tags];os.chdir(home)
 pc=np.stack([f[0] for f in inp[:2]])
 target=pc[:,:,5:]==gold[va][None,:,None]
 weight=np.stack([np.where(arm==i,.8,1.2) for i in (0,1)])
 cfg=np.load(l/'params77.npz')
 out=[np.zeros(f[0][:,5:].shape) for f in inp]
 for name in ['74','76']:
  x=[e.transform(f,name) for f in inp];px=np.stack(x[:2]);k=px.shape[-1]
  for a,h in folds:
   co=e.fit_model(px[:,a].reshape(-1,23,k),target[:,a].reshape(-1,23),weight[:,a].ravel(),k)
   for j in range(3):out[j][h]+=.5*(x[j][h]@co)
  out[3]+=.5*(x[3]@cfg[name])
 preds=[]
 for tag,f,s in zip(tags,inp,out):
  c=f[0];assert np.array_equal(c,np.load(tag+'short.npz')['c'][:,:28])
  pred=np.column_stack([c[:,:5],take(c[:,5:],e.order(s)[:,:5])])
  preds.append(pred)
  np.savez(tag+'prior.npz',s=s,pred=pred,features=e.transform(f,'76'))
 old=np.load(l/'oof77.npz')
 for name,idx in [('warm',arm),('cold',1-arm),('cold5',None)]:
  p=preds[2] if idx is None else np.stack(preds[:2])[idx,ii]
  assert np.array_equal(p,old['77B'+name])
  print(name,hit(p).sum())
if __name__=='__main__':analyze();baseline()
