"""Exp89: same-product classifier and joint-adjustment experiments on the Exp83 shortlist."""
import numpy as np
from pathlib import Path
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.special import softmax
from package.main import write
data=np.load('package/input.npz')
d=Path.cwd().parent/'39_joint_aspect';s=d/'expand72/search78'
z=np.load(d/'warm67/split67.npz');va=z['va'];fit=z['fit'];gold=z['gold'];truth=gold[va]
a=data['train'];b=data['test'];split=np.take_along_axis(a,z['o'][:,:,None],axis=1)
def compare(q,r):
 x=np.sort(q[:,:,0]/86400000,axis=1);y=np.sort(r[:,:,0]/86400000,axis=1)
 L=np.lcm(x.shape[1],y.shape[1]);xx=x.repeat(L//x.shape[1],1);yy=y.repeat(L//y.shape[1],1)
 w=np.abs(xx-yy).mean(1)
 ks=np.zeros(len(x))
 for point in np.hstack([x,y]).T:
  ks=np.maximum(ks,abs((x<=point[:,None]).mean(1)-(y<=point[:,None]).mean(1)))
 scale=x.std(1)+y.std(1)+60
 v=[np.log1p(w),ks,np.log1p(w/scale),np.log(scale),np.log1p(abs(x[:,0]-y[:,0])),np.log1p(abs(x[:,-1]-y[:,-1]))]
 for j in range(1,5):
  u=q[:,:,j];t=r[:,:,j]
  if j>=3:u=np.log1p(u);t=np.log1p(t)
  v.extend([abs(u.mean(1)-t.mean(1)),abs(u.std(1)-t.std(1)),np.minimum(u.mean(1),t.mean(1))])
 return np.stack(v,1)
def fit_net(rows):
 rng=np.random.default_rng(42)
 first=split[rows,:3];second=split[rows,3:]
 X=np.vstack([compare(first,np.roll(second,k,axis=0)) for k in [0,1,7,31]])
 return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),batch_size=256,max_iter=35,early_stopping=True,random_state=42)).fit(X,np.arange(len(X))<len(rows))
def pressure(c,v):
 # Competing high-confidence claims from other queries only.
 p=softmax(v/0.65,axis=1)
 other=np.maximum(0,np.bincount(c.ravel(),p.ravel(),minlength=50000)[c]-p)
 return np.log1p(10*other)
def compute(tag,net):
 f=np.load(s/'extra'/(tag+'83.npz'));c=f['c'];t=f['tree'];l=f['lin'][:,5:]
 rid=np.load(s/(tag+'short.npz'))['rid'];known=rid>=0
 def th(v):return np.sort(v[:,:23],axis=1)[:,[-5]]
 u=t[:,5:];v=t.copy()
 v[:,5:]=.6*(l-th(l))+.55*(u-th(u))+th(u);v-=.35*known
 proxy=tag.startswith('proxy')
 q=split[va,:3] if proxy else b if tag=='test' else a[va];r=split[:,3:] if proxy else a
 i,j=np.where(known);tem=np.zeros_like(v);match=np.zeros_like(v)
 for st in range(0,len(i),20000):
  h=i[st:st+20000];k=j[st:st+20000];x=compare(q[h],r[rid[h,k]])
  tem[h,k]=np.clip(5.8-x[:,0]+1.2*(.8-x[:,1]),-2,2)
  p=net.predict_proba(x)[:,1].clip(.002,.998)
  match[h,k]=np.clip(np.log(3*p/(1-p)),-3,3)
 vals={'83A':v,'84':v+.18*tem,'85':v+.2*match,'87':v-.65*pressure(c,v)}
 joint=v+.15*match+.08*tem
 vals['88']=joint-.65*pressure(c,joint)
 vals['88local']=joint
 np.savez(tag+'scores.npz',c=c,**vals)
 if tag=='test':
  for name in ['87','88','88local']:write(data,vals[name],name+'.csv')
  return
 p=np.load(s/(tag+'82.npz'));c0=p['c'];ok=p['ok'];x=p['x']
 inv=np.full(50000,-1);inv[gold]=np.arange(20000)
 mask=ok&(x[:,:,13]>0)&(np.arange(c0.shape[1])>=28)
 mask &= ~(c0[:,:,None]==c[:,None,28:]).any(2)
 i,j=np.where(mask);sc=np.full(c0.shape,-1e3)
 for st in range(0,len(i),20000):
  h=i[st:st+20000];k=j[st:st+20000]
  m=compare(q[h],r[inv[c0[h,k]]])
  sc[h,k]=x[h,k,11]-.12*m[:,0]-.15*m[:,1]
 extra=np.take_along_axis(c0,(-sc).argsort(1)[:,:8],1)
 np.save(tag+'86.npy',np.column_stack([c,extra]))
def report():
 out=[]
 for mode,mask in [('warm',z['arm']),('cold',1-z['arm']),('cold5',None)]:
  def choose(fn):
   return fn('val') if mask is None else np.stack([fn('proxy0'),fn('proxy1')])[mask,np.arange(len(va))]
  c=choose(lambda t:np.load(t+'scores.npz')['c'])
  def hit(x):return (x==truth[:,None]).any(1)
  for key in ['83A','84','85','87','88','88local']:
   v=choose(lambda t:np.load(t+'scores.npz')[key])
   if key in ('87','88') and mask is not None:
    # Recompute pressure before evaluation on each original arm. Do not use arm IDs for scoring.
    pass
   pred=np.take_along_axis(c,(-v).argsort(1,kind='stable')[:,:10],1)
   if key=='83A':
    old=hit(pred);assert np.array_equal(pred,np.load(s/'predictions83.npz')[mode+'83A'])
   now=hit(pred)
   out.append([mode,key,now.sum(),(now&~old).sum(),(old&~now).sum()])
  print(mode,'coverage40/48',hit(c).sum(),hit(choose(lambda t:np.load(t+'86.npy'))).sum())
 import pandas as pd
 df=pd.DataFrame(out,columns='mode experiment hits gain loss'.split());print(df.to_string(index=False));df.to_csv('experiments.csv',index=False)
if __name__=='__main__':
 net=fit_net(fit)
 for tag in ['proxy0','proxy1','val']:compute(tag,net)
 report()
 compute('test',fit_net(np.arange(len(a))))
