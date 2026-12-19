"""Historical Exp89 writer used during research; the supported entry point is the repository's main.py with src/."""
from pathlib import Path
import csv, random, argparse, hashlib, os
from itertools import combinations
os.environ.setdefault('OPENBLAS_NUM_THREADS','3')
import numpy as np
import lightgbm as gb
from scipy.optimize import minimize
from scipy.special import softmax,log_softmax
base=Path(__file__).resolve().parent
random.seed(42)
np.random.seed(42)
# Frozen transformer features are evaluated without a GPU.
try:
 import torch
 torch.manual_seed(42)
 torch.cuda.manual_seed_all(42)
except ImportError:
 pass
def temporal(q,r):
 def stats(v):return np.median(v,axis=-1),v.mean(-1),v.std(-1),v.min(-1),v.max(-1)
 med,avg,sd,lo,hi=stats(q)
 m,a,s,l,h=stats(r)
 near=np.minimum.reduce([abs(r[:,j]-q[:,k]) for j in range(r.shape[1]) for k in range(q.shape[1])])
 dist=abs(avg-a);gap=np.maximum(lo-h,l-hi);spread=90+sd+s
 return np.stack([np.log1p(near),np.log1p(dist),np.log1p(np.maximum(gap,0)),np.log1p(dist/spread),np.log(spread),np.log1p(abs(m-med)),np.log(30+np.maximum(hi,h)-np.minimum(lo,l)),gap<0],1)

def meta(q,r):
 def stats(x):return x.mean(1),x.std(1)
 x,a=stats(q);y,b=stats(r)
 return np.concatenate([abs(x-y),abs(a-b),abs(x-y)/(1+a+b),np.minimum(x,y)],axis=1)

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

def features(data):
    # Compare disjoint-size samples using the same 3:2 scheme as the ranking fit.
    rid=data['rid'];i,j=np.where(rid>=0)
    dates=np.zeros((*rid.shape,8),'f')
    attrs=np.zeros((*rid.shape,16),'f')
    def split(a):
        values=a[:,:,1:].astype('f')
        values[:,:,1]*=3
        values[:,:,2:]=np.log1p(a[:,:,3:])
        return a[:,:,0]/86400000,values
    qt,qm=split(data['test']);rt,rm=split(data['train'])
    pairs=list(combinations(range(5),2))
    for st in range(0,len(i),30000):
        h=i[st:st+30000];k=j[st:st+30000];r=rid[h,k]
        a=qt[h];b=rt[r];x=qm[h];y=rm[r];T=0;M=0
        for m,c in enumerate(combinations(range(5),3)):
            for o in (0,3,7):
                T+=temporal(a[:,c],b[:,pairs[(m+o)%10]])
            M+=meta(x[:,c],y[:,pairs[(m+3)%10]])
        dates[h,k]=T/30
        attrs[h,k]=M/10
    center=np.array([5.66,6.46,4.43,1.07,6.09,6.48,7.16,.30])
    std=np.array([2,1.5,3,1,.8,1.5,1,.5])
    v=np.where(dates[:,:,[4]]>0,(dates-center)/std,0)
    text=np.vstack([np.load(base/f'text{j}.npz')['x'] for j in range(3)])
    return np.dstack([text,v,attrs]).astype('f')

def model(refit):
    if not refit:
        return np.load(base/'linear83.npy'),gb.Booster(model_str=(base/'tree83.txt').read_text(encoding='utf8'))
    parts=[np.load(base/f'learn{i}.npz') for i in range(2)]
    x,y,w=[np.concatenate([p[key] for p in parts]) for key in ('x','y','weight')]
    return linear(x[:,5:],y[:,5:],w),tree(x,y,w)

def score(x,known,models):
    coef,booster=models
    t=booster.predict(x.reshape(-1,x.shape[2]),num_threads=4).reshape(x.shape[:2])
    v=x[:,5:]@coef
    def threshold(a):return np.sort(a[:,:23],axis=1)[:,[-5]]
    anchor=threshold(t[:,5:])
    t[:,5:]=.6*(v-threshold(v))+.55*(t[:,5:]-anchor)+anchor
    return t-.35*known

def write(data,scores,path):
    c=data['c'];ids=data['catalog'];q=data['queries']
    assert scores.shape==c.shape==(19858,40) and np.isfinite(scores).all()
    pred=np.take_along_axis(c,np.argsort(-scores,axis=1,kind='stable')[:,:10],1)
    assert len(set(q))==len(q) and (np.diff(np.sort(pred,axis=1),axis=1)>0).all()
    with open(path,'w',newline='',encoding='utf8') as f:
        out=csv.writer(f)
        out.writerow(['query_id']+[f'item_id_{j}' for j in range(1,11)])
        out.writerows([key,*row] for key,row in zip(q,ids[pred]))
    print(path,hashlib.sha256(Path(path).read_bytes()).hexdigest())

from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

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
def fit_net(rows,split):
 rng=np.random.default_rng(42)
 first=split[rows,:3];second=split[rows,3:]
 X=np.vstack([compare(first,np.roll(second,k,axis=0)) for k in [0,1,7,31]])
 return make_pipeline(StandardScaler(),MLPClassifier(hidden_layer_sizes=(32,16),batch_size=256,max_iter=35,early_stopping=True,random_state=42)).fit(X,np.arange(len(X))<len(rows))
def pressure(c,v):
 # Competing high-confidence claims from other queries only.
 p=softmax(v/0.65,axis=1)
 other=np.maximum(0,np.bincount(c.ravel(),p.ravel(),minlength=50000)[c]-p)
 return np.log1p(10*other)

def joint_adjust(data,v):
 a=data['train']
 split=np.take_along_axis(a,np.load(base/'split.npy')[:,:,None],axis=1)
 net=fit_net(np.arange(len(a)),split)
 rid=data['rid'];q=data['test'];r=a;known=rid>=0
 i,j=np.where(known);tem=np.zeros_like(v);match=np.zeros_like(v)
 for st in range(0,len(i),20000):
  h=i[st:st+20000];k=j[st:st+20000];x=compare(q[h],r[rid[h,k]])
  tem[h,k]=np.clip(5.8-x[:,0]+1.2*(.8-x[:,1]),-2,2)
  p=net.predict_proba(x)[:,1].clip(.002,.998)
  match[h,k]=np.clip(np.log(3*p/(1-p)),-3,3)

 joint=v+.15*match+.08*tem
 return joint-.65*pressure(data['c'],joint)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--refit',action='store_true')
    parser.add_argument('--output',default='2022320325_final.csv')
    parser.add_argument('--variant',choices=['joint','full','83A'],default='joint')
    args=parser.parse_args()
    data=np.load(base/'input.npz')
    scores=score(features(data),data['rid']>=0,model(args.refit))
    if args.variant!='83A':
        update=np.load(base/'full89.npz')
        full=scores+.24*update['bonus']+update['delta']
        scores=full+joint_adjust(data,scores)-scores if args.variant=='joint' else full
    write(data,scores,args.output)
