"""Exp52 ensemble over 200 candidates before the top-160 cutoff."""
from pathlib import Path
import sys,numpy as np,lightgbm as lgb
from sklearn.model_selection import KFold
d=Path(__file__).resolve().parent;b=d.parent/'36_bert_electra_only';m=d.parent/'37_roberta'
part=sys.argv[1];dest=d/'expand52'/part;orig=d/part
assert part=='test'
data=np.load(dest/'features.npz')
pool=np.load(dest/'new.npz')
rows,c,rk=pool['rows'],pool['c'],pool['rank']
assert np.array_equal(rows,data['rows']) and np.array_equal(c,data['c'])
rare,attr,ret=data['rare'],data['attr'],data['ret']
def idx(x):return (-x).argsort(1,kind='stable')
def z(x):
 t=x[:,:140]
 return (x-t.mean(1,keepdims=True))/t.std(1,keepdims=True).clip(1e-6)
def ce(x):
 orig=x[:,:140];gap=x-orig.max(1,keepdims=True);prob=np.exp(gap)
 ranks=idx(orig).argsort(1)
 if x.shape[1]>140:
  extra=(orig[:,None,:]>=x[:,140:,None]).sum(2)
  ranks=np.hstack([ranks,extra])
 return [x,z(x),prob/prob[:,:140].sum(1,keepdims=True),gap,1/(11+ranks)]
def load(j,k):
 off=j+(0 if part=='val' else 2000)
 def read(root,tag,start,sl,keys):
  with np.load(root/f'scores/{tag}{start}.npz') as u:
   assert np.array_equal(u['c'],c[j:j+100,sl])
   return [u[a] for a in keys]
 e=[];rob=[];flag=[];mask=[];a2=[]
 sources=[(b,m,off,slice(100)),(orig,orig,j,slice(100,140))]
 if k>140:sources.append((dest,dest,j,slice(140,None)))
 for left,right,start,sl in sources:
  e.append(read(left,'electra',start,sl,['y'])[0])
  s,f=read(right,'rob',start,sl,['s','flag']);rob.append(s);flag.append(f)
 for root,sl in [(orig,slice(140)),(dest,slice(140,None))][:1+(k>140)]:
  s,f=read(root,'alt',j,sl,['s','flag']);mask.append(f);a2.append(s)
 return [np.hstack(x) for x in [e,rob,flag,mask,a2]]
def feats(j,k):
 e,rob,flag,mask,a2=load(j,k)
 flag=flag.astype(bool);rob=np.where(flag,rob,np.inf)
 rob=np.where(flag,rob,rob[:,:140].min(1,keepdims=True)-1)
 e0=e[:,:,0];peak=e[:,:,:3].max(2)
 a=attr[j:j+100,:k];r=rare[j:j+100,:k];x=ret[j:j+100,:k]
 parts=[*ce(rob),flag,*ce(e0),(z(rob)+z(e0))/2,np.minimum(z(rob),z(e0)),x,z(x[:,:,2]),z(x[:,:,5]),a,peak,z(peak),peak-e0,e[:,:,3:].max(2),r]
 ranks=rk[j:j+100,:k,3:].astype(np.float32)
 parts+=[ranks,z(1/(ranks+60)),(ranks[:,:,:3]<=100).sum(2),z(peak)+z(rob),e[:,:,1]-e0,e[:,:,2]-e0,peak-rob]
 a2=np.where(mask,a2,np.where(mask[:,:140],a2[:,:140],np.inf).min(1,keepdims=True)-1)
 parts.extend([mask,*ce(a2),np.maximum(rob,a2),np.minimum(rob,a2),(z(rob)+z(a2))*.5])
 f=np.dstack(parts).astype(np.float32)
 assert np.isfinite(f).all()
 return f
# Use the same reference window for all 200 candidates.
old=np.concatenate([np.load(d/'category43/exp43_test.npy'),np.load(dest/'ex43.npy')],axis=1)
attr_scores=np.load(dest/'attrs.npy')
models=[]
for kind in ['alt','control']:
 bank=[]
 for seed in (42,7,123):
  for fold in range(5):
   path=d/(f'rank_models/alt_{seed}_{fold}.txt' if kind=='alt' else f'attr51/control_{fold}_{seed}.txt')
   bank.append(lgb.Booster(model_str=path.read_text(encoding='utf8')))
 models.append(bank)
batches=[]
for j in range(0,len(c),100):
 base=feats(j,200)
 ext=old[j:j+100]
 scores=[]
 for bank,x in zip(models,[base,np.dstack([base,ext,z(ext)])]):
  pred=np.stack([model.predict(x.reshape(-1,x.shape[-1]),num_threads=4).reshape(len(x),200) for model in bank])
  # The original 140 and expanded 60 used different aggregation orders.
  result=pred.mean(0)
  result[:,140:]=pred[:,:,140:].reshape(3,5,len(x),60).mean(0).mean(0)
  scores.append(result)
 batches.append(np.stack(scores,-1))
 if j%1000==0:print(part,j,flush=True)
s=np.vstack(batches).mean(2)+.2*attr_scores
assert np.isfinite(s).all()
np.savez(dest/'scored.npz',scores=s,c=c)
