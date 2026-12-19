"""Exp52: combined ranking scores over the 160-candidate pool."""
from pathlib import Path
import sys,numpy as np,lightgbm as lgb
from sklearn.model_selection import KFold
d=Path(__file__).resolve().parent;b=d.parent/'36_bert_electra_only';m=d.parent/'37_roberta'
part=sys.argv[1];dest=d/'expand52'/part;orig=d/part
check='check' in sys.argv
data=np.load(orig/'features.npz' if check else dest/'features.npz')
pool=np.load(dest/'new.npz')
rows,c,rk=pool['rows'],pool['c'],pool['rank']
assert np.array_equal(rows,data['rows']) and np.array_equal(c[:,:140],data['c'][:,:140])
rare,attr,ret=data['rare'],data['attr'],data['ret']
if not check:
 with np.load(orig/'features.npz') as f:
  for key,a in [('rare',rare),('attr',attr),('ret',ret)]:assert np.allclose(f[key],a[:,:140]),key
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
old=np.load(d/'category43/exp43.npz')['features'] if part=='val' else np.load(d/'category43/exp43_test.npy')
a=np.load(d/f'attr51/{part}_attr.npy')
if not check:
 old=np.concatenate([old,np.load(dest/'ex43.npy')],axis=1)
 a=np.hstack([a,np.load(dest/'attrs.npy')])
models={}
for i in range(5):
 for typ in [0,1]:
  files=[(d/f'attr51/control_{i}_{seed}.txt' if typ else d/f'rank_models/alt_{seed}_{i}.txt') for seed in (42,7,123)]
  models[i,typ]=[lgb.Booster(model_str=f.read_text(encoding='utf8')) for f in files]
fold=np.zeros(len(rows),int)
if part=='val':
 for i,(_,v) in enumerate(KFold(5,shuffle=True,random_state=42).split(rows)):fold[v]=i
alt=np.load(orig/'alt.npy');ex=np.load(d/'category43/exp43_oof.npy').mean(0) if part=='val' else np.load(d/'category43/exp43_final.npy')
scores=[];k=140 if check else 200
for j in range(0,len(c),100):
 base=feats(j,k)
 ext=old[j:j+100]
 sc=[]
 for typ,arr in enumerate([base,np.dstack([base,ext,z(ext)])]):
  start=0 if check or j==0 else 140
  x=arr[:,start:];result=np.zeros(x.shape[:2])
  for i in range(5):
   ix=fold[j:j+100]==i if part=='val' else np.ones(len(x),bool)
   if not ix.any():continue
   flat=x[ix].reshape(-1,x.shape[-1])
   result[ix]+=np.mean([model.predict(flat,num_threads=4) for model in models[i,typ]],0).reshape(ix.sum(),-1)
  if part=='test':result/=5
  ref=[alt,ex][typ][j:j+100]
  if not start:
   delta=abs(result[:,:140]-ref)
   assert np.max(delta)<1e-5,(j,typ,delta.max(),(delta>1e-5).sum())
   result[:,:140]=ref
  else:result=np.hstack([ref,result])
  sc.append(result)
 scores.append(np.stack(sc,-1))
 if j%1000==0:print(part,j,flush=True)
scores=np.vstack(scores)
ref=(alt+ex)*.5+.2*a[:,:140]
s=scores.mean(2)+.2*a
s[:,:140]=ref
assert np.isfinite(s).all()
if not check:np.savez(dest/'scored.npz',scores=s,components=scores,attr=a,c=c)
print('matched',part,len(rows),k,flush=True)
