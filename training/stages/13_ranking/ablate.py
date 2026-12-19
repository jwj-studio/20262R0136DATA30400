"""Exp83: behavioral features (rating, verified, helpful votes, length) and feature ablations."""
from aligned83 import *
import aligned83 as base
from itertools import combinations
def meta(q,r):
 def stats(x):return x.mean(1),x.std(1)
 x,a=stats(q);y,b=stats(r)
 return np.concatenate([abs(x-y),abs(a-b),abs(x-y)/(1+a+b),np.minimum(x,y)],axis=1)
def build():
 _,train,test=utils.load_data(root/'data/project_release')
 def load(t):return np.array([[[v['rating'],float(v['verified_purchase'])*3,np.log1p(v['helpful_vote']),np.log1p(len(v['text']))] for v in q['reviews']] for q in t],np.float32)
 a=load(train);b=load(test)
 z=np.load(d/'warm67/split67.npz')
 split=take(a,z['o'][:,:,None])
 for t in tags:
  rid=np.load(t+'short.npz')['rid'];i,j=np.where(rid>=0)
  out=np.zeros((*rid.shape,16),'f')
  if t.startswith('proxy'):out[i,j]=meta(split[va[i],:3],split[rid[i,j],3:])
  else:
   q=b if t=='test' else a[va]
   for st in range(0,len(i),30000):
    h=i[st:st+30000];k=j[st:st+30000]
    x=q[h];y=a[rid[h,k]]
    T=0
    for m,c in enumerate(combinations(range(5),3)):
     T+=meta(x[:,c],y[:,list(combinations(range(5),2))[(m+3)%10]])
    out[h,k]=T/10
  np.save(t+'meta.npy',out)
  print(t,'saved')
def feat(t):
 c,x,s=aligned(t)
 a=np.load(t+'meta.npy')
 return c,np.dstack([x,a]).astype('f'),s
def run(mode,test):
 path=Path(mode);path.mkdir(exist_ok=True)
 h=Path.cwd()
 def fromhome(t):
  os.chdir(h)
  try:return feat(t) if mode=='extra' else default(t)
  finally:os.chdir(h/path)
 orig.design=fromhome;os.chdir(path)
 orig.train(test);os.chdir(h)
 if test:return
def compare():
 rows=[]
 for mode in ['control','aligned','extra']:
  allp=[]
  for t in tags[:3]:
   f=dict(np.load(mode+'/'+t+'83.npz'));f['known']=np.load(t+'short.npz')['rid']>=0
   allp.append(dict(variations(f)))
  for name in ['77B','a0.75p0.35free','a1.0p0.35free','a0.5p0.35free']:
   p=np.stack([v[name] for v in allp])
   rows.append([mode,name,*[hit(v).sum() for v in [p[arm,ii],p[1-arm,ii],p[2]]]])
 df=pd.DataFrame(rows,columns='mode variant warm cold cold5'.split())
 print(df.to_string(index=False));df.to_csv('ablation.csv',index=False)
if __name__=='__main__':
 if 'test' in sys.argv:run('extra',True)
 else:
  build();run('control',False);run('extra',False);compare()
