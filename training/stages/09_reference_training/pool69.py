"""Exp69: candidate pool from review retrieval mapped to products."""
from settings import *
import pandas as pd
z=data();mask=z['mask'];arm=z['arm']
inv=np.full(50000,-1,dtype=np.int32);inv[gold]=np.arange(len(gold))
def gather(a,rr,ii):
 return a[rr,ii]
def refscores(name):
 return np.load(name+'.npy',mmap_mode='r')
def topref(name,m):
 x=refscores(name)
 o=[]
 for j in range(0,len(va),100):
  a=x[j:j+100].astype(np.float32);a[:,~mask[m]]=-np.inf
  o.append(top(a,100))
 out=np.vstack(o)
 assert mask[m,out].all()
 return out
def pair_rank(x):
 warm=x[arm,np.arange(len(va))]
 cold=x[1-arm,np.arange(len(va))]
 return warm,cold
def unique(a):
 return np.array(list(dict.fromkeys(a.tolist())),dtype=np.int32)
def make():
 metrics=[]
 def metric(tag,mode,v):
  y=v==gold[va,None]
  metrics.append([tag,mode,len(v),*[int(y[:,:k].any(1).sum()) for k in (1,10,40,80)]])
 names=['bmref','review_control','review_bi69']
 out={}
 for name in names:
  ranks=np.stack([topref(name,i) for i in (0,1)])
  out[name]=ranks
  warm,cold=pair_rank(ranks)
  metric(name,'warm',gold[warm])
  assert not (gold[cold]==gold[va,None]).any()
 bm=np.load('base68.npz')['c'];dense=np.load('dense67.npz')['c']
 base=utils.rrf([bm,dense],[.5,.5],k=100,c=60)[0]
 for name,a in [('BM25',bm),('BERT',dense),('RRF',base)]:metric(name,'all',a)
 out['base']=base[:,:80]
 arms=[];joint=[]
 for i in range(2):
  rr=utils.rrf([out['bmref'][i],out['review_bi69'][i]],[.35,.65],k=80,c=30)[0]
  arms.append(rr)
  aug=np.load(f'aug68_{i}.npz')['c']
  # Fixed document top 80, append 32 review hits and 8 augmented hits.
  a=[]
  for h,(docs,rev,augm) in enumerate(zip(base[:,:80],gold[rr],aug)):
   u=unique(np.r_[docs,rev,augm])[:112]
   u=unique(np.r_[u,augm,base[h]])[:120]
   a.append(u)
  joint.append(np.stack(a))
 out['rr']=np.stack(arms);out['joint']=np.stack(joint)
 for name,v in [('ref_rrf',gold[out['rr']]),('combined',out['joint'])]:
  for mode,mat in zip(['warm','cold'],pair_rank(v)):
   metric(name,mode,mat)
 df=pd.DataFrame(metrics,columns='method mode queries hit1 hit10 hit40 hit80'.split())
 df.to_csv('results69.csv',index=False)
 print(df.to_string(index=False),flush=True)
 for k in ('base','joint'):
  v=out[k];assert (np.diff(np.sort(v,axis=-1),axis=-1)>0).all()
 warm,cold=pair_rank(out['joint'])
 print('combined recall@120',*[float((x==gold[va,None]).any(1).mean()) for x in (warm,cold)])
 # Score the union for efficiency. Each scenario uses only candidates and review scores available in that scenario.
 dr=[];di=[];rr=[];ri=[]
 for j in range(len(va)):
  v=unique(out['joint'][:,j].ravel())
  dr.extend([j]*len(v));di.extend(v)
  rv=inv[v];rv=rv[rv>=0]
  rv=unique(np.r_[rv,out['rr'][:,j,:40].ravel()])
  rr.extend([j]*len(rv));ri.extend(rv)
 np.savez('pool69.npz',dr=dr,di=di,rr_rows=rr,ri=ri,**out)
 print('union',len(dr),len(rr))
if __name__=='__main__':make()
