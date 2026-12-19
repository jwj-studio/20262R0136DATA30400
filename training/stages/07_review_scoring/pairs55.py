"""Exp55: individual review-to-product matching scores."""
from pathlib import Path
import sys,numpy as np,time,torch
d=Path(__file__).resolve().parent;w=d/'review55'
b=d.parent/'36_bert_electra_only'
start=time.monotonic()
def log(*a):print(round(time.monotonic()-start),*a,flush=True)
def load(part,key):
 return torch.as_tensor(np.load(w/f'{part}_{key}.npy',mmap_mode='c'),device='cuda')
def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
p=np.load(b/'pool.npz');fit,va,gold=p['fit'],p['va'],p['gold']
dp=load('doc','vec');dt=load('doc','tok');di=load('doc','ids')
assert len(dt)==50000 and torch.isfinite(dp).all()
df=torch.zeros(30522,device='cuda')
for block in di.split(1024):
 z=torch.zeros((len(block),30522),device='cuda')
 z.scatter_(1,block.long(),1.)
 df+=z.sum(0)
idf=torch.log(50001/(1+df)).clamp(0,8)
for k in [0,100,101,102]:idf[k]=0
# Exclude punctuation-only WordPieces.
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(b/'bert',local_files_only=True)
idf[gpu([i for word,i in tok.get_vocab().items() if not any(c.isalnum() for c in word)])]=0
@torch.inference_mode()
def score(part,partx):
 if part=='fit':
  f=np.load(d/'attr51/fit.npz');c=f['c'];rows=f['rows']
  assert np.array_equal(rows,fit) and np.array_equal(c[:,0],gold[fit]) and c.shape==(18000,21)
 else:
  f=np.load(d/'expand52'/part/'scored.npz');c=f['c'][:,:160];rows=np.load(d/'expand52'/part/'new.npz')['rows']
  assert np.array_equal(rows,va if part=='val' else np.arange(20000,39858))
 qrows=rows if part!='test' else rows-20000
 qp,qt,qi=partx
 res=[]
 for j in range(0,len(rows),32):
  r=gpu(qrows[j:j+32]);v=gpu(c[j:j+32]);n,k=v.shape
  q=qp[r];tokens=qi[r];qtok=qt[r]
  freq=idf[tokens.long()]
  alive=(freq>0).float()
  count=alive.sum(-1).clamp_min(1)
  denom=freq.sum(-1).clamp_min(.01)
  cos=q@q.transpose(1,2)
  agree=(cos.sum(-1)-1)/4
  def avg(x):return (x*alive[:,None]).sum(-1)/count[:,None]
  def weighted(x):return (x*freq[:,None]).sum(-1)/denom[:,None]
  pieces=[]
  for V in v.split(16,dim=1):
   h=V.shape[1];docs=dt[V];ids=di[V];valid=idf[ids.long()]>0
   sim=(qtok.flatten(1,2)[:,None]@docs.transpose(-1,-2)).masked_fill_(~valid[:,:,None,:],-1.)
   peak,loc=sim.max(-1)
   chosen=ids.gather(2,loc)
   match=(chosen==tokens.flatten(1,2)[:,None]).view(n,h,5,64).float()
   peak=peak.float().view(n,h,5,64);loc=loc.view(n,h,5,64)
   whole=q@dp[V].transpose(1,2)
   pooled=whole.transpose(1,2)
   def broad(t):return t[:,None].expand(-1,h,-1)
   coverage=avg((peak>.55).float())
   sparse=weighted(match)
   mean=avg(peak);wmean=weighted(peak)
   title=weighted(peak*(loc<40))
   z=torch.stack([pooled,broad(agree),broad(count/62),broad(denom/count/8),pooled*broad(agree),pooled*broad(denom/count/8),mean,wmean,coverage,sparse,title,weighted((peak-.4).clamp_min(0)),weighted(peak*(1-match)),weighted((peak>.65).float()),broad((alive.sum(-1)>0).float())],-1)
   pieces.append(z)
  res.append(torch.cat(pieces,1).cpu().numpy())
  if j%1600==0:log(part,j,len(rows))
 x=np.vstack(res);assert np.isfinite(x).all()
 tmp=w/(part+'.tmp.npz');np.savez(tmp,features=x.astype(np.float16),rows=rows,c=c);tmp.replace(w/f'{part}.npz');log('complete',part,x.shape)
current=None
for part in sys.argv[1:]:
 name='test' if part=='test' else 'train'
 if current!=name:
  current=name
  bundle=tuple(load(name,key).view(-1,5,*shape) for key,shape in [('vec',(768,)),('tok',(64,128)),('ids',(64,))])
 score(part,bundle)
