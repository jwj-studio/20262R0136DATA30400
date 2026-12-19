"""Mean-pooled review scores from three frozen networks."""
from pathlib import Path
import sys,json,time,numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_model,load_model
d=Path(__file__).resolve().parent;w=d/'review55'
p=np.load(d.parent/'36_bert_electra_only/pool.npz');fit,va,gold=p['fit'],p['va'],p['gold']
assert not np.intersect1d(gold[fit],gold[va]).size
start=time.monotonic()
def log(*a):print(round(time.monotonic()-start),*a,flush=True)
class Pool(nn.Module):
 def __init__(self,mode,n):
  super().__init__();self.mode=mode;self.n=n
  self.register_buffer('mu',torch.zeros(n));self.register_buffer('sd',torch.ones(n))
  self.fc=nn.Sequential(nn.Linear(n,48),nn.GELU(),nn.Linear(48,24),nn.GELU(),nn.Linear(24,1))
  self.attn=nn.Sequential(nn.Linear(n,24),nn.Tanh(),nn.Linear(24,1))
 def forward(self,x):
  valid=x[...,-1]>.5
  v=((x[...,:self.n]-self.mu)/self.sd).clamp(-6,6)
  raw=self.fc(v).squeeze(-1)
  weight=self.attn(v).squeeze(-1).clamp(-4,4) if self.mode=='learn' else torch.zeros_like(raw)
  weight=weight.masked_fill(~valid,-1e4).softmax(-1)
  return (weight*raw).sum(-1),weight
def unpack(part):
 z=np.load(w/(part+'.npz'));c=z['c'];r=z['rows']
 assert np.array_equal(r,fit if part=='fit' else va if part=='val' else np.arange(20000,39858))
 if part=='fit':assert np.array_equal(gold[r],c[:,0])
 else:assert np.array_equal(c,np.load(d/'expand52'/part/'scored.npz')['c'][:,:160])
 return z['features'],c
def run(part):
 assert part=='test'
 x,c=unpack(part)
 avgs=[]
 for tag,n,mode in [('mean55',6,'mean')]:
  scores=[];weights=[]
  for seed in [42,7,123]:
   torch.manual_seed(seed);model=Pool(mode,n).cuda()
   file=w/f'{tag}_{seed}.safetensors'
   load_model(model,str(file))
   model.eval()
   y=[];prob=[]
   with torch.inference_mode():
    for j in range(0,len(x),256):
     s,wt=model(torch.as_tensor(x[j:j+256],dtype=torch.float32,device='cuda'))
     y.append(s.cpu().numpy());prob.append(wt.cpu().numpy())
   scores.append(np.vstack(y));weights.append(np.vstack(prob))
  y=np.mean(scores,0);wt=np.mean(weights,0);assert np.isfinite(y).all()
  np.save(w/f'{part}_{tag}.npy',y)
run('test')
