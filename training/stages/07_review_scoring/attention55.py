"""Exp55: per-review cross-encoder that scores each review separately and aggregates, over several seeds."""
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
def train(model,x,seed):
 torch.manual_seed(seed);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01,fused=True)
 n=model.n;valid=x[...,-1]>.5
 a=x[...,:n][valid];model.mu.copy_(a.mean(0));model.sd.copy_(a.std(0).clamp_min(.001))
 sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,12,eta_min=.0003)
 for ep in range(12):
  for ix in torch.randperm(len(x),device='cuda').split(256):
   opt.zero_grad(set_to_none=True)
   s,wt=model(x[ix])
   loss=F.cross_entropy(s,torch.zeros(len(ix),dtype=torch.long,device='cuda'))
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2.,error_if_nonfinite=True)
   opt.step()
  sched.step()
 return loss.item()
def run(part):
 if part=='val':trainx=torch.as_tensor(unpack('fit')[0],device='cuda',dtype=torch.float32)
 x,c=unpack(part)
 avgs=[]
 for tag,n,mode in [('mean55',6,'mean'),('attention55',6,'learn'),('mean56',14,'mean'),('attention56',14,'learn')]:
  scores=[];weights=[]
  for seed in [42,7,123]:
   torch.manual_seed(seed);model=Pool(mode,n).cuda()
   file=w/f'{tag}_{seed}.safetensors'
   if part=='val' and not file.exists():
    loss=train(model,trainx,seed);save_model(model,str(file));log(tag,seed,'last loss',round(loss,4))
   else:load_model(model,str(file))
   model.eval()
   y=[];prob=[]
   with torch.inference_mode():
    for j in range(0,len(x),256):
     s,wt=model(torch.as_tensor(x[j:j+256],dtype=torch.float32,device='cuda'))
     y.append(s.cpu().numpy());prob.append(wt.cpu().numpy())
   scores.append(np.vstack(y));weights.append(np.vstack(prob))
  y=np.mean(scores,0);wt=np.mean(weights,0);assert np.isfinite(y).all()
  np.save(w/f'{part}_{tag}.npy',y)
  if part=='val':
   np.save(w/f'seeds_{tag}.npy',np.stack(scores))
   label=c==gold[va,None];m=label.any(1)
   pos=y[np.arange(len(c)),label.argmax(1)]
   rank=np.take_along_axis(label,(-y).argsort(1,kind='stable'),1).argmax(1)+1
   margin=(pos[:,None]-y)[m[:,None]&~label]
   wpos=wt[label];entropy=-(wpos*np.log(wpos.clip(1e-8))).sum(1)
   avgs.append([tag,int(sum(m&(rank<=10))),float((m&(rank<=10)).mean()),float(((margin>0)+.5*(margin==0)).mean()),float(wpos.max(1).mean()),float(np.exp(entropy).mean()),float(np.std(wt,axis=1).mean())])
   log(avgs[-1])
   pd.DataFrame(avgs,columns='method hits R10 pair topweight effective_reviews candidate_std'.split()).to_csv(w/'alone.csv',index=False)
 log('complete',part)
run(sys.argv[1])

