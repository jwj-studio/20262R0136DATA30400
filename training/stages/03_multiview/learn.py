"""Exp39: multi-view BERT retrievers (review head/tail views, category head, multi-vector products)."""
from pathlib import Path
import sys,time,math,json,os,hashlib
os.environ['HF_HUB_OFFLINE']='1'
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from transformers import BertModel,get_linear_schedule_with_warmup
from safetensors.torch import load_model,save_model
out=Path(__file__).resolve().parent
root=out.parents[1];src=out.parent/'36_bert_electra_only'
sys.path.insert(0,str(root))
import utils
start=time.monotonic()
def log(*x):print(round(time.monotonic()-start),*x,flush=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
if not (sha(src/'bert_dense_warm.safetensors')=='4476a05cca9850bfca13d7ed6aac653fa27178fab7075a3fc840aad79eb7a17e'): print('WARNING drift check learn:17: differs from the original run', flush=True)
if not (sha(src/'bert_dense.safetensors')=='f56947272959c74b7c70f582cbf809eea4220369ea67592dd485620fb10976f5'): print('WARNING drift check learn:18: differs from the original run', flush=True)
gpu=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.long)
pool=np.load(src/'pool.npz')
fit,va,gold=pool['fit'],pool['va'],pool['gold']
hard=np.load(src/'mined.npy')
assert len(fit)==18000 and len(va)==2000 and not np.intersect1d(gold[fit],gold[va]).size
assert hard.shape==(18000,10) and not np.any(hard==gold[fit,None])
with np.load(src/'dense_tokens.npz') as z:P,Q=gpu(z['p']),gpu(z['q'][:20000])
data=root/'data/project_release'
T=json.loads((data/'train_gold.json').read_bytes())
paths=[tuple(x['category_path'].split(' > ')) for x in T]
tax=[tuple(s.split(' > ')) for s in (data/'category_taxonomy.txt').read_text(encoding='utf8').splitlines() if s.strip()]
levels=[sorted(set(a[:k] for a in tax)) for k in range(1,5)]
dims=list(map(len,levels))
assert dims==[13,38,136,500]
Y=gpu([[l.index(a[:i+1]) for i,l in enumerate(levels)] for a in paths])
assert (Q.eq(102).sum(1)==5).all()
class Model(nn.Module):
 def __init__(self,mode):
  super().__init__()
  self.mode=mode
  self.enc=BertModel.from_pretrained(src/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa')
  load_model(self.enc,str(src/('bert_dense.safetensors' if mode=='base' else 'bert_dense_warm.safetensors')))
  if mode=='joint':self.head=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,512),nn.GELU(),nn.Dropout(.2),nn.Linear(512,sum(dims)))
  if mode=='latent':self.head=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,4,bias=False))
 def encode(self,x):
  m=x.ne(0)
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=self.enc(input_ids=x,attention_mask=m).last_hidden_state
  h=h.float()
  return F.normalize((h*m.unsqueeze(-1)).sum(1),dim=-1),h
 def reviews(self,x,h):
  # Each review is pooled over its original segment, sharing contextual tokens.
  active=(x>0)&(x!=101)&(x!=102)
  seg=x.eq(102).long().cumsum(1)
  mask=(seg[:,None,:]==torch.arange(5,device=x.device)[None,:,None])&active[:,None,:]
  v=F.normalize(mask.float()@h,dim=-1)
  return v,mask.any(-1)
 def product(self,x,h):
  active=(x!=0)&(x!=101)&(x!=102)
  active[:,0]=~active.any(1)
  w=self.head(h).transpose(1,2).masked_fill(~active[:,None,:],-1e4).softmax(2)
  v=F.normalize(w@h,dim=-1)
  m=F.normalize(w,dim=-1);overlap=m@m.transpose(1,2)
  div=((overlap-torch.eye(4,device=x.device))**2).sum((1,2)).mean()/12
  return v,div
def match(q,mask,p):
 v=(q.flatten(0,1)@p.flatten(0,1).T).view(len(q),5,len(p),4).max(-1).values
 return (v*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
def train(mode):
 assert mode in ['joint','latent']
 path=out/f'{mode}.safetensors'
 if path.exists():return
 utils.set_seed(42);net=Model(mode).cuda();net.train();utils.set_seed(42)
 opt=torch.optim.AdamW([dict(params=net.enc.parameters(),lr=1e-5),dict(params=net.head.parameters(),lr=.001)],weight_decay=.01,fused=True)
 n=2*math.ceil(len(fit)/32)
 sched=get_linear_schedule_with_warmup(opt,n//10,n)
 rng=np.random.default_rng(42)
 for epoch in range(2):
  order=rng.permutation(len(fit));total=np.zeros(3)
  for j in range(0,len(order),32):
   ix=order[j:j+32];r=fit[ix];g=gold[r];m=len(g)
   a=hard[ix,rng.integers(0,10,m)]
   x=torch.cat([Q[gpu(r)],P[gpu(g)],P[gpu(a)]])
   opt.zero_grad(set_to_none=True)
   v,h=net.encode(x)
   sim=v[:m]@v[m:].T
   if mode=='joint':
    y=Y[gpu(r)].repeat(2,1)
    logits=net.head(v[:2*m]).split(dims,dim=1)
    aux=sum(w*F.cross_entropy(z,y[:,k]) for k,(w,z) in enumerate(zip([.15,.25,.35,1.],logits)))/1.75
    reg=.15*aux
   else:
    q,mask=net.reviews(x[:m],h[:m]);p,aux=net.product(x[m:],h[m:])
    sim=.5*sim+.5*match(q,mask,p)
    reg=.05*aux
   sc=sim/.04
   sc[:,m:]=sc[:,m:].masked_fill(gpu(g)[:,None].eq(gpu(a)[None,:]),-1e4)
   target=torch.arange(m,device='cuda')
   ce=(F.cross_entropy(sc,target)+F.cross_entropy(sc[:,:m].T,target))/2
   loss=ce+reg
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
   opt.step();sched.step()
   total+=np.array([ce.item(),aux.item(),loss.item()])*m
   if j%3200==0 or j+m==len(order):log(mode,epoch+1,j+m,(total/(j+m)).round(5).tolist(),int(torch.cuda.max_memory_allocated()/1e6))
  tmp=out/f'{mode}.tmp'
  save_model(net,str(tmp));tmp.replace(path if epoch==1 else out/f'{mode}_epoch1.safetensors')
 log('saved',mode,sha(path))
if __name__=='__main__':
 for mode in sys.argv[1:] or ['joint','latent']:
  train(mode);torch.cuda.empty_cache()
 log('complete')
