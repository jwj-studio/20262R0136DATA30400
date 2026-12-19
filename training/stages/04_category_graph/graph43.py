"""Exp43: category hierarchy graph (687 nodes) and message-passing retrieval branch."""
from learn import *
import pandas as pd
from sklearn.model_selection import KFold
save=out/'category43'
torch.set_float32_matmul_precision('high')
def f32(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
doc=f32(np.load(save/'p.npy'));qry=f32(np.load(save/'q.npy'))
v=gpu(va);tr=gpu(fit);truth=gpu(gold)
c=np.load(out/'val/new.npz')
assert np.array_equal(c['rows'],va)
fixed=gpu(c['c'])
cats=Y.cpu().numpy()
lookup=np.full((len(doc),4),-1)
lookup[gold[fit]]=cats[fit]
assert (lookup[gold[va]]==-1).all()
C=pool['c'][fit,:150]
def mine():
 raw=[];mix=[]
 for i,row in zip(fit,C):
  r=row[row!=gold[i]]
  same=(lookup[r,3]==cats[i,3])
  sib=(lookup[r,2]==cats[i,2])&~same
  raw.append(r[[0,1,3,5,9,19,39]])
  sel=list(dict.fromkeys([*r[same][:3],*r[sib][:2],*r[:7]]))[:7]
  mix.append(sel)
 return np.array(raw),np.array(mix)
if not (save/'train_neg.npz').exists():
 raw,mix=mine();np.savez(save/'train_neg.npz',raw=raw,mix=mix)
negs=np.load(save/'train_neg.npz')
for k in negs.files:
 assert not (negs[k]==gold[fit,None]).any()
 log(k,'same negatives',np.mean((lookup[negs[k],3]==cats[fit,3,None]).sum(1)))
offset=np.cumsum([0]+dims)
adj=np.zeros((sum(dims),sum(dims)),np.float32)
for depth in range(1,4):
 for i,node in enumerate(levels[depth]):
  j=levels[depth-1].index(node[:-1])+offset[depth-1]
  adj[j,i+offset[depth]]=adj[i+offset[depth],j]=1
assert adj.sum()==2*(687-13)
A=f32(adj/adj.sum(1,keepdims=True).clip(1))
I=torch.eye(len(A),device='cuda')
class Branch(nn.Module):
 def __init__(self):
  super().__init__()
  self.inst=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,384),nn.GELU(),nn.Linear(384,256))
  self.cat=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,128))
  self.nodes=nn.Parameter(torch.randn(687,128)*.1)
  self.conv=nn.ModuleList([nn.Linear(128,128,bias=False) for _ in range(2)])
  self.adv=nn.Linear(256,500)
 def graph(self,mat):
  h=self.nodes
  for w in self.conv:h=F.normalize(h+w(mat@h),dim=-1)
  return h
 def encode(self,x):
  return F.normalize(self.inst(x),dim=-1),F.normalize(self.cat(x),dim=-1)
def train(key,kind,lam,seed=42):
 utils.set_seed(seed);model=Branch().cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01,fused=True)
 epochs=6;bs=256
 sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs*math.ceil(len(fit)/bs),eta_min=.0001)
 neg=gpu(negs['raw' if key=='control' else 'mix'])
 mat=A if kind=='graph' else I
 rng=np.random.default_rng(seed)
 for ep in range(epochs):
  for ix in gpu(rng.permutation(len(fit))).split(bs):
   r=tr[ix];bsz=len(r)
   x=torch.cat([qry[r],doc[truth[r]],doc[neg[ix].flatten()]])
   a,b=model.encode(x)
   def logits(z):
    q,p=z[:bsz],z[bsz:2*bsz]
    mined=(q[:,None]*z[2*bsz:].reshape(bsz,7,-1)).sum(-1)
    return torch.cat([q@p.T,mined],1)
   s=.5*logits(x)+.5*logits(a)
   loss=F.cross_entropy(s/.045,torch.arange(bsz,device='cuda'))
   if kind!='single':
    y=Y[r].repeat(2,1)
    pred=18*b[:2*bsz]@model.graph(mat).T
    loss=loss+.2*sum(w*F.cross_entropy(p,y[:,i]) for i,(p,w) in enumerate(zip(pred.split(dims,1),[.1,.15,.25,.5])))
    z=a[:2*bsz]
    rev=z.detach()-lam*(z-z.detach())
    loss=loss+F.cross_entropy(model.adv(rev*12),y[:,-1])
   opt.zero_grad(set_to_none=True);loss.backward()
   torch.nn.utils.clip_grad_norm_(model.parameters(),3.,error_if_nonfinite=True)
   opt.step();sch.step()
  if ep in [0,5]:log(key,ep+1,loss.item())
 save_model(model,str(save/(key+'.safetensors')))
 return model.eval()
def probe(trainx,testx):
 # Independent linear ridge probe, trained only on the 18k training queries.
 lab=F.one_hot(Y[tr,-1],500).float()
 w=torch.linalg.solve(trainx.T@trainx+.5*torch.eye(trainx.shape[1],device='cuda'),trainx.T@lab)
 return (testx@w).argmax(1).eq(Y[v,-1]).float().mean().item()
@torch.no_grad()
def assess(key,kind,model):
 x=qry[v];g=truth[v]
 base=x@doc.T
 add=[]
 if model is not None:
  a,b=model.encode(qry);ad,bd=model.encode(doc)
  inst=a[v]@ad.T
  add=[inst.gather(1,fixed)]
  s=.5*(base+inst)
  if kind!='single':
   nodes=model.graph(A if kind=='graph' else I)[-500:]
   qa=(18*b[v]@nodes.T).softmax(1);pa=(18*bd@nodes.T).softmax(1)
   cs=qa.sqrt()@pa.sqrt().T
   add.append(cs.gather(1,fixed));s=s+.05*cs
   acc=(qa.argmax(1)==Y[v,-1]).float().mean().item()
  else:acc=None
  probe_acc=probe(a[tr],a[v])
 else:
  s=base;probe_acc=probe(qry[tr],x);acc=None
 heldout=s[:,g]
 same=Y[v,None,-1]==Y[v,-1][None,:]
 mask=same&~torch.eye(len(v),device='cuda',dtype=torch.bool)
 delta=heldout-heldout.diag()[:,None]
 valid=mask.any(1)
 within=1+((delta>0)&mask).sum(1)
 pair=((delta<0).float()+.5*(delta==0).float())[mask].mean().item()
 vals=[(within[valid]<=k).float().mean().item() for k in [1,10]]
 top=s.topk(200,dim=1).indices
 hit=(top==g[:,None])
 metrics=[hit[:,:k].any(1).float().mean().item() for k in [10,100,200]]
 features=torch.stack([s.gather(1,fixed),*add],2).cpu().numpy()
 assert np.isfinite(features).all()
 np.savez(save/(key+'.npz'),features=features,top=top.cpu().numpy(),c=fixed.cpu().numpy(),rows=va)
 log('eval',key,metrics,vals,pair,probe_acc,acc,int(valid.sum()))
 return [key,*metrics,*vals,pair,probe_acc,acc,int(valid.sum()),round(time.monotonic()-start,1)]
if __name__=='__main__':
 tab=[]
 for key,kind,lam in [('base','single',0),('control','single',0),('exp43','single',0),('exp44','dual',0),('exp45a','dual',.01),('exp45b','dual',.05),('exp45c','dual',.1),('exp46','graph',0),('exp47a','graph',.01),('exp47b','graph',.05),('exp47c','graph',.1)]:
  net=None if key=='base' else train(key,kind,lam)
  tab.append(assess(key,kind,net))
  pd.DataFrame(tab,columns='method R10 R100 R200 same1 same10 pair probe category queries seconds'.split()).to_csv(save/'metrics.csv',index=False)
 log('complete')
