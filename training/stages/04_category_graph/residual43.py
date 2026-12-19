"""Exp43: residual category branch on the dense encoder."""
from graph43 import *
class Residual(Branch):
 def __init__(self):
  super().__init__()
  self.delta=nn.Linear(256,768,bias=False)
  nn.init.zeros_(self.delta.weight)
  self.adv=nn.Linear(768,500)
 def encode(self,x):
  return F.normalize(x+.1*self.delta(self.inst(x)),dim=-1),F.normalize(self.cat(x),dim=-1)
def run(key,mat,lam,seed):
 utils.set_seed(seed)
 model=Residual().cuda()
 opt=torch.optim.AdamW(model.parameters(),lr=.0007,weight_decay=.01,fused=True)
 neg=gpu(negs['mix'])
 rng=np.random.default_rng(seed)
 for ep in range(3):
  for ix in gpu(rng.permutation(len(fit))).split(256):
   r=tr[ix];n=len(r)
   x=torch.cat([qry[r],doc[truth[r]],doc[neg[ix].flatten()]])
   a,b=model.encode(x)
   y=Y[r].repeat(2,1)
   pred=18*b@model.graph(mat).T
   cl=sum(w*F.cross_entropy(p[:2*n],y[:,i]) for i,(p,w) in enumerate(zip(pred.split(dims,1),[.1,.15,.25,.5])))
   q=pred[:,-500:].log_softmax(1).mul(.5).exp()
   def score(t):
    return torch.cat([t[:n]@t[n:2*n].T,(t[:n,None]*t[2*n:].view(n,7,-1)).sum(-1)],1)
   sim=.5*score(x)+.5*score(a)+.05*score(q)
   loss=F.cross_entropy(sim/.04,torch.arange(n,device='cuda'))+.2*cl
   z=a[:2*n]
   loss+=F.cross_entropy(model.adv((z.detach()-lam*(z-z.detach()))*12),y[:,-1])
   opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3,error_if_nonfinite=True);opt.step()
 save_model(model,str(save/(key+'.safetensors')))
 return model.eval()
tab=[]
for seed in [42,7,123]:
 for label,kind,lam in [('dual','dual',0),('grl','dual',.05),('graph','graph',0),('joint','graph',.05)]:
  key='res_'+label+str(seed)
  net=run(key,A if kind=='graph' else I,lam,seed)
  tab.append(assess(key,kind,net))
  pd.DataFrame(tab,columns='method R10 R100 R200 same1 same10 pair probe category queries seconds'.split()).to_csv(save/'residual.csv',index=False)
log('complete')
