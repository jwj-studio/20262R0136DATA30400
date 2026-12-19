"""Exp49: fine-tune the encoder with category heads (GRL and GNN variants)."""
from graph43 import *
work=out/'full49';work.mkdir(exist_ok=True)
torch.set_float32_matmul_precision('highest')
class Full(nn.Module):
 def __init__(self,key):
  super().__init__()
  self.key=key
  self.net=Model('base' if key=='base' else 'warm')
  if key in ('dual','grl','gnn','both'):
   self.head=Branch()
   self.delta=nn.Linear(256,768,bias=False)
   nn.init.zeros_(self.delta.weight)
   self.head.adv=nn.Linear(768,500)
 def forward(self,x):
  u,_=self.net.encode(x)
  if not hasattr(self,'head'):return u,u,None
  a,b=self.head.encode(u)
  inst=F.normalize(u+.1*self.delta(a),dim=-1)
  mat=A if self.key in ('gnn','both') else I
  logits=18*b@self.head.graph(mat).T
  return u,inst,logits
def train(key):
 path=work/f'{key}.safetensors'
 if path.exists():return
 assert key in ('same','dual','grl','gnn','both')
 utils.set_seed(42);net=Full(key).cuda();net.train();utils.set_seed(42)
 params=[dict(params=net.net.parameters(),lr=1e-5)]
 if key!='same':params.append(dict(params=[*net.head.parameters(),*net.delta.parameters()],lr=.0007))
 opt=torch.optim.AdamW(params,weight_decay=.01,fused=True)
 n=2*math.ceil(len(fit)/32)
 sch=get_linear_schedule_with_warmup(opt,n//10,n)
 rng=np.random.default_rng(42)
 neg=negs['mix']
 state=work/f'{key}_resume.pt'
 first=0
 if state.exists():
  ck=torch.load(state,map_location='cpu',weights_only=True)
  net.load_state_dict(ck['net']);opt.load_state_dict(ck['opt']);sch.load_state_dict(ck['sch'])
  torch.cuda.set_rng_state(ck['gpu']);first=ck['first'];del ck
 for epoch in range(2):
  order=rng.permutation(len(fit));total=0.
  for j in range(0,len(order),32):
   ix=order[j:j+32];r=fit[ix];g=gold[r];m=len(r)
   a=neg[ix,rng.integers(0,7,m)]
   if epoch<first:continue
   opt.zero_grad(set_to_none=True)
   u,inst,logits=net(torch.cat([Q[gpu(r)],P[gpu(g)],P[gpu(a)]]))
   def sim(z):return z[:m]@z[m:].T
   score=sim(u);aux=0.
   if logits is not None:
    y=Y[gpu(r)].repeat(2,1)
    cat=logits[:,-500:].log_softmax(1).mul(.5).exp()
    score=.5*score+.5*sim(inst)+.05*sim(cat)
    cl=sum(w*F.cross_entropy(p,y[:,i]) for i,(p,w) in enumerate(zip(logits[:2*m].split(dims,1),[.1,.15,.25,.5])))
    z=inst[:2*m];lam=.05 if key in ('grl','both') else 0.
    rev=z.detach()-lam*(z-z.detach())
    aux=.2*cl+F.cross_entropy(net.head.adv(rev*12),y[:,-1])
   sc=score/.04
   sc[:,m:]=sc[:,m:].masked_fill(gpu(g)[:,None].eq(gpu(a)[None,:]),-1e4)
   target=torch.arange(m,device='cuda')
   ret=(F.cross_entropy(sc,target)+F.cross_entropy(sc[:,:m].T,target))*.5
   (ret+aux).backward()
   torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
   opt.step();sch.step();total+=ret.item()*m
   if j%3200==0 or j+m==len(fit):log(key,epoch+1,j+m,round(total/(j+m),6),int(torch.cuda.max_memory_allocated()/1e6))
  if epoch==0 and first==0:
   tmp=state.with_suffix('.part')
   torch.save(dict(net=net.state_dict(),opt=opt.state_dict(),sch=sch.state_dict(),gpu=torch.cuda.get_rng_state(),first=1),tmp)
   tmp.replace(state)
 tmp=path.with_suffix('.part');save_model(net,str(tmp));tmp.replace(path)
 log('saved',key,sha(path))
if __name__=='__main__':train(sys.argv[1])
