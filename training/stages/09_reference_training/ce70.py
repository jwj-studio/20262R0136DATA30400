"""Exp70: train the ELECTRA review-pair cross-encoder."""
from settings import *
import torch,ce
from torch.nn import functional as F
gpu=ce.gpu
z=data()
def trim(x,k,size):
 out=np.zeros((len(x),size),np.int32)
 for i,row in enumerate(x):
  v=row[:np.count_nonzero(row)]
  a=np.r_[0,np.where(v==102)[0]+1]
  vals=[]
  for st,en in zip(a,np.r_[a[1:]-1,len(v)]):
   vals.extend(v[st:min(st+k,en)]);vals.append(102)
  out[i,:len(vals)-1]=vals[:-1]
 return gpu(out)
def net0():
 net=ce.build('electra')
 if not (ce.sha(b/'electra_ce.safetensors')=='d49641f7acac3f25167ecdc4c3dc468b44a366cc2173792bdd5909e3575e50b6'): print('WARNING drift check ce70:18: differs from the original run', flush=True)
 ce.load_model(net,str(b/'electra_ce.safetensors'))
 return net
def train(net,q,r):
 hard=np.load('hard69.npy')
 assert hard.shape==(len(fit),12) and np.isin(hard,fit).all() and not (hard==fit[:,None]).any()
 torch.manual_seed(70);rng=np.random.default_rng(70)
 opt=torch.optim.AdamW(net.parameters(),lr=1.5e-5,fused=True)
 steps=len(fit)//8
 sched=ce.get_cosine_schedule_with_warmup(opt,steps//5,steps*2)
 net.train()
 for ep in range(2):
  far=rng.integers(1,len(fit),size=len(fit))
  far=fit[(np.arange(len(fit))+far)%len(fit)]
  for j in range(len(fit)):
   if far[j] in hard[j]:far[j]=next(a for a in fit[:14] if a not in hard[j] and a!=fit[j])
  g=np.column_stack([fit,hard[np.arange(len(fit)),rng.integers(0,3,len(fit))],hard[np.arange(len(fit)),rng.integers(3,12,len(fit))],far])
  assert (np.diff(np.sort(g,axis=1),axis=1)>0).all() and np.isin(g,fit).all()
  np.save(f'groups70_{ep}.npy',g)
  acc=[]
  for j,idx in enumerate(np.split(rng.permutation(len(fit)),steps)):
   opt.zero_grad(set_to_none=True)
   x=q[gpu(fit[idx])].repeat_interleave(4,dim=0);y=r[gpu(g[idx].ravel())]
   v=ce.logits(net,x,y,320).view(-1,4)
   target=torch.zeros(len(v),device='cuda',dtype=torch.long)
   loss=F.cross_entropy(v,target)
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
   opt.step();sched.step();acc.append((v.detach().argmax(1)==0).float().mean())
   if j%300==0 or j==steps-1:ce.log('epoch',ep+1,j+1,steps,float(torch.stack(acc[-300:]).mean()))
  ce.save_model(net,'review70.tmp');Path('review70.tmp').replace(f'review70_{ep}.safetensors')
@torch.inference_mode()
def infer(net,q,r,rows,items,k):
 net.eval()
 a=gpu(rows);h=gpu(items)
 lens=q.ne(0).sum(1)[a]+r.ne(0).sum(1)[h]+3
 assert int(lens.max())<=k
 ix=lens.argsort(descending=True);l=lens[ix].cpu().numpy()
 v=torch.empty(len(ix),device='cuda')
 for j in range(0,len(ix),96):
  i=ix[j:j+96]
  v[i]=ce.logits(net,q[a[i]],r[h[i]],(int(l[j])+7)//8*8)
  if j%24000==0:ce.log('inference',j,len(ix))
 out=v.cpu().numpy()
 assert np.isfinite(out).all()
 return out
if __name__=='__main__':
 q=trim(z['q'],63,300);r=trim(z['r'],62,205)
 net=net0()
 if not Path('review70_1.safetensors').exists():train(net,q,r)
 else:ce.load_model(net,'review70_1.safetensors')
 ce.log('training complete')
