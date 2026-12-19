"""Exp73: train the review bi-encoder with review-subset resampling and mined hard negatives."""
from settings import *
import torch,ce,itertools
from torch.nn import functional as F
from transformers import BertModel,get_linear_schedule_with_warmup
from safetensors.torch import load_model,save_model
u=d/'warm67';w=d/'expand72'
gpu=ce.gpu
z=np.load(u/'split67.npz')
utils.set_seed(73)
raw=np.load(d/'review55/train_ids.npy').reshape(-1,5,64)
plans=np.broadcast_to(z['o'],(5,*z['o'].shape)).copy()
rng=np.random.default_rng(73)
choices=np.array([[j for j in range(5) if j not in a]+list(a) for a in itertools.combinations(range(5),2)])
for row in fit:
 order=rng.permutation(10)
 order=[j for j in order if set(choices[j,3:])!=set(plans[0,row,3:])]
 plans[1:,row]=choices[order[:4]]
assert (np.sort(plans,axis=2)==np.arange(5)).all()
assert all(len({tuple(sorted(a[3:])) for a in plans[:,i]})==5 for i in fit)
np.save('plans.npy',plans)
def pack(ids,limit):
 a=ids[:,:,1:limit+1].copy()
 a[a==102]=0
 x=np.concatenate([a,np.full((*a.shape[:2],1),102)],2).reshape(len(a),-1)
 x=take(x,np.argsort(x==0,kind='stable',axis=1))
 return gpu(np.pad(np.column_stack([np.full(len(x),101),x]),((0,0),(0,127-x.shape[1]))))
def split(ep):
 a=raw[np.arange(len(raw))[:,None],plans[ep]]
 return pack(a[:,:3],41),pack(a[:,3:],62)
def full(part):
 a=gpu(np.load(w/(part+'72q.npy'))[:,:191])
 return torch.cat([torch.full_like(a[:,:1],101),a],1).scatter(1,a.ne(0).sum(1,keepdim=True)+1,102)
net=BertModel.from_pretrained(b/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa').cuda()
load_model(net,str(u/'review69.safetensors'))
def enc(x):
 m=x.ne(0)
 with torch.autocast('cuda',dtype=torch.bfloat16):
  h=net(input_ids=x,attention_mask=m).last_hidden_state
 return F.normalize((h.float()*m.unsqueeze(-1)).sum(1),dim=1)
@torch.inference_mode()
def pool(x):
 net.eval()
 return torch.cat([enc(z) for z in x.split(256)])
@torch.inference_mode()
def mine(q,r):
 docs=pool(r[gpu(fit)])
 v=pool(q[gpu(fit)])
 h=torch.cat([(x@docs.T).topk(32,dim=1).indices for x in v.split(256)])
 a=fit[h.cpu().numpy()]
 neg=np.array([row[row!=j][:30] for row,j in zip(a,fit)])
 assert np.isin(neg,fit).all() and not (neg==fit[:,None]).any()
 return neg
def train(tag,eps):
 file=Path(tag+'.safetensors')
 if file.exists():load_model(net,str(file));return
 hard=tag=='review74';bs=36 if hard else 48
 rng=np.random.default_rng(74 if hard else 73);torch.manual_seed(74 if hard else 73)
 steps=len(fit)//bs*len(eps)
 opt=torch.optim.AdamW(net.parameters(),lr=7e-6 if hard else 1e-5,fused=True)
 sched=get_linear_schedule_with_warmup(opt,steps//10,steps)
 for ep in eps:
  q,r=split(ep)
  neg=mine(q,r)
  np.save(f'neg{ep}.npy',neg)
  if hard:
   t=json.loads((root/'data/project_release/train_gold.json').read_bytes())
   tax=np.array([x['category_path'] if j in setfit else '' for j,x in enumerate(t)])
   flag=tax[neg]==tax[fit,None]
   col=(np.where(flag,rng.random(flag.shape),2.)).argmin(1)
   col=np.where(flag.any(1),col,rng.integers(3,12,len(fit)))
   j0=rng.integers(0,3,len(fit))
   col=np.where(col==j0,3,col)
   ce.log('same category fraction',float(flag[np.arange(len(fit)),col].mean()))
  net.train();losses=[]
  for j,i in enumerate(np.split(rng.permutation(len(fit)),len(fit)//bs)):
   a=gpu(fit[i])
   ids=[a]
   for hh in ([j0[i],col[i]] if hard else [rng.integers(0,12,len(i))]):ids.append(gpu(neg[i,hh]))
   docs=torch.cat(ids)
   opt.zero_grad(set_to_none=True)
   v=enc(torch.cat([q[a],r[docs]]))
   sc=v[:bs]@v[bs:].T/.04
   sc[:,bs:]=sc[:,bs:].masked_fill(a[:,None]==docs[None,bs:],-1e4)
   y=torch.arange(bs,device='cuda')
   loss=(F.cross_entropy(sc,y)+F.cross_entropy(sc[:,:bs].T,y))/2
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
   opt.step();sched.step();losses.append(loss.detach())
   if j%100==0 or j==len(fit)//bs-1:ce.log(tag,ep,j+1,float(torch.stack(losses[-100:]).mean()))
 save_model(net,str(file)+'.tmp');Path(str(file)+'.tmp').replace(file)
@torch.inference_mode()
def score(tag):
 q,r=split(0)
 a=pool(q[gpu(va)]);h=pool(r)
 scores=a@h.T
 active=gpu(z['mask'][0]).bool()
 for i in [0,1]:
  ok=gpu(z['mask'][i]).bool()
  j=gpu(np.flatnonzero(z['arm']==i))
  hit=(scores[j].masked_fill(~ok,-2).topk(10).indices==gpu(va)[j,None]).any(1)
  ce.log(tag,'warm hits',i,int(hit.sum()))
 fulltrain=pool(full('train'))
 for part in ['proxy0','proxy1','val','test']:
  f=np.load(w/(part+'pool.npz'));rid=f['rid'][:,5:]
  rows=gpu(rid.clip(0))
  if part.startswith('proxy'):v=scores.gather(1,rows)
  else:
   x=pool(full('test')) if part=='test' else fulltrain[gpu(va)]
   v=torch.cat([(x[j:j+256,None,:]*fulltrain[rows[j:j+256]]).sum(-1) for j in range(0,len(x),256)])
  vv=np.where(rid>=0,v.cpu().numpy(),np.nan)
  assert np.isfinite(vv[rid>=0]).all()
  np.save(tag+'_'+part+'.npy',vv)
  ce.log(tag,part,'done')
setfit=set(fit.tolist())
if __name__=='__main__':
 train('review73',[1,2]);score('review73')
 train('review74',[3]);score('review74')
 q,r=split(4);np.save('hard75.npy',mine(q,r))
 ce.log('complete')
