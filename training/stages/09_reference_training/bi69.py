"""Exp69: train the review-to-review BERT bi-encoder with mined hard negatives."""
from settings import *
import torch,ce
from torch.nn import functional as F
from transformers import BertModel,get_linear_schedule_with_warmup
from safetensors.torch import load_model,save_model
gpu=ce.gpu
utils.set_seed(69)
z=data()
def pack(x,n):
 a=[]
 for row in x:
  parts=[[]]
  for v in row:
   if v==0:break
   if v==102:parts.append([])
   else:parts[-1].append(int(v))
  v=[101]+sum([h[:n]+[102] for h in parts],[])
  assert len(v)<=128
  a.append(v+[0]*(128-len(v)))
 return gpu(np.array(a))
Q=pack(z['q'],41);R=pack(z['r'],62)
net=BertModel.from_pretrained(b/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa').cuda()
if not (ce.sha(b/'bert_dense.safetensors')=='f56947272959c74b7c70f582cbf809eea4220369ea67592dd485620fb10976f5'): print('WARNING drift check bi69:23: differs from the original run', flush=True)
load_model(net,str(b/'bert_dense.safetensors'))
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
def hard():
 docs=pool(R[gpu(fit)])
 q=pool(Q[gpu(fit)])
 h=torch.cat([(x@docs.T).topk(14,dim=1).indices for x in q.split(256)])
 a=fit[h.cpu().numpy()]
 neg=np.array([row[row!=j][:12] for row,j in zip(a,fit)])
 assert np.isin(neg,fit).all() and not (neg==fit[:,None]).any()
 return neg
@torch.inference_mode()
def evalnet(tag):
 v=pool(Q[gpu(va)])@pool(R).T
 out=v.cpu().numpy()
 assert np.isfinite(out).all()
 ranks=1+(out>out[np.arange(len(va)),va,None]).sum(1)
 ce.log(tag,'all refs recall 1/10/50',*[float((ranks<=k).mean()) for k in (1,10,50)])
 np.save('review_'+tag+'.npy',out.astype(np.float16))
def train():
 rng=np.random.default_rng(69)
 bs=48
 assert len(fit)%bs==0
 steps=len(fit)//bs*3
 opt=torch.optim.AdamW(net.parameters(),lr=1.5e-5,fused=True)
 sched=get_linear_schedule_with_warmup(opt,steps//10,steps)
 for ep in range(3):
  if ep>0:neg=hard()
  net.train()
  losses=[]
  for j,i in enumerate(np.split(rng.permutation(len(fit)),len(fit)//bs)):
   rr=gpu(fit[i])
   x=[Q[rr],R[rr]]
   if ep>0:
    nn=gpu(neg[i,rng.integers(0,12,len(i))]);x.append(R[nn])
   opt.zero_grad(set_to_none=True)
   v=enc(torch.cat(x))
   scores=v[:bs]@v[bs:].T/.04
   if ep>0:scores[:,bs:]=scores[:,bs:].masked_fill(rr[:,None]==nn[None,:],-1e4)
   target=torch.arange(bs,device='cuda')
   loss=(F.cross_entropy(scores,target)+F.cross_entropy(scores[:,:bs].T,target))/2
   loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
   opt.step();sched.step()
   losses.append(loss.detach())
   if j%75==0 or j==374:ce.log('epoch',ep+1,j+1,'loss',float(torch.stack(losses[-75:]).mean()))
 save_model(net,'review69.tmp');Path('review69.tmp').replace('review69.safetensors')
if __name__=='__main__':
 if not Path('review_control.npy').exists():evalnet('control')
 if not Path('review69.safetensors').exists():train()
 else:load_model(net,'review69.safetensors')
 evalnet('bi69')
 for name,x in [('q',Q),('r',R)]:np.save(name+'69.npy',pool(x).cpu().numpy())
 a=hard();np.save('hard69.npy',a)
 ce.log('finished')
