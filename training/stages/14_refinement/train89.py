"""Exp89 Full: retrain the last two BERT and ELECTRA layers on all 20,000 training products."""
import numpy as np, torch, ce
from ce import gpu,log,load_model,save_model,F
from transformers import BertModel
from pathlib import Path
b=ce.out;s=b.parent/'39_joint_aspect/expand72/search78'
pool=np.load(b/'pool.npz');y=pool['gold']
ce.utils.set_seed(42)
rng=np.random.default_rng(42)
tok=np.load(b/'dense_tokens.npz');p,q=gpu(tok['p']),gpu(tok['q'])
def update(net,encoder,lr):
 encoder.requires_grad_(False)
 encoder.encoder.layer[-2:].requires_grad_(True)
 return torch.optim.AdamW([v for v in net.parameters() if v.requires_grad],lr=lr,fused=True)
def step(loss,opt,net):
 opt.zero_grad(set_to_none=True);loss.backward()
 torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
def dense():
 net=BertModel.from_pretrained(b/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa').cuda()
 load_model(net,str(b/'bert_dense.safetensors'))
 def encode(t):
  m=t.ne(0)
  with torch.autocast('cuda',dtype=torch.bfloat16): h=net(t,attention_mask=m).last_hidden_state
  return F.normalize((h.float()*m.unsqueeze(-1)).sum(1),dim=1)
 path=Path('dense89.safetensors')
 if not path.exists():
  hard=np.array([row[row!=a][:8] for row,a in zip(pool['c'][:20000],y)])
  np.save('hard89.npy',hard)
  opt=update(net,net,6e-6);net.train()
  for j,i in enumerate(np.split(rng.permutation(20000),500)):
   a=hard[i,rng.integers(8,size=len(i))]
   x=encode(torch.cat([q[gpu(i)],p[gpu(y[i])],p[gpu(a)]]))
   v=x[:40]@x[40:].T/.04
   v[:,40:]=v[:,40:].masked_fill(gpu(y[i])[:,None]==gpu(a),-1e4)
   loss=F.cross_entropy(v,torch.arange(40,device='cuda'));step(loss,opt,net)
   if j%50==0:log('dense',j,loss.item())
  save_model(net,str(path))
 else:load_model(net,str(path))
 with torch.inference_mode():
  net.eval()
  doc=torch.cat([encode(t) for t in p.split(192)])
  indices=[];scores=[]
  for t in q.split(192):
   v,i=(encode(t)@doc.T).topk(100)
   indices.append(i.cpu().numpy());scores.append(v.cpu().numpy())
  np.savez('dense89.npz',c=np.vstack(indices),s=np.vstack(scores))
 log('dense done')
def cross():
 net=ce.build('electra');load_model(net,str(b/'electra_ce.safetensors'))
 c=np.load('dense89.npz')['c'][:20000]
 hard=np.array([row[row!=a][:5] for row,a in zip(c,y)])
 np.save('hardCE89.npy',hard)
 rng=np.random.default_rng(42)
 a=hard[np.arange(len(y)),rng.integers(5,size=len(y))]
 assert (a!=y).all()
 P=gpu(np.load(b/'products.npy'));Q=gpu(np.load(b/'train_q.npy'))
 net.train();opt=update(net,net.electra,5e-6)
 for j,i in enumerate(np.split(rng.permutation(20000),1000)):
  ids=gpu(np.stack([y[i],a[i]],1).ravel())
  u=Q[gpu(i)].repeat_interleave(2,0);v=P[ids]
  k=int((u.ne(0).sum(1)+v.ne(0).sum(1)).max())+3
  sc=ce.logits(net,u,v,(k+7)//8*8).view(-1,2)
  loss=F.cross_entropy(sc,torch.zeros(len(i),dtype=torch.long,device='cuda'));step(loss,opt,net)
  if j%100==0:log('cross',j,loss.item())
 save_model(net,'electra89.safetensors');log('cross done')
if __name__=='__main__':
 if not Path('dense89.npz').exists():dense()
 if not Path('electra89.safetensors').exists():cross()
