"""Exp73 and Exp74 review embeddings for the test shortlist."""
from settings import *
import torch,ce,itertools
from torch.nn import functional as F
from transformers import BertModel,get_linear_schedule_with_warmup
from safetensors.torch import load_model,save_model
u=d/'warm67';w=d/'expand72'
gpu=ce.gpu
z=np.load(u/'split67.npz')
utils.set_seed(73)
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
def score(tag):
 fulltrain=pool(full('train'))
 for part in ['test']:
  f=np.load(w/(part+'pool.npz'));rid=f['rid'][:,5:]
  rows=gpu(rid.clip(0))
  x=pool(full('test'))
  v=torch.cat([(x[j:j+256,None,:]*fulltrain[rows[j:j+256]]).sum(-1) for j in range(0,len(x),256)])
  vv=np.where(rid>=0,v.cpu().numpy(),np.nan)
  assert np.isfinite(vv[rid>=0]).all()
  np.save(tag+'_'+part+'.npy',vv)
  ce.log(tag,part,'done')
if __name__=='__main__':
 for tag in ['review73','review74']:
  load_model(net,tag+'.safetensors')
  score(tag)
