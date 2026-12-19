"""Exp78: dense product and review vectors for the extended search."""
from settings import *
import torch,ce
from torch.nn import functional as F
from safetensors.torch import load_model
from transformers import BertModel
u=d/'warm67';w=d/'expand72';l=w/'review73'
z=np.load(u/'split67.npz')
def gpu(x):return torch.as_tensor(x,device='cuda',dtype=torch.long)
def pack(a,n):
 v=a[:,:,1:n+1].copy();v[v==102]=0
 x=np.concatenate([v,np.full((*v.shape[:2],1),102)],2).reshape(len(v),-1)
 x=take(x,(x==0).argsort(1,kind='stable'))
 return gpu(np.pad(np.column_stack([np.full(len(a),101),x]),((0,0),(0,127-x.shape[1]))))
def full(part):
 a=gpu(np.load(w/(part+'72q.npy'))[:,:191])
 return torch.cat([torch.full_like(a[:,:1],101),a],1).scatter(1,a.ne(0).sum(1,keepdim=True)+1,102)
@torch.inference_mode()
def main():
 net=BertModel.from_pretrained(b/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa').eval().cuda()
 def encode(x,name):
  if Path(name+'.npy').exists():return
  out=[]
  for a in x.split(192):
   m=a.ne(0)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    h=net(input_ids=a,attention_mask=m).last_hidden_state
   out.append(F.normalize((h.float()*m.unsqueeze(-1)).sum(1),dim=1).cpu().numpy())
  v=np.vstack(out);assert np.isfinite(v).all()
  np.save(name+'.npy',v);ce.log(name,v.shape)
 raw=np.load(d/'review55/train_ids.npy').reshape(-1,5,64)
 a=raw[np.arange(len(raw))[:,None],z['o']]
 load_model(net,str(l/'review74.safetensors'))
 encode(pack(a[:,:3],41),'proxyQ')
 encode(pack(a[:,3:],62),'proxyR')
 for part in ['train','test']:encode(full(part),part+'R')
 load_model(net,str(b/'bert_dense.safetensors'))
 encode(gpu(np.load(b/'dense_tokens.npz')['q']),'docQ')
 v=raw[np.arange(len(raw))[:,None],z['o'][:,:3],1:38].copy()
 v[v==102]=0
 x=np.concatenate([v,np.full((*v.shape[:2],1),102)],2).reshape(len(v),-1)
 x=take(x,(x==0).argsort(1,kind='stable'))
 encode(gpu(np.pad(np.column_stack([np.full(len(x),101),x]),((0,0),(0,191-x.shape[1])))),'proxyD')
 ce.log('complete')
if __name__=='__main__':main()
