"""Exp72: encode training and test review sets with the review bi-encoder."""
from settings import *
import torch,ce
from transformers import BertModel
from safetensors.torch import load_model
import torch.nn.functional as F
def pack(ids,n,k):
 a=ids.reshape(-1,5,ids.shape[-1])[:,:,1:n+1].copy()
 a[a==102]=0
 x=np.concatenate([a,np.full((*a.shape[:2],1),102)],2).reshape(len(a),-1)
 x=np.take_along_axis(x,np.argsort(x==0,kind='stable',axis=1),1)
 return np.pad(x,((0,0),(0,k-x.shape[1]))).astype(np.int32)
@torch.inference_mode()
def main():
 net=BertModel.from_pretrained(b/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa').cuda()
 load_model(net,str(d/'warm67/review69.safetensors'));net.eval()
 for part in ['train','test']:
  if part=='train' and Path('ref72.npy').exists():continue
  ids=np.load(d/'review55'/f'{part}_ids.npy')
  x=pack(ids,37,192)
  inp=ce.gpu(np.column_stack([np.full(len(x),101),x[:,:191]]))
  vec=[]
  for batch in inp.split(256):
   m=batch.ne(0)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    h=net(input_ids=batch,attention_mask=m).last_hidden_state
   vec.append(F.normalize((h.float()*m.unsqueeze(-1)).sum(1),dim=1).cpu().numpy())
  v=np.vstack(vec)
  assert np.isfinite(v).all()
  np.save(part+'72vec.npy',v)
  ce.log(part,v.shape)
  q=pack(ids,37,300);q[np.arange(len(q)),np.count_nonzero(q,axis=1)-1]=0
  np.save(part+'72q.npy',q)
  if part=='train':
   r=pack(ids,24,205);r[np.arange(len(r)),np.count_nonzero(r,axis=1)-1]=0
   np.save('ref72.npy',r)
if __name__=='__main__':main()

