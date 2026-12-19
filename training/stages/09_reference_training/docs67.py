"""Exp67: dense document retrieval with the Exp36 encoder for the warm split."""
from settings import *
import torch,ce
from transformers import BertModel
from safetensors.torch import load_model
from torch.nn import functional as F
@torch.inference_mode()
def base():
 z=data()
 ids=np.load(d/'review57/train_ids.npy').reshape(-1,5,128)
 ids=ids[va[:,None],z['o'][va,:3],1:38]
 x=np.zeros((len(va),192),np.int32)
 for i,row in enumerate(ids):
  v=[101]
  for a in row:v+=a[(a>0)&(a!=102)].tolist()+[102]
  x[i,:len(v)]=v
 enc=BertModel.from_pretrained(b/'bert',local_files_only=True,add_pooling_layer=False,attn_implementation='sdpa').cuda()
 load_model(enc,str(b/'bert_dense.safetensors'))
 enc.eval()
 def embed(q):
  mask=q!=0
  with torch.autocast('cuda',dtype=torch.bfloat16):
   h=enc(input_ids=q,attention_mask=mask).last_hidden_state
  return F.normalize((h.float()*mask.unsqueeze(-1)).sum(1),dim=1)
 q=torch.cat([embed(i) for i in ce.gpu(x).split(128)])
 v=ce.gpu(np.load(b/'dense_tokens.npz')['p'][:100])
 doc=torch.as_tensor(np.load(d/'review55/doc_vec.npy'),device='cuda')
 assert torch.allclose(embed(v),doc[:100],atol=.005)
 y,ii=(q@doc.T).topk(200,dim=1)
 np.savez('dense67.npz',c=ii.cpu().numpy(),s=y.cpu().numpy())
 ce.log('done')
if __name__=='__main__':base()
